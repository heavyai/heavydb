/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "TestHelpers.h"

#include <gtest/gtest.h>

#include "Catalog/Catalog.h"
#include "Catalog/DBObject.h"
#include "QueryEngine/Execute.h"
#include "QueryEngine/JoinHashTable/BoundingBoxTuning.h"
#include "QueryEngine/QueryHint.h"
#include "QueryEngine/RelAlgDagSerializer/Serializer.h"
#include "QueryEngine/RelAlgExecutor.h"
#include "QueryEngine/RelAlgOptimizer.h"
#include "QueryEngine/RuntimeFunctions.h"
#include "QueryRunner/QueryRunner.h"

namespace po = boost::program_options;

#ifndef BASE_PATH
#define BASE_PATH "./tmp"
#endif

using namespace Catalog_Namespace;

extern bool g_enable_table_functions;
extern bool g_enable_test_table_functions;
extern bool g_allow_cpu_retry;
extern bool g_allow_query_step_cpu_retry;

using QR = QueryRunner::QueryRunner;

bool skip_tests(const ExecutorDeviceType device_type) {
#ifdef HAVE_CUDA
  return device_type == ExecutorDeviceType::GPU && !(QR::get()->gpusPresent());
#else
  return device_type == ExecutorDeviceType::GPU;
#endif
}

#define SKIP_NO_GPU()                                        \
  if (skip_tests(dt)) {                                      \
    CHECK(dt == ExecutorDeviceType::GPU);                    \
    LOG(WARNING) << "GPU not available, skipping GPU tests"; \
    continue;                                                \
  }

constexpr double EPS = 1e-10;

inline void run_ddl_statement(const std::string& create_table_stmt) {
  QR::get()->runDDLStatement(create_table_stmt);
}

std::shared_ptr<ResultSet> run_query(const std::string& query_str,
                                     const ExecutorDeviceType device_type) {
  return QR::get()->runSQL(query_str, device_type, true, true);
}

std::optional<RegisteredQueryHint> get_hint_registered(std::string const& query,
                                                       QueryHint query_hint) {
  auto const rel_alg_dag = QR::get()->getRelAlgDag(query);
  for (const auto& kv : rel_alg_dag.get()->getQueryHints()) {
    for (auto& kv2 : kv.second) {
      if (kv2.second.isHintRegistered(query_hint)) {
        return kv2.second;
      }
    }
  }
  return std::nullopt;
}

bool is_hint_registered(
    std::unordered_map<const RelAlgNode*,
                       std::unordered_map<unsigned, RegisteredQueryHint>>& hints,
    QueryHint expected_hint) {
  for (const auto& kv : hints) {
    for (auto& kv2 : kv.second) {
      if (kv2.second.isHintRegistered(expected_hint)) {
        return true;
      }
    }
  }
  return false;
}

bool is_hint_globally_registered(const RegisteredQueryHint& hints,
                                 QueryHint expected_hint) {
  return hints.isHintRegistered(expected_hint);
}

void check_hint_registered(std::string const& query,
                           QueryHint query_hint,
                           bool is_global) {
  auto const rel_alg_dag = QR::get()->getRelAlgDag(query);
  if (is_global) {
    EXPECT_TRUE(is_hint_globally_registered(rel_alg_dag->getGlobalHints(), query_hint));
  } else {
    EXPECT_TRUE(is_hint_registered(rel_alg_dag->getQueryHints(), query_hint));
  }
}

struct QueryHintInfo {
  QueryHint hint;
  bool is_global;
};

bool is_all_hints_are_registered(RelAlgDag* rel_alg_dag,
                                 const std::vector<QueryHintInfo>& expected_hints) {
  return std::all_of(expected_hints.begin(),
                     expected_hints.end(),
                     [&rel_alg_dag](const QueryHintInfo& hint_info) {
                       if (hint_info.is_global) {
                         return is_hint_globally_registered(rel_alg_dag->getGlobalHints(),
                                                            hint_info.hint);
                       } else {
                         return is_hint_registered(rel_alg_dag->getQueryHints(),
                                                   hint_info.hint);
                       }
                     });
}

bool check_serialized_rel_alg_dag(const std::string& query_str,
                                  const std::vector<QueryHintInfo>& expected_hints) {
  auto rel_alg_dag = QR::get()->getRelAlgDag(query_str);
  CHECK(rel_alg_dag);
  CHECK(is_all_hints_are_registered(rel_alg_dag.get(), expected_hints));
  const auto serialized_dag = Serializer::serializeRelAlgDag(*rel_alg_dag);
  auto restored_rel_alg_dag = Serializer::deserializeRelAlgDag(serialized_dag);
  CHECK(restored_rel_alg_dag);
  return is_all_hints_are_registered(restored_rel_alg_dag.get(), expected_hints);
}

std::pair<std::shared_ptr<HashTable>, std::optional<RegisteredQueryHint>>
getCachedHashTable(std::set<QueryPlanHash>& already_visited,
                   CacheItemType cache_item_type) {
  auto cached_ht = QR::get()->getCachedHashtableWithoutCacheKey(
      already_visited, cache_item_type, 0 /* CPU_DEVICE_IDENTIFIER*/);
  auto cache_key = std::get<0>(cached_ht);
  already_visited.insert(cache_key);
  return std::make_pair(std::get<1>(cached_ht),
                        std::get<2>(cached_ht)->registered_query_hint);
}

void createTable() {
  QR::get()->runDDLStatement(
      "CREATE TABLE SQL_HINT_DUMMY(key int, ts1 timestamp(0) encoding fixed(32), ts2 "
      "timestamp(0) encoding fixed(32), str1 TEXT ENCODING DICT(16));");
  QR::get()->runDDLStatement(
      "CREATE TABLE geospatial_test(id INT, p POINT, l LINESTRING, poly POLYGON);");
  QR::get()->runDDLStatement(
      "CREATE TABLE geospatial_inner_join_test(id INT, p POINT, l LINESTRING, poly "
      "POLYGON);");
  QR::get()->runDDLStatement(
      "CREATE TABLE complex_windowing(str text encoding dict(32), ts timestamp(0), lat "
      "float, lon float);");
  QR::get()->runDDLStatement("CREATE TABLE subquery_test (x int, y int)");
  QR::get()->runDDLStatement("CREATE TABLE JOIN_HINT_TEST (v INT, v2 INT);");
}

void populateTable() {
  std::vector<std::string> geospatial_test_data{
      "0,'POINT (0 0)','LINESTRING (0 0,0 0)','POLYGON ((0 0,1 0,0 1,0 0))'",
      "1,'POINT (1 1)','LINESTRING (1 0,2 2,3 3)','POLYGON ((0 0,2 0,0 2,0 0))'",
      "2,'POINT (2 2)','LINESTRING (2 0,4 4)','POLYGON ((0 0,3 0,0 3,0 0))'",
      "3,'POINT (3 3)','LINESTRING (3 0,6 6,7 7)','POLYGON ((0 0,4 0,0 4,0 0))'",
      "4,'POINT (4 4)','LINESTRING (4 0,8 8)','POLYGON ((0 0,5 0,0 5,0 0))'",
      "5,'POINT (5 5)','LINESTRING (5 0,10 10,11 11)','POLYGON ((0 0,6 0,0 6,0 0))'",
      "6,'POINT (6 6)','LINESTRING (6 0,12 12)','POLYGON ((0 0,7 0,0 7,0 0))'",
      "7,'POINT (7 7)','LINESTRING (7 0,14 14,15 15)','POLYGON ((0 0,8 0,0 8,0 0))'",
      "8,'POINT (8 8)','LINESTRING (8 0,16 16)','POLYGON ((0 0,9 0,0 9,0 0))'",
      "9,'POINT (9 9)','LINESTRING (9 0,18 18,19 19)','POLYGON ((0 0,10 0,0 10,0 0))'"};

  for (const auto& data : geospatial_test_data) {
    const auto data_str = "INSERT INTO geospatial_test VALUES(" + data + ");";
    run_query(data_str, ExecutorDeviceType::CPU);
  }

  std::vector<std::string> geospatial_inner_test_data{
      "0,'POINT (0 0)','LINESTRING (0 0,0 0)','POLYGON ((0 0,1 0,0 1,0 0))'",
      "2,'POINT (2 2)','LINESTRING (2 0,4 4)','POLYGON ((0 0,3 0,0 3,0 0))'",
      "4,'POINT (4 4)','LINESTRING (4 0,8 8)','POLYGON ((0 0,5 0,0 5,0 0))'",
      "6,'POINT (6 6)','LINESTRING (6 0,12 12)','POLYGON ((0 0,7 0,0 7,0 0))'",
      "8,'POINT (8 8)','LINESTRING (8 0,16 16)','POLYGON ((0 0,9 0,0 9,0 0))'"};

  for (const auto& data : geospatial_inner_test_data) {
    const auto data_str = "INSERT INTO geospatial_inner_join_test VALUES(" + data + ");";
    run_query(data_str, ExecutorDeviceType::CPU);
  }

  std::vector<std::string> complex_windowing_test_data{
      "\'N712SW\',\'2008-01-03 22:11:00\',38.94453,-77.45581",
      "\'N772SW\',\'2008-01-03 10:02:00\',38.94453,-77.45581",
      "\'N428WN\',\'2008-01-03 08:04:00\',39.71733,-86.29439",
      "\'N612SW\',\'2008-01-03 10:54:00\',39.71733,-86.29439",
      "\'N689SW\',\'2008-01-03 06:52:00\',39.71733,-86.29439",
      "\'N648SW\',\'2008-01-03 16:39:00\',39.71733,-86.29439",
      "\'N690SW\',\'2008-01-03 09:16:00\',39.71733,-86.29439",
      "\'N334SW\',\'2008-01-03 18:45:00\',39.71733,-86.29439",
      "\'N286WN\',\'2008-01-03 16:40:00\',39.71733,-86.29439",
      "\'N778SW\',\'2008-01-03 09:40:00\',39.71733,-86.29439",
  };
  for (const auto& data : complex_windowing_test_data) {
    const auto data_str = "INSERT INTO complex_windowing VALUES(" + data + ");";
    run_query(data_str, ExecutorDeviceType::CPU);
  }

  run_query("INSERT INTO subquery_test VALUES (1, 1)", ExecutorDeviceType::CPU);

  for (int i = 1; i < 5; i++) {
    const auto val = ::toString(1);
    run_query("INSERT INTO JOIN_HINT_TEST VALUES (" + val + ", " + val + ");",
              ExecutorDeviceType::CPU);
  }
}

void dropTable() {
  QR::get()->runDDLStatement("DROP TABLE IF EXISTS SQL_HINT_DUMMY;");
  QR::get()->runDDLStatement("DROP TABLE IF EXISTS geospatial_test;");
  QR::get()->runDDLStatement("DROP TABLE IF EXISTS geospatial_inner_join_test;");
  QR::get()->runDDLStatement("DROP TABLE IF EXISTS complex_windowing;");
  QR::get()->runDDLStatement("DROP TABLE IF EXISTS subquery_test");
  QR::get()->runDDLStatement("DROP TABLE IF EXISTS JOIN_HINT_TEST;");
}

TEST(QueryHint, ForceToCPUMode) {
  const auto query_with_cpu_mode_hint = "SELECT /*+ cpu_mode */ * FROM SQL_HINT_DUMMY";
  const auto query_without_cpu_mode_hint = "SELECT * FROM SQL_HINT_DUMMY";
  if (QR::get()->gpusPresent()) {
    auto query_hints = QR::get()->getParsedQueryHint(query_with_cpu_mode_hint);
    const bool cpu_mode_enabled = query_hints.isHintRegistered(QueryHint::kCpuMode);
    EXPECT_TRUE(cpu_mode_enabled);
    query_hints = QR::get()->getParsedQueryHint(query_without_cpu_mode_hint);
    EXPECT_FALSE(query_hints.isAnyQueryHintDelivered());
  }
  EXPECT_TRUE(check_serialized_rel_alg_dag(query_with_cpu_mode_hint,
                                           {{QueryHint::kCpuMode, false}}));
}

TEST(QueryHint, LocalCpuModeReachesOrderedAndJoinWorkUnits) {
  if (skip_tests(ExecutorDeviceType::GPU)) {
    GTEST_SKIP() << "Requires an unhinted GPU execution for comparison";
  }
  for (const auto& [tail, expected_rows] : std::vector<std::pair<std::string, size_t>>{
           {"a.id FROM geospatial_test a ORDER BY a.id LIMIT 3", 3},
           {"a.id FROM geospatial_test a JOIN geospatial_inner_join_test b ON a.id=b.id",
            5}}) {
    for (const bool cpu_hint : {false, true}) {
      const auto query = (cpu_hint ? "SELECT /*+ cpu_mode */ " : "SELECT ") + tail;
      SCOPED_TRACE(query);
      const auto rows = run_query(query, ExecutorDeviceType::GPU);
      EXPECT_EQ(expected_rows, rows->rowCount());
      EXPECT_EQ(cpu_hint ? ExecutorDeviceType::CPU : ExecutorDeviceType::GPU,
                rows->getDeviceType());
    }
  }
}

TEST(QueryHint, LocalDisableLoopJoinReachesEachJoinForm) {
  run_ddl_statement("CREATE TABLE hint_p1 (id INT, name TEXT);");
  ScopeGuard drop_p = [] { run_ddl_statement("DROP TABLE hint_p1;"); };
  run_ddl_statement("CREATE TABLE hint_c1 (id INT, code TEXT);");
  ScopeGuard drop_c = [] { run_ddl_statement("DROP TABLE hint_c1;"); };
  const auto cpu = ExecutorDeviceType::CPU;
  run_query("INSERT INTO hint_p1 VALUES (1, 'a');", cpu);
  run_query("INSERT INTO hint_c1 VALUES (2, 'b');", cpu);
  for (const std::string from : {" FROM hint_p1 p, hint_c1 c",
                                 " FROM hint_p1 p JOIN hint_c1 c ON p.id < c.id",
                                 " FROM hint_p1 p, hint_c1 c WHERE p.id < c.id"}) {
    SCOPED_TRACE(from);
    const auto row = run_query("SELECT COUNT(*)" + from, cpu)->getNextRow(true, true);
    ASSERT_EQ(size_t(1), row.size());
    EXPECT_EQ(int64_t(1), TestHelpers::v<int64_t>(row.front()));
    EXPECT_TRUE(QR::get()->runSQLThrowingException(
        "SELECT /*+ disable_loop_join */ COUNT(*)" + from,
        "Loop join is disabled by user",
        cpu));
  }
}

TEST(QueryHint, LocalJoinTimeLimitEnablesWatchdogInExecutablePlan) {
  const std::string tail =
      "COUNT(*) FROM geospatial_test a JOIN geospatial_inner_join_test b ON a.id=b.id";
  for (const bool limited : {false, true}) {
    const auto sql =
        (limited ? "SELECT /*+ query_time_limit(4321) */ " : "SELECT ") + tail;
    SCOPED_TRACE(sql);
    const auto cpu = ExecutorDeviceType::CPU;
    const auto row = run_query(sql, cpu)->getNextRow(true, true);
    ASSERT_EQ(size_t(1), row.size());
    EXPECT_EQ(int64_t(5), TestHelpers::v<int64_t>(row.front()));
    // Check the executable kernel, not just the hints registered by the planner.
    const auto ir = QR::get()
                        ->runSelectQuery(sql, cpu, true, true, true)
                        ->getRows()
                        ->getExplanation();
    ASSERT_FALSE(ir.empty());
    EXPECT_EQ(limited, ir.find("call i1 @dynamic_watchdog(") != std::string::npos);
  }
}

TEST(QueryHint, DisableTableReordering) {
  const auto q =
      "SELECT /*+ table_reordering_off */ * FROM JOIN_HINT_TEST R, JOIN_HINT_TEST S "
      "WHERE R.v = S.v";
  auto query_hints = QR::get()->getParsedQueryHint(q);
  const bool hint_enabled = query_hints.isHintRegistered(QueryHint::kTableReorderingOff);
  EXPECT_TRUE(hint_enabled);
  EXPECT_TRUE(check_serialized_rel_alg_dag(q, {{QueryHint::kTableReorderingOff, false}}));
}

TEST(QueryHint, QueryHintForBoundingBoxIntersection) {
  ScopeGuard reset_loop_join_state = [orig_bbox_intersect_hash_join =
                                          g_enable_bbox_intersect_hashjoin] {
    g_enable_bbox_intersect_hashjoin = orig_bbox_intersect_hash_join;
  };
  g_enable_bbox_intersect_hashjoin = true;

  {
    const auto q1 =
        "SELECT /*+ bbox_intersect_bucket_threshold(0.718) */ a.id FROM geospatial_test "
        "a "
        "INNER "
        "JOIN geospatial_inner_join_test b ON ST_Contains(b.poly, a.p);";
    auto q1_hints = QR::get()->getParsedQueryHint(q1);
    EXPECT_TRUE(q1_hints.isHintRegistered(QueryHint::kBBoxIntersectBucketThreshold));
    EXPECT_NEAR(0.718, q1_hints.bbox_intersect_bucket_threshold, EPS * 0.718);
    EXPECT_TRUE(check_serialized_rel_alg_dag(
        q1, {{QueryHint::kBBoxIntersectBucketThreshold, false}}));
  }
  {
    const auto q2 =
        "SELECT /*+ bbox_intersect_max_size(2021) */ a.id FROM geospatial_test a INNER "
        "JOIN "
        "geospatial_inner_join_test b ON ST_Contains(b.poly, a.p);";
    auto q2_hints = QR::get()->getParsedQueryHint(q2);
    EXPECT_TRUE(q2_hints.isHintRegistered(QueryHint::kBBoxIntersectMaxSize) &&
                q2_hints.bbox_intersect_max_size == 2021);
    EXPECT_TRUE(
        check_serialized_rel_alg_dag(q2, {{QueryHint::kBBoxIntersectMaxSize, false}}));
  }

  {
    const auto q3 =
        "SELECT /*+ bbox_intersect_bucket_threshold(0.718), "
        "bbox_intersect_max_size(2021) */ a.id "
        "FROM "
        "geospatial_test a INNER JOIN geospatial_inner_join_test b ON "
        "ST_Contains(b.poly, "
        "a.p);";
    auto q3_hints = QR::get()->getParsedQueryHint(q3);
    EXPECT_TRUE(q3_hints.isHintRegistered(QueryHint::kBBoxIntersectBucketThreshold) &&
                q3_hints.isHintRegistered(QueryHint::kBBoxIntersectMaxSize) &&
                q3_hints.bbox_intersect_max_size == 2021);
    EXPECT_NEAR(0.718, q3_hints.bbox_intersect_bucket_threshold, EPS * 0.718);
    EXPECT_TRUE(
        check_serialized_rel_alg_dag(q3,
                                     {{QueryHint::kBBoxIntersectBucketThreshold, false},
                                      {QueryHint::kBBoxIntersectMaxSize, false}}));
  }

  {
    const auto query =
        R"(SELECT /*+ bbox_intersect_allow_gpu_build */ a.id FROM geospatial_test a INNER JOIN geospatial_inner_join_test b ON ST_Contains(b.poly, a.p);)";
    const auto hints = QR::get()->getParsedQueryHint(query);
    EXPECT_TRUE(hints.isHintRegistered(QueryHint::kBBoxIntersectAllowGpuBuild));
    EXPECT_TRUE(hints.bbox_intersect_allow_gpu_build);
    EXPECT_TRUE(check_serialized_rel_alg_dag(
        query, {{QueryHint::kBBoxIntersectAllowGpuBuild, false}}));
  }
  {
    const auto q4 =
        "SELECT /*+ bbox_intersect_bucket_threshold(0.1) */ a.id FROM geospatial_test a "
        "INNER "
        "JOIN geospatial_inner_join_test b ON ST_Contains(b.poly, a.p);";
    auto q4_hints = QR::get()->getParsedQueryHint(q4);
    EXPECT_TRUE(q4_hints.isHintRegistered(QueryHint::kBBoxIntersectBucketThreshold));
    EXPECT_NEAR(0.1, q4_hints.bbox_intersect_bucket_threshold, EPS * 0.1);
  }
  {
    const auto q5 =
        "SELECT /*+ bbox_intersect_keys_per_bin(0.1) */ a.id FROM geospatial_test a "
        "INNER "
        "JOIN geospatial_inner_join_test b ON ST_Contains(b.poly, a.p);";
    auto q5_hints = QR::get()->getParsedQueryHint(q5);
    EXPECT_TRUE(q5_hints.isHintRegistered(QueryHint::kBBoxIntersectKeysPerBin));
    EXPECT_NEAR(0.1, q5_hints.bbox_intersect_keys_per_bin, EPS * 0.1);
    EXPECT_TRUE(
        check_serialized_rel_alg_dag(q5, {{QueryHint::kBBoxIntersectKeysPerBin, false}}));
  }
  {
    const auto q6 =
        "SELECT /*+ bbox_intersect_keys_per_bin(19980909.01) */ a.id FROM "
        "geospatial_test a "
        "INNER "
        "JOIN geospatial_inner_join_test b ON ST_Contains(b.poly, a.p);";
    auto q6_hints = QR::get()->getParsedQueryHint(q6);
    EXPECT_TRUE(q6_hints.isHintRegistered(QueryHint::kBBoxIntersectKeysPerBin));
    EXPECT_NEAR(19980909.01, q6_hints.bbox_intersect_keys_per_bin, EPS * 19980909.01);
  }

  {
    const auto query_without_hint =
        "SELECT a.id FROM geospatial_test a INNER JOIN geospatial_inner_join_test b ON "
        "ST_Contains(b.poly, a.p);";
    auto query_without_hint_res = QR::get()->getParsedQueryHint(query_without_hint);
    EXPECT_TRUE(!query_without_hint_res.isAnyQueryHintDelivered());
  }

  {
    const auto wrong_q1 =
        "SELECT /*+ bbox_intersect_bucket_threshold(-0.718) */ a.id FROM geospatial_test "
        "a "
        "INNER "
        "JOIN geospatial_inner_join_test b ON ST_Contains(b.poly, a.p);";
    auto wrong_q1_hints = QR::get()->getParsedQueryHint(wrong_q1);
    EXPECT_TRUE(
        !wrong_q1_hints.isHintRegistered(QueryHint::kBBoxIntersectBucketThreshold));
  }

  {
    const auto wrong_q2 =
        "SELECT /*+ bbox_intersect_bucket_threshold(91.718) */ a.id FROM geospatial_test "
        "a "
        "INNER "
        "JOIN geospatial_inner_join_test b ON ST_Contains(b.poly, a.p);";
    auto wrong_q2_hints = QR::get()->getParsedQueryHint(wrong_q2);
    EXPECT_TRUE(
        !wrong_q2_hints.isHintRegistered(QueryHint::kBBoxIntersectBucketThreshold));
  }

  {
    const auto wrong_q3 =
        "SELECT /*+ bbox_intersect_max_size(-2021) */ a.id FROM geospatial_test a INNER "
        "JOIN geospatial_inner_join_test b ON ST_Contains(b.poly, a.p);";
    auto wrong_q3_hints = QR::get()->getParsedQueryHint(wrong_q3);
    EXPECT_TRUE(!wrong_q3_hints.isHintRegistered(QueryHint::kBBoxIntersectMaxSize));
  }
  {
    const auto wrong_q4 =
        "SELECT /*+ bbox_intersect_keys_per_bin(-0.1) */ a.id FROM geospatial_test a "
        "INNER "
        "JOIN geospatial_inner_join_test b ON ST_Contains(b.poly, a.p);";
    auto wrong_q4_hints = QR::get()->getParsedQueryHint(wrong_q4);
    EXPECT_TRUE(!wrong_q4_hints.isHintRegistered(QueryHint::kBBoxIntersectKeysPerBin));
  }
  {
    // bbox_intersect_keys_per_bin needs to below then DOUBLE_MAX
    auto double_max = std::to_string(std::numeric_limits<double>::max());
    const auto wrong_q5 =
        "SELECT /*+ bbox_intersect_keys_per_bin(" + double_max +
        ") */ a.id "
        "FROM geospatial_test a INNER JOIN geospatial_inner_join_test b "
        "ON ST_Contains(b.poly, a.p);";
    auto wrong_q5_hints = QR::get()->getParsedQueryHint(wrong_q5);
    EXPECT_TRUE(!wrong_q5_hints.isHintRegistered(QueryHint::kBBoxIntersectKeysPerBin));
  }
}

TEST(QueryHint, QueryLayoutHintWithEnablingColumnarOutput) {
  ScopeGuard reset_columnar_output = [orig_columnar_output = g_enable_columnar_output] {
    g_enable_columnar_output = orig_columnar_output;
  };
  g_enable_columnar_output = true;

  const auto q1 = "SELECT /*+ columnar_output */ * FROM SQL_HINT_DUMMY";
  const auto q2 = "SELECT /*+ rowwise_output */ * FROM SQL_HINT_DUMMY";
  const auto q3 = "SELECT /*+ columnar_output, rowwise_output */ * FROM SQL_HINT_DUMMY";
  const auto q4 = "SELECT /*+ rowwise_output, columnar_output */ * FROM SQL_HINT_DUMMY";
  const auto q5 =
      "SELECT /*+ rowwise_output, columnar_output, rowwise_output */ * FROM "
      "SQL_HINT_DUMMY";
  const auto q6 = "SELECT /*+ rowwise_output, rowwise_output */ * FROM SQL_HINT_DUMMY";
  const auto q7 = "SELECT /*+ columnar_output, columnar_output */ * FROM SQL_HINT_DUMMY";
  {
    auto query_hints = QR::get()->getParsedQueryHint(q1);
    auto hint_enabled = query_hints.isHintRegistered(QueryHint::kColumnarOutput);
    EXPECT_FALSE(hint_enabled);
  }

  {
    auto query_hints = QR::get()->getParsedQueryHint(q2);
    auto hint_enabled = query_hints.isHintRegistered(QueryHint::kRowwiseOutput);
    EXPECT_TRUE(hint_enabled);
    EXPECT_TRUE(check_serialized_rel_alg_dag(q2, {{QueryHint::kRowwiseOutput, false}}));
  }

  {
    auto query_hints = QR::get()->getParsedQueryHint(q3);
    auto hint_enabled = query_hints.isAnyQueryHintDelivered();
    EXPECT_FALSE(hint_enabled);
  }

  {
    auto query_hints = QR::get()->getParsedQueryHint(q4);
    auto hint_enabled = query_hints.isAnyQueryHintDelivered();
    EXPECT_FALSE(hint_enabled);
  }

  {
    auto query_hints = QR::get()->getParsedQueryHint(q5);
    auto hint_enabled = query_hints.isAnyQueryHintDelivered();
    EXPECT_FALSE(hint_enabled);
  }

  {
    auto query_hints = QR::get()->getParsedQueryHint(q6);
    auto hint_enabled = query_hints.isHintRegistered(QueryHint::kRowwiseOutput);
    EXPECT_TRUE(hint_enabled);
    EXPECT_TRUE(check_serialized_rel_alg_dag(q6, {{QueryHint::kRowwiseOutput, false}}));
  }

  {
    auto query_hints = QR::get()->getParsedQueryHint(q7);
    auto hint_enabled = query_hints.isHintRegistered(QueryHint::kColumnarOutput);
    EXPECT_FALSE(hint_enabled);
  }
}

TEST(QueryHint, QueryLayoutHintWithoutEnablingColumnarOutput) {
  ScopeGuard reset_columnar_output = [orig_columnar_output = g_enable_columnar_output] {
    g_enable_columnar_output = orig_columnar_output;
  };
  g_enable_columnar_output = false;

  const auto q1 = "SELECT /*+ columnar_output */ * FROM SQL_HINT_DUMMY";
  const auto q2 = "SELECT /*+ rowwise_output */ * FROM SQL_HINT_DUMMY";
  const auto q3 = "SELECT /*+ columnar_output, rowwise_output */ * FROM SQL_HINT_DUMMY";
  const auto q4 = "SELECT /*+ rowwise_output, columnar_output */ * FROM SQL_HINT_DUMMY";
  const auto q5 =
      "SELECT /*+ rowwise_output, columnar_output, rowwise_output */ * FROM "
      "SQL_HINT_DUMMY";
  const auto q6 = "SELECT /*+ rowwise_output, rowwise_output */ * FROM SQL_HINT_DUMMY";
  const auto q7 = "SELECT /*+ columnar_output, columnar_output */ * FROM SQL_HINT_DUMMY";
  {
    auto query_hints = QR::get()->getParsedQueryHint(q1);
    auto hint_enabled = query_hints.isHintRegistered(QueryHint::kColumnarOutput);
    EXPECT_TRUE(hint_enabled);
    EXPECT_TRUE(check_serialized_rel_alg_dag(q1, {{QueryHint::kColumnarOutput, false}}));
  }

  {
    auto query_hints = QR::get()->getParsedQueryHint(q2);
    auto hint_enabled = query_hints.isHintRegistered(QueryHint::kRowwiseOutput);
    EXPECT_FALSE(hint_enabled);
  }

  {
    auto query_hints = QR::get()->getParsedQueryHint(q3);
    auto hint_enabled = query_hints.isAnyQueryHintDelivered();
    EXPECT_FALSE(hint_enabled);
  }

  {
    auto query_hints = QR::get()->getParsedQueryHint(q4);
    auto hint_enabled = query_hints.isAnyQueryHintDelivered();
    EXPECT_FALSE(hint_enabled);
  }

  {
    auto query_hints = QR::get()->getParsedQueryHint(q5);
    auto hint_enabled = query_hints.isAnyQueryHintDelivered();
    EXPECT_FALSE(hint_enabled);
  }

  {
    auto query_hints = QR::get()->getParsedQueryHint(q6);
    auto hint_enabled = query_hints.isHintRegistered(QueryHint::kRowwiseOutput);
    EXPECT_FALSE(hint_enabled);
  }

  {
    auto query_hints = QR::get()->getParsedQueryHint(q7);
    auto hint_enabled = query_hints.isHintRegistered(QueryHint::kColumnarOutput);
    EXPECT_TRUE(hint_enabled);
    EXPECT_TRUE(check_serialized_rel_alg_dag(q7, {{QueryHint::kColumnarOutput, false}}));
  }
}

TEST(QueryHint, UDF) {
  ScopeGuard reset_columnar_output = [orig_columnar_output = g_enable_columnar_output] {
    g_enable_columnar_output = orig_columnar_output;
  };
  g_enable_columnar_output = false;

  const auto q1 =
      "SELECT out0 FROM TABLE(get_max_with_row_offset(cursor(SELECT /*+ columnar_output "
      "*/ key FROM SQL_HINT_DUMMY)));";
  const auto q2 =
      "SELECT out0 FROM TABLE(get_max_with_row_offset(cursor(SELECT /*+ columnar_output, "
      "cpu_mode */ key FROM SQL_HINT_DUMMY)));";
  {
    auto query_hints = QR::get()->getParsedQueryHints(q1);
    EXPECT_TRUE(query_hints);
    EXPECT_EQ(query_hints->size(), static_cast<size_t>(1));
    EXPECT_TRUE(query_hints->begin()->second.begin()->second.isHintRegistered(
        QueryHint::kColumnarOutput));
    EXPECT_TRUE(check_serialized_rel_alg_dag(q1, {{QueryHint::kColumnarOutput, false}}));
  }
  {
    auto query_hints = QR::get()->getParsedQueryHints(q2);
    EXPECT_TRUE(query_hints);
    EXPECT_EQ(query_hints->size(), static_cast<size_t>(1));
    EXPECT_TRUE(query_hints->begin()->second.begin()->second.isHintRegistered(
        QueryHint::kColumnarOutput));
    EXPECT_TRUE(query_hints->begin()->second.begin()->second.isHintRegistered(
        QueryHint::kCpuMode));
    EXPECT_TRUE(check_serialized_rel_alg_dag(
        q2, {{QueryHint::kCpuMode, false}, {QueryHint::kColumnarOutput, false}}));
  }
}

TEST(QueryHint, PerQueryBlockHint) {
  ScopeGuard reset_columnar_output = [orig_columnar_output = g_enable_columnar_output] {
    g_enable_columnar_output = orig_columnar_output;
  };
  g_enable_columnar_output = false;

  const auto q1 =
      "SELECT /*+ cpu_mode */ T2.k FROM SQL_HINT_DUMMY T1, (SELECT /*+ columnar_output "
      "*/ key as k FROM SQL_HINT_DUMMY WHERE key = 1) T2 WHERE T1.key = T2.k;";
  const auto q2 =
      "SELECT /*+ cpu_mode */ out0 FROM TABLE(get_max_with_row_offset(cursor(SELECT /*+ "
      "columnar_output */ key FROM SQL_HINT_DUMMY)));";
  // to recognize query hint for a specific query block, we need more complex hint getter
  // func in QR but for test, it is enough to check the functionality in brute-force
  // manner
  auto check_registered_hint =
      [](std::unordered_map<const RelAlgNode*,
                            std::unordered_map<unsigned, RegisteredQueryHint>>& hints) {
        // Calcite may retain bookkeeping entries for additional relational nodes. The
        // invariant is that each query-block hint is attached exactly once and that the
        // outer and inner hints never collapse onto the same node.
        size_t columnar_hint_count = 0;
        size_t cpu_mode_hint_count = 0;
        for (auto& kv : hints) {
          for (auto& kv2 : kv.second) {
            auto hint = kv2.second;
            const auto has_columnar_hint =
                hint.isHintRegistered(QueryHint::kColumnarOutput);
            const auto has_cpu_mode_hint = hint.isHintRegistered(QueryHint::kCpuMode);
            EXPECT_FALSE(has_columnar_hint && has_cpu_mode_hint);
            columnar_hint_count += has_columnar_hint ? 1 : 0;
            cpu_mode_hint_count += has_cpu_mode_hint ? 1 : 0;
          }
        }
        EXPECT_EQ(size_t{1}, columnar_hint_count);
        EXPECT_EQ(size_t{1}, cpu_mode_hint_count);
      };
  {
    auto query_hints = QR::get()->getParsedQueryHints(q1);
    EXPECT_TRUE(query_hints);
    check_registered_hint(query_hints.value());
  }
  {
    auto query_hints = QR::get()->getParsedQueryHints(q2);
    EXPECT_TRUE(query_hints);
    check_registered_hint(query_hints.value());
  }
}

TEST(QueryHint, WindowFunction) {
  ScopeGuard reset_columnar_output = [orig_columnar_output = g_enable_columnar_output] {
    g_enable_columnar_output = orig_columnar_output;
  };
  g_enable_columnar_output = false;

  const auto q1 =
      "SELECT /*+ columnar_output */ str1, timestampdiff(minute, lag(ts1) over "
      "(partition by str1 order by ts1), ts2) as m_el FROM SQL_HINT_DUMMY;";
  {
    auto query_hints = QR::get()->getParsedQueryHints(q1);
    EXPECT_TRUE(query_hints);
    for (auto& kv : *query_hints) {
      auto& query_hint_map = kv.second;
      for (auto& kv2 : query_hint_map) {
        auto query_hint = kv2.second;
        EXPECT_TRUE(query_hint.isHintRegistered(QueryHint::kColumnarOutput));
      }
    }
    EXPECT_TRUE(check_serialized_rel_alg_dag(q1, {{QueryHint::kColumnarOutput, false}}));
  }
  const auto q2 =
      "SELECT /*+ columnar_output */ count(1) FROM (SELECT /*+ columnar_output */ str1, "
      "timestampdiff(minute, lag(ts1) over (partition by str1 order by ts1), ts2) as "
      "m_el FROM SQL_HINT_DUMMY) T1 WHERE T1.m_el < 30;";
  {
    auto query_hints = QR::get()->getParsedQueryHints(q2);
    EXPECT_TRUE(query_hints);
    for (auto& kv : *query_hints) {
      auto& query_hint_map = kv.second;
      for (auto& kv2 : query_hint_map) {
        auto query_hint = kv2.second;
        EXPECT_TRUE(query_hint.isHintRegistered(QueryHint::kColumnarOutput));
      }
    }
    EXPECT_TRUE(check_serialized_rel_alg_dag(q2, {{QueryHint::kColumnarOutput, false}}));
  }
  const auto q3 =
      "select /*+ columnar_output */ *, 1 * v1 / (v2 + 0.01) as v3 from (select /*+ "
      "cpu_mode */ str, ts, lat, lon, distance_in_meters( lag(lon) over ( partition by "
      "str order by ts ), lag(lat) over ( partition by str order by ts ), lon, lat ) as "
      "v1, timestampdiff( second, lag(ts) over ( partition by str order by ts ), ts ) as "
      "v2 from complex_windowing) order by v3;";
  EXPECT_EQ(QR::get()->runSQL(q3, ExecutorDeviceType::CPU)->colCount(),
            static_cast<size_t>(7));
  const auto q4 =
      "select /*+ g_cpu_mode */ *, 1 * v1 / (v2 + 0.01) as v3 from (select str, ts, lat, "
      "lon, distance_in_meters( lag(lon) over ( partition by str order by ts ), lag(lat) "
      "over ( partition by str order by ts ), lon, lat ) as v1, timestampdiff( second, "
      "lag(ts) over ( partition by str order by ts ), ts ) as v2 from complex_windowing) "
      "order by v3;";
  EXPECT_EQ(QR::get()->runSQL(q4, ExecutorDeviceType::CPU)->colCount(),
            static_cast<size_t>(7));
  const auto q5 =
      "select /*+ cpu_mode */ *, 1 * v1 / (v2 + 0.01) as v3 from (select str, ts, lat, "
      "lon, distance_in_meters( lag(lon) over ( partition by str order by ts ), lag(lat) "
      "over ( partition by str order by ts ), lon, lat ) as v1, timestampdiff( second, "
      "lag(ts) over ( partition by str order by ts ), ts ) as v2 from complex_windowing) "
      "order by v3;";
  EXPECT_EQ(QR::get()->runSQL(q5, ExecutorDeviceType::CPU)->colCount(),
            static_cast<size_t>(7));
}

TEST(QueryHint, SiblingJoinsKeepLocalHashTableHints) {
  ScopeGuard restore = [rewrites = g_enable_experimental_query_rewrites,
                        bbox = g_enable_bbox_intersect_hashjoin] {
    g_enable_experimental_query_rewrites = rewrites;
    g_enable_bbox_intersect_hashjoin = bbox;
    QR::get()->clearCpuMemory();
  };
  g_enable_bbox_intersect_hashjoin = true;
  const auto query = [](const std::string& second_hint) {
    return "SELECT /*+ g_bbox_intersect_max_size(9999) */ x.id, y.id FROM "
           "(SELECT /*+ bbox_intersect_max_size(7777) */ a.id FROM geospatial_test a "
           "JOIN geospatial_inner_join_test b ON ST_Contains(b.poly, a.p)) x JOIN "
           "(SELECT " +
           second_hint +
           " b.id FROM geospatial_inner_join_test b "
           "JOIN geospatial_test a ON ST_Contains(a.poly, b.p)) y ON x.id=y.id;";
  };
  for (const bool rewrites : {false, true}) {
    SCOPED_TRACE(rewrites);
    g_enable_experimental_query_rewrites = rewrites;
    QR::get()->clearCpuMemory();
    run_query(query(""), ExecutorDeviceType::CPU);
    ASSERT_EQ(size_t(2),
              QR::get()->getNumberOfCachedItem(QueryRunner::CacheItemStatus::ALL,
                                               CacheItemType::BBOX_INTERSECT_HT));
    QR::get()->clearCpuMemory();
    run_query(query("/*+ bbox_intersect_no_cache */"), ExecutorDeviceType::CPU);
    ASSERT_EQ(size_t(1),
              QR::get()->getNumberOfCachedItem(QueryRunner::CacheItemStatus::ALL,
                                               CacheItemType::BBOX_INTERSECT_HT));
    std::set<QueryPlanHash> visited;
    const auto cached = getCachedHashTable(visited, CacheItemType::BBOX_INTERSECT_HT);
    ASSERT_TRUE(cached.second);
    EXPECT_FALSE(cached.second->isHintRegistered(QueryHint::kBBoxIntersectNoCache));
    EXPECT_EQ(size_t(9999), cached.second->bbox_intersect_max_size);
  }
}

TEST(QueryHint, BinaryJoinHashHintDoesNotEscapeItsLevel) {
  ScopeGuard cleanup = [] { QR::get()->clearCpuMemory(); };
  const std::string q =
      "SELECT a.id FROM geospatial_test a JOIN geospatial_inner_join_test b "
      "ON a.id=b.id JOIN subquery_test c ON a.id=c.x;";
  for (const int owner : {-1, 0, 1}) {
    SCOPED_TRACE(owner);
    QR::get()->clearCpuMemory();
    auto dag = QR::get()->getRelAlgDag(q);
    const RelLeftDeepInnerJoin* join = nullptr;
    dag->eachNode([&](const RelAlgNode* node) {
      if (auto candidate = dynamic_cast<const RelLeftDeepInnerJoin*>(node)) {
        if (candidate->inputCount() == 3) {
          join = candidate;
        }
      }
    });
    ASSERT_NE(nullptr, join);
    const auto originals = join->getOriginalJoins();
    ASSERT_EQ(size_t(2), originals.size());
    size_t build_rows = 0;
    if (owner >= 0) {
      RegisteredQueryHint hint;
      hint.registerHint(QueryHint::kforceBaselineHashJoin);
      hint.force_baseline_hash_join = true;
      hint.registerHint(QueryHint::kforceOneToManyHashJoin);
      hint.force_one_to_many_hash_join = true;
      const auto* binary = originals.at(owner).get();
      dag->getQueryHints()[binary].emplace(binary->getId(), hint);
      const auto scan = dynamic_cast<const RelScan*>(binary->getInput(1));
      ASSERT_NE(nullptr, scan);
      const auto fragmenter = scan->getTableDescriptor()->fragmenter;
      ASSERT_NE(nullptr, fragmenter);
      build_rows = fragmenter->getNumRows();
    }
    RelAlgExecutor ra(
        QR::get()->getExecutor().get(), std::move(dag), *QR::get()->getSession());
    auto eo = QR::defaultExecutionOptionsForRunSQL();
    eo.table_reordering = true;
    ra.executeRelAlgQuery(
        CompilationOptions::defaults(ExecutorDeviceType::CPU), eo, false, false, nullptr);
    const auto count = [](CacheItemType type) {
      return QR::get()->getNumberOfCachedItem(QueryRunner::CacheItemStatus::ALL, type);
    };
    EXPECT_EQ(owner < 0 ? 2u : 1u, count(CacheItemType::PERFECT_HT));
    ASSERT_EQ(owner < 0 ? 0u : 1u, count(CacheItemType::BASELINE_HT));
    if (owner >= 0) {
      std::set<QueryPlanHash> visited;
      const auto cached = QR::get()->getCachedHashtableWithoutCacheKey(
          visited, CacheItemType::BASELINE_HT, DataRecyclerUtil::CPU_DEVICE_IDENTIFIER);
      ASSERT_TRUE(std::get<1>(cached));
      EXPECT_EQ(HashType::OneToMany, std::get<1>(cached)->getLayout());
      EXPECT_EQ(build_rows, std::get<1>(cached)->getEmittedKeysCount());
      const auto perfect = QR::get()->getCachedHashtableWithoutCacheKey(
          visited, CacheItemType::PERFECT_HT, DataRecyclerUtil::CPU_DEVICE_IDENTIFIER);
      ASSERT_TRUE(std::get<1>(perfect));
      EXPECT_EQ(HashType::OneToOne, std::get<1>(perfect)->getLayout());
    }
  }
}

TEST(QueryHint, GlobalHint_BoundingBox_Intersect) {
  ScopeGuard reset_loop_join_state = [orig_bbox_intersect_hash_join =
                                          g_enable_bbox_intersect_hashjoin] {
    g_enable_bbox_intersect_hashjoin = orig_bbox_intersect_hash_join;
  };
  g_enable_bbox_intersect_hashjoin = true;

  // testing global query hint for bounding box intersection is tricky since we apply all
  // registered hint during hashtable building time, so it's hard to get the result at
  // that time instead by exploiting cached hashtable we can check whether hints are
  // registered & applied correctly in indirect manner

  // q1 and q2: global query hint registered to the main query block
  const auto q1 =
      "SELECT /*+ g_bbox_intersect_no_cache */ t1.ID FROM (SELECT a.id FROM "
      "geospatial_test a "
      "INNER JOIN geospatial_inner_join_test b ON ST_Contains(b.poly, a.p)) T1;";
  {
    auto res = run_query(q1, ExecutorDeviceType::CPU);
    auto numCachedBBoxIntersectHashTable = QR::get()->getNumberOfCachedItem(
        QueryRunner::CacheItemStatus::ALL, CacheItemType::BBOX_INTERSECT_HT);
    EXPECT_EQ(numCachedBBoxIntersectHashTable, static_cast<size_t>(0));
    EXPECT_TRUE(
        check_serialized_rel_alg_dag(q1, {{QueryHint::kBBoxIntersectNoCache, true}}));
  }

  if (QR::get()->gpusPresent()) {
    const auto q2 =
        "SELECT /*+ g_bbox_intersect_allow_gpu_build */ t1.ID FROM (SELECT a.id FROM "
        "geospatial_test a INNER JOIN geospatial_inner_join_test b ON "
        "ST_Contains(b.poly, a.p)) T1;";
    auto res = run_query(q2, ExecutorDeviceType::GPU);
    auto numCachedBBoxIntersectHashTable = QR::get()->getNumberOfCachedItem(
        QueryRunner::CacheItemStatus::ALL, CacheItemType::BBOX_INTERSECT_HT);
    EXPECT_EQ(numCachedBBoxIntersectHashTable, static_cast<size_t>(0));
    EXPECT_TRUE(check_serialized_rel_alg_dag(
        q2, {{QueryHint::kBBoxIntersectAllowGpuBuild, true}}));
  }

  // q3 and q4: two (e.g., multiple) subqueries and we disallow to put hashtable to
  // cache for one of them so we should have just a single hashtable for bounding box
  // intersect with registered global hint
  std::set<QueryPlanHash> visited_hashtable_key;
  const auto q3 =
      "SELECT /*+ g_bbox_intersect_max_size(7777) */ t1.ID, t2.ID FROM \n"
      "(SELECT a.id FROM geospatial_test a INNER JOIN geospatial_inner_join_test b ON "
      "ST_Contains(b.poly, a.p)) T1, \n"
      "(SELECT /*+ bbox_intersect_no_cache */ a.id FROM geospatial_test a INNER JOIN "
      "geospatial_inner_join_test b ON ST_Contains(b.poly, a.p)) T2 \n"
      "WHERE t1.ID = t2.ID;";
  {
    auto res = run_query(q3, ExecutorDeviceType::CPU);
    auto cached_ht_info =
        getCachedHashTable(visited_hashtable_key, CacheItemType::BBOX_INTERSECT_HT);
    auto query_hint = cached_ht_info.second;
    EXPECT_TRUE(query_hint.has_value());
    EXPECT_EQ(query_hint->bbox_intersect_max_size, static_cast<size_t>(7777));
    auto numCachedBBoxIntersectHashTable = QR::get()->getNumberOfCachedItem(
        QueryRunner::CacheItemStatus::ALL, CacheItemType::BBOX_INTERSECT_HT);
    EXPECT_EQ(numCachedBBoxIntersectHashTable, static_cast<size_t>(1));
    QR::get()->clearCpuMemory();
    visited_hashtable_key.clear();
    EXPECT_TRUE(check_serialized_rel_alg_dag(q3,
                                             {{QueryHint::kBBoxIntersectNoCache, false},
                                              {QueryHint::kBBoxIntersectMaxSize, true}}));
  }

  if (QR::get()->gpusPresent()) {
    const auto q4 =
        "SELECT /*+ g_bbox_intersect_bucket_threshold(0.718) */ t1.ID, t2.ID FROM \n"
        "(SELECT a.id FROM geospatial_test a INNER JOIN geospatial_inner_join_test b "
        "ON "
        "ST_Contains(b.poly, a.p)) T1,\n"
        "(SELECT /*+ bbox_intersect_allow_gpu_build */ a.id FROM geospatial_test a "
        "INNER JOIN "
        "geospatial_inner_join_test b ON ST_Contains(b.poly, a.p)) T2\n"
        "WHERE t1.ID = t2.ID;";
    auto res = run_query(q4, ExecutorDeviceType::GPU);
    auto cached_ht_info =
        getCachedHashTable(visited_hashtable_key, CacheItemType::BBOX_INTERSECT_HT);
    auto query_hint = cached_ht_info.second;
    EXPECT_TRUE(query_hint.has_value());
    EXPECT_NEAR(0.718, query_hint->bbox_intersect_bucket_threshold, EPS * 0.718);
    auto numCachedBBoxIntersectHashTable = QR::get()->getNumberOfCachedItem(
        QueryRunner::CacheItemStatus::ALL, CacheItemType::BBOX_INTERSECT_HT);
    EXPECT_EQ(numCachedBBoxIntersectHashTable, static_cast<size_t>(1));
    QR::get()->clearCpuMemory();
    visited_hashtable_key.clear();
    EXPECT_TRUE(
        check_serialized_rel_alg_dag(q4,
                                     {{QueryHint::kBBoxIntersectAllowGpuBuild, false},
                                      {QueryHint::kBBoxIntersectBucketThreshold, true}}));
  }

  // q5, q6 and q7: a subquery block which is allowed to interact with hashtable cache
  // should have the info related to both global and local query hint(s)
  const auto q5 =
      "SELECT /*+ g_bbox_intersect_keys_per_bin(0.1) */ t1.ID, t2.ID FROM \n"
      "(SELECT /*+ bbox_intersect_max_size(7777) */ a.id FROM geospatial_test a INNER "
      "JOIN "
      "geospatial_inner_join_test b ON ST_Contains(b.poly, a.p)) T1,\n"
      "(SELECT /*+ bbox_intersect_no_cache */ a.id FROM geospatial_test a INNER JOIN "
      "geospatial_inner_join_test b ON ST_Contains(b.poly, a.p)) T2\n"
      "WHERE t1.ID = t2.ID;";
  {
    auto res = run_query(q5, ExecutorDeviceType::CPU);
    auto cached_ht_info =
        getCachedHashTable(visited_hashtable_key, CacheItemType::BBOX_INTERSECT_HT);
    auto query_hint = cached_ht_info.second;
    EXPECT_TRUE(query_hint.has_value());
    EXPECT_NEAR(0.1, query_hint->bbox_intersect_keys_per_bin, EPS * 0.1);
    EXPECT_EQ(query_hint->bbox_intersect_max_size, static_cast<size_t>(7777));
    auto numCachedBBoxIntersectHashTable = QR::get()->getNumberOfCachedItem(
        QueryRunner::CacheItemStatus::ALL, CacheItemType::BBOX_INTERSECT_HT);
    EXPECT_EQ(numCachedBBoxIntersectHashTable, static_cast<size_t>(1));
    QR::get()->clearCpuMemory();
    visited_hashtable_key.clear();
    EXPECT_TRUE(
        check_serialized_rel_alg_dag(q5,
                                     {{QueryHint::kBBoxIntersectNoCache, false},
                                      {QueryHint::kBBoxIntersectKeysPerBin, true},
                                      {QueryHint::kBBoxIntersectMaxSize, false}}));
  }

  const auto q6 =
      "SELECT /*+ g_bbox_intersect_keys_per_bin(0.1) */ t1.ID, t2.ID FROM \n"
      "(SELECT /*+ g_bbox_intersect_bucket_threshold(0.718) */ a.id FROM "
      "geospatial_test a "
      "INNER JOIN geospatial_inner_join_test b ON ST_Contains(b.poly, a.p)) T1,\n"
      "(SELECT /*+ bbox_intersect_no_cache */ a.id FROM geospatial_test a INNER JOIN "
      "geospatial_inner_join_test b ON ST_Contains(b.poly, a.p)) T2\n"
      "WHERE t1.ID = t2.ID;";
  {
    auto res = run_query(q6, ExecutorDeviceType::CPU);
    auto cached_ht_info =
        getCachedHashTable(visited_hashtable_key, CacheItemType::BBOX_INTERSECT_HT);
    auto query_hint = cached_ht_info.second;
    EXPECT_TRUE(query_hint.has_value());
    EXPECT_NEAR(0.1, query_hint->bbox_intersect_keys_per_bin, EPS * 0.1);
    EXPECT_NEAR(0.718, query_hint->bbox_intersect_bucket_threshold, EPS * 0.718);
    auto numCachedBBoxIntersectHashTable = QR::get()->getNumberOfCachedItem(
        QueryRunner::CacheItemStatus::ALL, CacheItemType::BBOX_INTERSECT_HT);
    EXPECT_EQ(numCachedBBoxIntersectHashTable, static_cast<size_t>(1));
    QR::get()->clearCpuMemory();
    visited_hashtable_key.clear();
    EXPECT_TRUE(
        check_serialized_rel_alg_dag(q6,
                                     {{QueryHint::kBBoxIntersectNoCache, false},
                                      {QueryHint::kBBoxIntersectKeysPerBin, true},
                                      {QueryHint::kBBoxIntersectBucketThreshold, true}}));
  }

  const auto q7 =
      "SELECT /*+ g_bbox_intersect_max_size(7777) */ t1.ID, t2.ID FROM \n"
      "(SELECT /*+ bbox_intersect_keys_per_bin(0.1) */ a.id FROM geospatial_test a "
      "INNER JOIN "
      "geospatial_inner_join_test b ON ST_Contains(b.poly, a.p)) T1,\n"
      "(SELECT /*+ bbox_intersect_no_cache */ a.id FROM geospatial_test a INNER JOIN "
      "geospatial_inner_join_test b ON ST_Contains(b.poly, a.p)) T2\n"
      "WHERE t1.ID = t2.ID;";
  {
    auto res = run_query(q7, ExecutorDeviceType::CPU);
    auto cached_ht_info =
        getCachedHashTable(visited_hashtable_key, CacheItemType::BBOX_INTERSECT_HT);
    auto query_hint = cached_ht_info.second;
    EXPECT_TRUE(query_hint.has_value());
    EXPECT_NEAR(0.1, query_hint->bbox_intersect_keys_per_bin, EPS * 0.1);
    EXPECT_EQ(query_hint->bbox_intersect_max_size, static_cast<size_t>(7777));
    auto numCachedBBoxIntersectHashTable = QR::get()->getNumberOfCachedItem(
        QueryRunner::CacheItemStatus::ALL, CacheItemType::BBOX_INTERSECT_HT);
    EXPECT_EQ(numCachedBBoxIntersectHashTable, static_cast<size_t>(1));
    QR::get()->clearCpuMemory();
    visited_hashtable_key.clear();
    EXPECT_TRUE(
        check_serialized_rel_alg_dag(q7,
                                     {{QueryHint::kBBoxIntersectNoCache, false},
                                      {QueryHint::kBBoxIntersectKeysPerBin, false},
                                      {QueryHint::kBBoxIntersectMaxSize, true}}));
  }
}

TEST(QueryHint, GlobalHint_ResultsetLayoutAndCPUMode) {
  ScopeGuard reset_columnar_output = [orig_columnar_output = g_enable_columnar_output] {
    g_enable_columnar_output = orig_columnar_output;
  };
  g_enable_columnar_output = false;

  // check whether we can see the enabled global hint in the outer query block
  const auto q1 =
      "SELECT T2.k FROM SQL_HINT_DUMMY T1, (SELECT /*+ g_cpu_mode */ key as k FROM "
      "SQL_HINT_DUMMY WHERE key = 1) T2 WHERE T1.key = T2.k;";
  {
    auto global_query_hints = QR::get()->getParsedGlobalQueryHints(q1);
    CHECK(global_query_hints);
    EXPECT_TRUE(global_query_hints->isHintRegistered(QueryHint::kCpuMode));
    EXPECT_TRUE(check_serialized_rel_alg_dag(q1, {{QueryHint::kCpuMode, true}}));
  }

  // check whether inner query has enabled cpu hint
  const auto q2 =
      "SELECT /*+ g_cpu_mode */ T2.k FROM SQL_HINT_DUMMY T1, (SELECT key as k FROM "
      "SQL_HINT_DUMMY WHERE key = 1) T2 WHERE T1.key = T2.k;";
  {
    auto global_query_hints = QR::get()->getParsedGlobalQueryHints(q2);
    EXPECT_TRUE(global_query_hints);
    EXPECT_TRUE(global_query_hints->isHintRegistered(QueryHint::kCpuMode));
    EXPECT_TRUE(check_serialized_rel_alg_dag(q2, {{QueryHint::kCpuMode, true}}));
  }

  // check whether we can see not only cpu mode hint but also global columnar output
  // hint
  const auto q3 =
      "SELECT /*+ cpu_mode */ out0 FROM TABLE(get_max_with_row_offset(cursor(SELECT "
      "/*+ "
      "g_columnar_output */ key FROM SQL_HINT_DUMMY)));";
  {
    auto query_hints = QR::get()->getParsedQueryHints(q3);
    EXPECT_TRUE(query_hints);
    bool found_local_hint = false;
    for (auto& kv : *query_hints) {
      for (auto& kv2 : kv.second) {
        auto& hint = kv2.second;
        if (hint.isAnyQueryHintDelivered()) {
          if (hint.isHintRegistered(QueryHint::kCpuMode)) {
            found_local_hint = true;
          }
        }
      }
    }
    EXPECT_TRUE(found_local_hint);
    auto global_query_hints = QR::get()->getParsedGlobalQueryHints(q3);
    EXPECT_TRUE(global_query_hints);
    EXPECT_TRUE(global_query_hints->isHintRegistered(QueryHint::kColumnarOutput));
    EXPECT_TRUE(check_serialized_rel_alg_dag(
        q3, {{QueryHint::kCpuMode, false}, {QueryHint::kColumnarOutput, true}}));
  }

  const auto q4 =
      "SELECT /*+ columnar_output */ out0 FROM "
      "TABLE(get_max_with_row_offset(cursor(SELECT /*+ g_rowwise_output */ key FROM "
      "SQL_HINT_DUMMY)));";
  {
    auto query_hints = QR::get()->getParsedQueryHints(q4);
    EXPECT_TRUE(query_hints);
    bool found_local_hint = false;
    for (auto& kv : *query_hints) {
      for (auto& kv2 : kv.second) {
        auto& hint = kv2.second;
        if (hint.isAnyQueryHintDelivered()) {
          if (hint.isHintRegistered(QueryHint::kColumnarOutput)) {
            found_local_hint = true;
          }
        }
      }
    }
    EXPECT_TRUE(found_local_hint);
    auto global_query_hints = QR::get()->getParsedGlobalQueryHints(q4);
    EXPECT_TRUE(global_query_hints);
    EXPECT_FALSE(global_query_hints->isHintRegistered(QueryHint::kRowwiseOutput));
    EXPECT_TRUE(check_serialized_rel_alg_dag(q4, {{QueryHint::kColumnarOutput, false}}));
  }

  // we disable columnar output so rowwise global hint is ignored too
  // thus we expect to see the enabled global columnar output hint
  const auto q5 =
      "SELECT /*+ g_rowwise_output */ out0 FROM "
      "TABLE(get_max_with_row_offset(cursor(SELECT /*+ g_columnar_output */ key FROM "
      "SQL_HINT_DUMMY)));";
  {
    auto query_hints = QR::get()->getParsedQueryHints(q5);
    EXPECT_TRUE(query_hints);
    bool columnar_enabled_local = false;
    bool rowwise_enabled_local = false;
    for (auto& kv : *query_hints) {
      for (auto& kv2 : kv.second) {
        auto& hint = kv2.second;
        if (hint.isAnyQueryHintDelivered()) {
          if (hint.isHintRegistered(QueryHint::kColumnarOutput)) {
            columnar_enabled_local = true;
          }
          if (hint.isHintRegistered(QueryHint::kRowwiseOutput)) {
            rowwise_enabled_local = true;
          }
        }
      }
    }
    EXPECT_TRUE(columnar_enabled_local);
    EXPECT_FALSE(rowwise_enabled_local);
    auto global_query_hints = QR::get()->getParsedGlobalQueryHints(q5);
    EXPECT_TRUE(global_query_hints);
    EXPECT_TRUE(global_query_hints->isHintRegistered(QueryHint::kColumnarOutput));
    EXPECT_FALSE(global_query_hints->isHintRegistered(QueryHint::kRowwiseOutput));
    EXPECT_TRUE(check_serialized_rel_alg_dag(q5, {{QueryHint::kColumnarOutput, true}}));
  }

  ScopeGuard reset_resultset_recycler_state =
      [orig_data_recycler = g_enable_data_recycler,
       orig_resultset_recycler = g_use_query_resultset_cache] {
        g_enable_data_recycler = orig_data_recycler,
        g_use_query_resultset_cache = orig_resultset_recycler;
      };
  g_enable_data_recycler = true;
  g_use_query_resultset_cache = true;

  // check the resultset hint for table function
  const auto q6 =
      "SELECT /*+ keep_table_function_result */ out0 FROM "
      "TABLE(get_max_with_row_offset(cursor(SELECT key FROM SQL_HINT_DUMMY)));";
  {
    auto global_query_hints = QR::get()->getParsedGlobalQueryHints(q6);
    EXPECT_TRUE(global_query_hints);
    EXPECT_TRUE(global_query_hints->isHintRegistered(QueryHint::kKeepTableFuncResult));
    EXPECT_TRUE(
        check_serialized_rel_alg_dag(q6, {{QueryHint::kKeepTableFuncResult, true}}));
  }

  // check the resultset hint for table function
  const auto q7 =
      "SELECT out0 FROM TABLE(get_max_with_row_offset(cursor(SELECT /*+ "
      "keep_table_function_result */ key FROM SQL_HINT_DUMMY)));";
  {
    auto global_query_hints = QR::get()->getParsedGlobalQueryHints(q7);
    EXPECT_TRUE(global_query_hints);
    EXPECT_TRUE(global_query_hints->isHintRegistered(QueryHint::kKeepTableFuncResult));
    EXPECT_TRUE(
        check_serialized_rel_alg_dag(q7, {{QueryHint::kKeepTableFuncResult, true}}));
  }
}

TEST(QueryHint, CudaBlockAndGridSizes) {
  if (QR::get()->gpusPresent()) {
    const auto unitary_executor = QR::get()->getExecutor();
    const auto default_grid_size = unitary_executor->gridSize();
    const auto default_block_size = unitary_executor->blockSize();
    auto query_gen = [](bool is_block_size_hint, std::string val) {
      std::string hint_name =
          is_block_size_hint ? "cuda_block_size" : "cuda_grid_size_multiplier";
      auto hint = hint_name + "(" + val + ")";
      return "SELECT /*+ " + hint + " */ COUNT(1) FROM SQL_HINT_DUMMY";
    };

    auto query_hint1 = QR::get()->getParsedQueryHint(query_gen(true, "10"));
    EXPECT_TRUE(query_hint1.isHintRegistered(QueryHint::kCudaBlockSize));
    EXPECT_TRUE(check_serialized_rel_alg_dag(query_gen(true, "10"),
                                             {{QueryHint::kCudaBlockSize, false}}));
    auto res1 = QR::get()->runSQL(query_gen(true, "10"), ExecutorDeviceType::GPU);
    CHECK_EQ(res1->getBlockSize(), (unsigned)10);
    res1 = QR::get()->runSQL(query_gen(true, "31"), ExecutorDeviceType::GPU);
    CHECK_EQ(res1->getBlockSize(), (unsigned)31);
    res1 = QR::get()->runSQL(query_gen(true, "32"), ExecutorDeviceType::GPU);
    CHECK_EQ(res1->getBlockSize(), (unsigned)32);
    res1 = QR::get()->runSQL(query_gen(true, "33"), ExecutorDeviceType::GPU);
    CHECK_EQ(res1->getBlockSize(), (unsigned)64);
    // check whether we use default grid and block sizes if no query hint is provided
    res1 = QR::get()->runSQL("SELECT * FROM SQL_HINT_DUMMY", ExecutorDeviceType::GPU);
    CHECK_EQ(res1->getBlockSize(), default_block_size);
    CHECK_EQ(res1->getGridSize(), default_grid_size);

    auto query_hint2 = QR::get()->getParsedQueryHint(query_gen(true, "-10"));
    EXPECT_TRUE(!query_hint2.isHintRegistered(QueryHint::kCudaBlockSize));
    auto query_hint3 = QR::get()->getParsedQueryHint(query_gen(true, "1.11"));
    EXPECT_TRUE(query_hint3.isHintRegistered(QueryHint::kCudaBlockSize));
    auto res2 = QR::get()->runSQL(query_gen(true, "1.11"), ExecutorDeviceType::GPU);
    CHECK_EQ(res2->getBlockSize(), (unsigned)1);
    auto query_hint4 = QR::get()->getParsedQueryHint(query_gen(true, "0"));
    EXPECT_TRUE(!query_hint4.isHintRegistered(QueryHint::kCudaBlockSize));
    auto query_hint5 = QR::get()->getParsedQueryHint(query_gen(true, "1026"));
    EXPECT_TRUE(!query_hint5.isHintRegistered(QueryHint::kCudaBlockSize));

    auto query_hint6 = QR::get()->getParsedQueryHint(query_gen(false, "4.44"));
    EXPECT_TRUE(query_hint6.isHintRegistered(QueryHint::kCudaGridSize));
    EXPECT_TRUE(check_serialized_rel_alg_dag(query_gen(false, "4.44"),
                                             {{QueryHint::kCudaGridSize, false}}));
    auto res3 = QR::get()->runSQL(query_gen(false, "4.44"), ExecutorDeviceType::GPU);
    CHECK_NE(res3->getGridSize(), default_grid_size);
    auto query_hint7 = QR::get()->getParsedQueryHint(query_gen(false, "-4.44"));
    EXPECT_TRUE(!query_hint7.isHintRegistered(QueryHint::kCudaGridSize));
    auto query_hint8 = QR::get()->getParsedQueryHint(query_gen(false, "0"));
    EXPECT_TRUE(!query_hint8.isHintRegistered(QueryHint::kCudaGridSize));
    auto query_hint9 = QR::get()->getParsedQueryHint(query_gen(false, "1026"));
    EXPECT_TRUE(!query_hint9.isHintRegistered(QueryHint::kCudaGridSize));

    auto query_hint10 = QR::get()->getParsedQueryHint(
        "SELECT /*+ cuda_opt_block_and_grid_sizes */ COUNT(1) FROM SQL_HINT_DUMMY");
    EXPECT_TRUE(query_hint10.isHintRegistered(QueryHint::kOptCudaBlockAndGridSizes));
    EXPECT_TRUE(check_serialized_rel_alg_dag(
        "SELECT /*+ cuda_opt_block_and_grid_sizes */ COUNT(1) FROM SQL_HINT_DUMMY",
        {{QueryHint::kOptCudaBlockAndGridSizes, false}}));

    auto query_hint11 = QR::get()->getParsedGlobalQueryHints(
        "SELECT /*+ g_cuda_opt_block_and_grid_sizes */ COUNT(1) FROM SQL_HINT_DUMMY");
    EXPECT_TRUE(query_hint11->isHintRegistered(QueryHint::kOptCudaBlockAndGridSizes));
    EXPECT_TRUE(check_serialized_rel_alg_dag(
        "SELECT /*+ g_cuda_opt_block_and_grid_sizes */ COUNT(1) FROM SQL_HINT_DUMMY",
        {{QueryHint::kOptCudaBlockAndGridSizes, true}}));

    auto query_hint12 = QR::get()->getParsedQueryHint(
        "SELECT /*+ cuda_opt_block_and_grid_sizes, cuda_block_size(512) */ COUNT(1) "
        "FROM "
        "SQL_HINT_DUMMY");
    EXPECT_TRUE(query_hint12.isHintRegistered(QueryHint::kOptCudaBlockAndGridSizes));
    EXPECT_TRUE(query_hint12.isHintRegistered(QueryHint::kCudaBlockSize));
    EXPECT_TRUE(
        check_serialized_rel_alg_dag("SELECT /*+ cuda_opt_block_and_grid_sizes, "
                                     "cuda_block_size(512) */ COUNT(1) FROM "
                                     "SQL_HINT_DUMMY",
                                     {{QueryHint::kCudaBlockSize, false},
                                      {QueryHint::kOptCudaBlockAndGridSizes, false}}));

    // grid_size should be greater or equal to one regardless of query hint value
    auto res4 = QR::get()->runSQL(query_gen(false, "0.000001"), ExecutorDeviceType::GPU);
    EXPECT_EQ(res4->getGridSize(), (unsigned)1);
    auto num_sms =
        QR::get()->getCatalog()->getDataMgr().getCudaMgr()->getMinNumMPsForAllDevices();
    EXPECT_GE(std::ceil(res4->getGridSize() / (double)num_sms), (unsigned)1);
  }
}

TEST(QueryHint, Watchdog) {
  ScopeGuard reset_flag = [orig = g_enable_watchdog] { g_enable_watchdog = orig; };
  const auto watchdog_on_query = "SELECT /*+ watchdog */ * FROM SQL_HINT_DUMMY";
  const auto watchdog_off_query = "SELECT /*+ watchdog_off */ * FROM SQL_HINT_DUMMY";
  {
    g_enable_watchdog = false;
    auto watchdog_on = QR::get()->getParsedQueryHint(watchdog_on_query);
    EXPECT_TRUE(watchdog_on.isHintRegistered(QueryHint::kWatchdog));
    EXPECT_TRUE(
        check_serialized_rel_alg_dag(watchdog_on_query, {{QueryHint::kWatchdog, false}}));
    auto watchdog_off = QR::get()->getParsedQueryHint(watchdog_off_query);
    EXPECT_TRUE(!watchdog_off.isHintRegistered(QueryHint::kWatchdogOff));
  }
  {
    g_enable_watchdog = true;
    auto watchdog_on = QR::get()->getParsedQueryHint(watchdog_on_query);
    EXPECT_TRUE(!watchdog_on.isHintRegistered(QueryHint::kWatchdog));
    auto watchdog_off = QR::get()->getParsedQueryHint(watchdog_off_query);
    EXPECT_TRUE(watchdog_off.isHintRegistered(QueryHint::kWatchdogOff));
    EXPECT_TRUE(check_serialized_rel_alg_dag(watchdog_off_query,
                                             {{QueryHint::kWatchdogOff, false}}));
  }
}

TEST(QueryHint, GpuWatchdogInterruptSignalsRegisteredModule) {
#ifdef HAVE_CUDA
  if (!QR::get()->gpusPresent()) {
    GTEST_SKIP() << "Requires CUDA";
  }
  ScopeGuard restore = [watchdog = g_enable_dynamic_watchdog,
                        non_kernel = g_enable_non_kernel_time_query_interrupt] {
    g_enable_dynamic_watchdog = watchdog;
    g_enable_non_kernel_time_query_interrupt = non_kernel;
  };
  g_enable_dynamic_watchdog = false;
  g_enable_non_kernel_time_query_interrupt = true;
  auto executor = Executor::getExecutor(1);
  auto mgr = executor->getDataMgr()->getCudaMgr();
  CUcontext previous;
  ASSERT_EQ(CUDA_SUCCESS, cuCtxGetCurrent(&previous));
  ScopeGuard restore_context = [previous] {
    EXPECT_EQ(CUDA_SUCCESS, cuCtxSetCurrent(previous));
  };
  mgr->setContext(0);
  // Only the module globals are used. No kernel is launched or timed out.
  constexpr char ptx[] = R"ptx(
.version 6.4
.target sm_70
.address_size 64
.visible .global .align 8 .u64 dw_cycle_budget;
.visible .global .align 8 .u64 dw_sm_cycle_start[1];
.visible .global .align 4 .u32 dw_abort;
.visible .global .align 4 .u32 runtime_interrupt_flag;
.visible .entry unused() { ret; }
)ptx";
  CUmodule module;
  ASSERT_EQ(CUDA_SUCCESS, cuModuleLoadData(&module, ptx));
  ScopeGuard unload = [module] { EXPECT_EQ(CUDA_SUCCESS, cuModuleUnload(module)); };
  CUdeviceptr dw, rt, budget;
  size_t size;
  ASSERT_EQ(CUDA_SUCCESS, cuModuleGetGlobal(&dw, &size, module, "dw_abort"));
  ASSERT_EQ(sizeof(uint32_t), size);
  ASSERT_EQ(CUDA_SUCCESS,
            cuModuleGetGlobal(&rt, &size, module, "runtime_interrupt_flag"));
  ASSERT_EQ(sizeof(uint32_t), size);
  ASSERT_EQ(CUDA_SUCCESS, cuModuleGetGlobal(&budget, &size, module, "dw_cycle_budget"));
  ASSERT_EQ(sizeof(uint64_t), size);
  // A different executor can simultaneously have a module on the same GPU.
  auto peer = Executor::getExecutor(2);
  CUmodule other_module;
  ASSERT_EQ(CUDA_SUCCESS, cuModuleLoadData(&other_module, ptx));
  ScopeGuard unload_peer = [&] { EXPECT_EQ(CUDA_SUCCESS, cuModuleUnload(other_module)); };
  CUdeviceptr peer_rt;
  ASSERT_EQ(CUDA_SUCCESS,
            cuModuleGetGlobal(&peer_rt, &size, other_module, "runtime_interrupt_flag"));
  ASSERT_EQ(sizeof(uint32_t), size);
  ASSERT_NE(rt, peer_rt);
  const std::string peer_session = "hint-module-peer";
  peer->enrollQuerySession(peer_session,
                           "SELECT",
                           "peer",
                           peer->getExecutorId(),
                           QuerySessionStatus::RUNNING_QUERY_KERNEL);
  ScopeGuard clear_peer = [&] { peer->clearQuerySessionStatus(peer_session, "peer"); };
  peer->registerGpuKernelInterrupt(other_module, 0, nullptr, true, 0);
  ScopeGuard unregister_peer = [&] { peer->unregisterActiveModule(0); };
  const std::string session = "hint-module-owner", submission = "hint-module-submission";
  for (const bool watchdog : {true, false}) {
    SCOPED_TRACE(watchdog);
    executor->enrollQuerySession(session,
                                 "SELECT",
                                 submission,
                                 executor->getExecutorId(),
                                 QuerySessionStatus::RUNNING_QUERY_KERNEL);
    ScopeGuard clear = [&] { executor->clearQuerySessionStatus(session, submission); };
    ASSERT_EQ(CUDA_SUCCESS, cuMemsetD32(dw, 0, 1));
    ASSERT_EQ(CUDA_SUCCESS, cuMemsetD32(rt, 0, 1));
    ASSERT_EQ(CUDA_SUCCESS, cuMemsetD32(budget, 0, 2));
    executor->registerGpuKernelInterrupt(
        module, 0, nullptr, !watchdog, watchdog ? 10000 : 0);
    ScopeGuard unregister = [&] { executor->unregisterActiveModule(0); };
    uint64_t armed = 0;
    ASSERT_EQ(CUDA_SUCCESS, cuMemcpyDtoH(&armed, budget, sizeof(armed)));
    EXPECT_EQ(watchdog, armed != 0);
    uint32_t signalled = 0;
    ASSERT_EQ(CUDA_SUCCESS, cuMemcpyDtoH(&signalled, dw, sizeof(signalled)));
    ASSERT_EQ(0u, signalled);
    ASSERT_FALSE(check_interrupt());
    executor->interrupt(session, session);
    EXPECT_TRUE(executor->checkNonKernelTimeInterrupted());
    ASSERT_EQ(CUDA_SUCCESS, cuMemcpyDtoH(&signalled, dw, sizeof(signalled)));
    EXPECT_EQ(static_cast<uint32_t>(watchdog), signalled);
    ASSERT_EQ(CUDA_SUCCESS, cuMemcpyDtoH(&signalled, rt, sizeof(signalled)));
    EXPECT_EQ(static_cast<uint32_t>(!watchdog), signalled);
    ASSERT_EQ(CUDA_SUCCESS, cuMemcpyDtoH(&signalled, peer_rt, sizeof(signalled)));
    EXPECT_EQ(0u, signalled);
    EXPECT_FALSE(peer->checkNonKernelTimeInterrupted());
    EXPECT_FALSE(check_interrupt());
  }
#else
  GTEST_SKIP() << "Requires CUDA";
#endif
}

TEST(QueryHint, GpuTimeLimitPartialBlock) {
  constexpr auto gpu = ExecutorDeviceType::GPU;
  if (skip_tests(gpu)) {
    GTEST_SKIP() << "Requires CUDA";
  }
  ScopeGuard restore = [watchdog = g_enable_dynamic_watchdog,
                        retry = g_allow_cpu_retry,
                        step_retry = g_allow_query_step_cpu_retry,
                        recycle = g_use_query_resultset_cache] {
    g_enable_dynamic_watchdog = watchdog;
    g_allow_cpu_retry = retry;
    g_allow_query_step_cpu_retry = step_retry;
    g_use_query_resultset_cache = recycle;
  };
  g_enable_dynamic_watchdog = false;
  g_allow_cpu_retry = g_allow_query_step_cpu_retry = g_use_query_resultset_cache = false;
  run_ddl_statement("CREATE TABLE wd_partial (k INT);");
  ScopeGuard drop = [] { run_ddl_statement("DROP TABLE wd_partial;"); };
  std::string insert = "INSERT INTO wd_partial VALUES ";
  for (int i = 0; i <= 256; ++i) {
    insert += (i ? ",(" : "(") + std::to_string(i) + ")";
  }
  run_query(insert + ";", ExecutorDeviceType::CPU);
  const std::string query =
      "SELECT /*+ query_time_limit(10000), cuda_block_size(128) */ "
      "COUNT(*) FROM wd_partial WHERE MOD(k, 7) = 3;";
  const auto hints = QR::get()->getParsedQueryHint(query);
  ASSERT_TRUE(hints.isHintRegistered(QueryHint::kQueryTimeLimit));
  ASSERT_TRUE(hints.isHintRegistered(QueryHint::kCudaBlockSize));
  const auto result = run_query(query, gpu);
  ASSERT_EQ(gpu, result->getDeviceType());
  ASSERT_EQ(size_t(1), result->rowCount());
  const auto row = result->getNextRow(true, false);
  ASSERT_EQ(size_t(1), row.size());
  EXPECT_EQ(int64_t(37), TestHelpers::v<int64_t>(row.front()));
  // Exercise an ordinary row error in a full block and in the last, partial block.
  for (const auto zero_at : {128, 256}) {
    const auto error_query =
        "SELECT /*+ query_time_limit(10000), cuda_block_size(128) */ SUM(10 / (k - " +
        std::to_string(zero_at) + ")) FROM wd_partial;";
    SCOPED_TRACE(error_query);
    EXPECT_TRUE(QR::get()->runSQLThrowingException(error_query, "Division by zero", gpu));
  }
}

TEST(QueryHint, DynamicWatchdog) {
  ScopeGuard reset_flag = [orig_flag = g_enable_dynamic_watchdog,
                           orig_val = g_dynamic_watchdog_time_limit] {
    g_enable_dynamic_watchdog = orig_flag;
    g_dynamic_watchdog_time_limit = orig_val;
  };
  const auto dynamic_watchdog_on_query =
      "SELECT /*+ dynamic_watchdog */ * FROM SQL_HINT_DUMMY";
  const auto dynamic_watchdog_on_with_timelimit_query =
      "SELECT /*+ dynamic_watchdog, query_time_limit(1000) */ * FROM SQL_HINT_DUMMY";
  const auto dynamic_watchdog_off_query =
      "SELECT /*+ dynamic_watchdog_off */ * FROM SQL_HINT_DUMMY";
  const auto timelimit_query =
      "SELECT /*+ query_time_limit(1000) */ * FROM SQL_HINT_DUMMY";
  const auto wrong_timelimit_query =
      "SELECT /*+ query_time_limit(-1000) */ * FROM SQL_HINT_DUMMY";
  const auto wrong_timelimit_query2 =
      "SELECT /*+ query_time_limit(0) */ * FROM SQL_HINT_DUMMY";
  {
    g_enable_dynamic_watchdog = false;
    auto watchdog_on = QR::get()->getParsedQueryHint(dynamic_watchdog_on_query);
    EXPECT_TRUE(watchdog_on.isHintRegistered(QueryHint::kDynamicWatchdog));
    EXPECT_TRUE(check_serialized_rel_alg_dag(dynamic_watchdog_on_query,
                                             {{QueryHint::kDynamicWatchdog, false}}));
    auto watchdog_off = QR::get()->getParsedQueryHint(dynamic_watchdog_off_query);
    EXPECT_TRUE(!watchdog_off.isHintRegistered(QueryHint::kDynamicWatchdogOff));
    auto dynamic_watchdog_on_with_timelimit =
        QR::get()->getParsedQueryHint(dynamic_watchdog_on_with_timelimit_query);
    EXPECT_TRUE(
        dynamic_watchdog_on_with_timelimit.isHintRegistered(QueryHint::kDynamicWatchdog));
    EXPECT_TRUE(
        dynamic_watchdog_on_with_timelimit.isHintRegistered(QueryHint::kQueryTimeLimit));
    EXPECT_TRUE(check_serialized_rel_alg_dag(
        dynamic_watchdog_on_with_timelimit_query,
        {{QueryHint::kDynamicWatchdog, false}, {QueryHint::kQueryTimeLimit, false}}));
    auto timelimit = QR::get()->getParsedQueryHint(timelimit_query);
    EXPECT_TRUE(timelimit.isHintRegistered(QueryHint::kQueryTimeLimit));
    auto wrong_timelimit1 = QR::get()->getParsedQueryHint(wrong_timelimit_query);
    EXPECT_TRUE(!wrong_timelimit1.isHintRegistered(QueryHint::kQueryTimeLimit));
    auto wrong_timelimit2 = QR::get()->getParsedQueryHint(wrong_timelimit_query2);
    EXPECT_TRUE(!wrong_timelimit2.isHintRegistered(QueryHint::kQueryTimeLimit));
  }
  {
    g_enable_dynamic_watchdog = true;
    auto watchdog_on = QR::get()->getParsedQueryHint(dynamic_watchdog_on_query);
    EXPECT_TRUE(!watchdog_on.isHintRegistered(QueryHint::kDynamicWatchdog));
    auto watchdog_off = QR::get()->getParsedQueryHint(dynamic_watchdog_off_query);
    EXPECT_TRUE(watchdog_off.isHintRegistered(QueryHint::kDynamicWatchdogOff));
    EXPECT_TRUE(check_serialized_rel_alg_dag(dynamic_watchdog_off_query,
                                             {{QueryHint::kDynamicWatchdogOff, false}}));
    auto dynamic_watchdog_on_with_timelimit =
        QR::get()->getParsedQueryHint(dynamic_watchdog_on_with_timelimit_query);
    EXPECT_TRUE(!dynamic_watchdog_on_with_timelimit.isHintRegistered(
        QueryHint::kDynamicWatchdog));
    EXPECT_TRUE(
        dynamic_watchdog_on_with_timelimit.isHintRegistered(QueryHint::kQueryTimeLimit));
    auto timelimit = QR::get()->getParsedQueryHint(timelimit_query);
    EXPECT_TRUE(timelimit.isHintRegistered(QueryHint::kQueryTimeLimit));
    auto wrong_timelimit1 = QR::get()->getParsedQueryHint(wrong_timelimit_query);
    EXPECT_TRUE(!wrong_timelimit1.isHintRegistered(QueryHint::kQueryTimeLimit));
    auto wrong_timelimit2 = QR::get()->getParsedQueryHint(wrong_timelimit_query2);
    EXPECT_TRUE(!wrong_timelimit2.isHintRegistered(QueryHint::kQueryTimeLimit));
  }
}

TEST(QueryHint, LoopJoin) {
  ScopeGuard reset_flag = [orig_flag = g_trivial_loop_join_threshold] {
    g_trivial_loop_join_threshold = orig_flag;
  };
  const auto loop_join_on_query =
      "SELECT /*+ allow_loop_join */ COUNT(1) FROM JOIN_HINT_TEST R, JOIN_HINT_TEST S;";
  auto loop_join_on = QR::get()->getParsedQueryHint(loop_join_on_query);
  EXPECT_TRUE(loop_join_on.isHintRegistered(QueryHint::kAllowLoopJoin));
  EXPECT_NO_THROW(
      QR::get()->runSQL(loop_join_on_query, ExecutorDeviceType::CPU, false, false));

  const auto loop_join_off_query =
      "SELECT /*+ disable_loop_join */ COUNT(1) FROM JOIN_HINT_TEST R, JOIN_HINT_TEST "
      "S;";
  auto loop_join_off = QR::get()->getParsedQueryHint(loop_join_off_query);
  EXPECT_TRUE(loop_join_off.isHintRegistered(QueryHint::kDisableLoopJoin));
  EXPECT_ANY_THROW(
      QR::get()->runSQL(loop_join_off_query, ExecutorDeviceType::CPU, false, true));

  const auto loop_join_limit_query =
      "SELECT /*+ loop_join_inner_table_max_num_rows(3) */ COUNT(1) FROM "
      "JOIN_HINT_TEST "
      "R, JOIN_HINT_TEST S;";
  auto loop_join_limit = QR::get()->getParsedQueryHint(loop_join_limit_query);
  EXPECT_TRUE(loop_join_limit.isHintRegistered(QueryHint::kLoopJoinInnerTableMaxNumRows));
  EXPECT_ANY_THROW(
      QR::get()->runSQL(loop_join_limit_query, ExecutorDeviceType::CPU, false, true));

  const auto loop_join_limit_query2 =
      "SELECT /*+ loop_join_inner_table_max_num_rows(999999) */ COUNT(1) FROM "
      "JOIN_HINT_TEST "
      "R, JOIN_HINT_TEST S;";
  auto loop_join_limit2 = QR::get()->getParsedQueryHint(loop_join_limit_query2);
  EXPECT_TRUE(
      loop_join_limit2.isHintRegistered(QueryHint::kLoopJoinInnerTableMaxNumRows));
  EXPECT_NO_THROW(
      QR::get()->runSQL(loop_join_limit_query2, ExecutorDeviceType::CPU, false, true));

  const auto wrong_query_hint_query =
      "SELECT /*+ loop_join_inner_table_max_num_rows(-1) */ COUNT(1) FROM "
      "JOIN_HINT_TEST "
      "R, JOIN_HINT_TEST S;";
  auto wrong_query_hint = QR::get()->getParsedQueryHint(wrong_query_hint_query);
  EXPECT_TRUE(
      !wrong_query_hint.isHintRegistered(QueryHint::kLoopJoinInnerTableMaxNumRows));
}

TEST(QueryHint, JoinHashTableSize) {
  const auto perfect_hash_limit_query =
      "SELECT /*+ max_join_hashtable_size(1) */ COUNT(1) FROM JOIN_HINT_TEST R, "
      "JOIN_HINT_TEST S WHERE R.v = S.v;";
  auto perfect_hash_limit = QR::get()->getParsedQueryHint(perfect_hash_limit_query);
  EXPECT_TRUE(perfect_hash_limit.isHintRegistered(QueryHint::kMaxJoinHashTableSize));
  EXPECT_ANY_THROW(
      QR::get()->runSQL(perfect_hash_limit_query, ExecutorDeviceType::CPU, false, true));

  const auto baseline_hash_limit_query =
      "SELECT /*+ max_join_hashtable_size(1) */ COUNT(1) FROM JOIN_HINT_TEST R, "
      "JOIN_HINT_TEST S WHERE R.v = S.v AND R.v2 = S.v2;";
  auto baseline_hash_limit = QR::get()->getParsedQueryHint(baseline_hash_limit_query);
  EXPECT_TRUE(baseline_hash_limit.isHintRegistered(QueryHint::kMaxJoinHashTableSize));
  EXPECT_ANY_THROW(
      QR::get()->runSQL(baseline_hash_limit_query, ExecutorDeviceType::CPU, false, true));

  const auto bbox_intersect_join_limit_query =
      "SELECT /*+ max_join_hashtable_size(1) */ COUNT(1) FROM geospatial_test R, "
      "geospatial_test S WHERE ST_DISTANCE(R.p, S.p) < 0.1;";
  auto bbox_intersect_join_limit =
      QR::get()->getParsedQueryHint(bbox_intersect_join_limit_query);
  EXPECT_TRUE(
      bbox_intersect_join_limit.isHintRegistered(QueryHint::kMaxJoinHashTableSize));
  EXPECT_ANY_THROW(QR::get()->runSQL(
      bbox_intersect_join_limit_query, ExecutorDeviceType::CPU, false, true));

  const auto wrong_query_hint_query =
      "SELECT /*+ max_join_hashtable_size(-1) */ COUNT(1) FROM JOIN_HINT_TEST R, "
      "JOIN_HINT_TEST S WHERE R.v = S.v;";
  auto wrong_query_hint = QR::get()->getParsedQueryHint(wrong_query_hint_query);
  EXPECT_TRUE(!wrong_query_hint.isHintRegistered(QueryHint::kMaxJoinHashTableSize));
}

TEST(QueryHint, MaxJoinHashTableSizeOnCachedCpuPerfectHash) {
  ScopeGuard restore = [recycler = g_enable_data_recycler,
                        cache = g_use_hashtable_cache,
                        results = g_use_query_resultset_cache] {
    g_enable_data_recycler = recycler;
    g_use_hashtable_cache = cache;
    g_use_query_resultset_cache = results;
  };
  g_enable_data_recycler = g_use_hashtable_cache = true;
  g_use_query_resultset_cache = false;
  run_ddl_statement("CREATE TABLE cap_probe(k INT);");
  ScopeGuard drop_probe = [] { run_ddl_statement("DROP TABLE cap_probe;"); };
  run_ddl_statement("CREATE TABLE cap_build(k INT);");
  ScopeGuard drop_build = [] { run_ddl_statement("DROP TABLE cap_build;"); };
  run_query("INSERT INTO cap_probe VALUES (1),(2);", ExecutorDeviceType::CPU);
  run_query("INSERT INTO cap_build VALUES (1),(3);", ExecutorDeviceType::CPU);

  const auto count = [](size_t cap) {
    return run_query("SELECT /*+ max_join_hashtable_size(" + std::to_string(cap) +
                         ") */ COUNT(*) FROM cap_probe p, cap_build b WHERE p.k = b.k;",
                     ExecutorDeviceType::CPU);
  };
  QR::get()->clearCpuMemory();
  ASSERT_THROW(count(1), JoinHashTableTooBig);
  const auto row = count(12)->getNextRow(true, false);
  ASSERT_EQ(1u, row.size());
  ASSERT_EQ(1, TestHelpers::v<int64_t>(row.front()));

  constexpr auto type = CacheItemType::PERFECT_HT;
  constexpr auto device = DataRecyclerUtil::CPU_DEVICE_IDENTIFIER;
  ASSERT_EQ(1u,
            QR::get()->getNumberOfCachedItem(QueryRunner::CacheItemStatus::ALL, type));
  std::set<QueryPlanHash> visited;
  const auto cached = QR::get()->getCachedHashtableWithoutCacheKey(visited, type, device);
  ASSERT_TRUE(std::get<1>(cached));
  const auto metric = QR::get()->getCacheItemMetric(std::get<0>(cached), type, device);
  ASSERT_TRUE(metric);
  const auto hits_before = metric->getRefCount();

  // Repeat the cold query verbatim, this time looking up the warmed table.
  EXPECT_THROW(count(1), JoinHashTableTooBig);
  EXPECT_GT(metric->getRefCount(), hits_before);
}

TEST(QueryHint, Subquery) {
  {
    std::string q1 =
        "select /*+ g_cpu_mode */ count(1) from subquery_test where x in (select x "
        "from "
        "subquery_test "
        "where y = (select y from subquery_test where rowid = 1));";
    const auto rel_alg_dag = QR::get()->getRelAlgDag(q1);
    EXPECT_TRUE(rel_alg_dag->getGlobalHints().isAnyQueryHintDelivered());
  }
  {
    std::string q2 =
        "select count(1) from subquery_test where x in (select /*+ g_cpu_mode */ x "
        "from "
        "subquery_test "
        "where y = (select y from subquery_test where rowid = 1));";
    const auto rel_alg_dag = QR::get()->getRelAlgDag(q2);
    EXPECT_TRUE(rel_alg_dag->getGlobalHints().isAnyQueryHintDelivered());
  }
  {
    std::string q3 =
        "select count(1) from subquery_test where x in (select x from subquery_test "
        "where y = (select /*+ "
        "g_cpu_mode */ y from subquery_test where rowid = 1));";
    const auto rel_alg_dag = QR::get()->getRelAlgDag(q3);
    EXPECT_TRUE(rel_alg_dag->getGlobalHints().isAnyQueryHintDelivered());
  }
}

TEST(QueryHint, BoundingBoxTunerBacktracksOnlyToAFittingCandidate) {
  using bbox_tuning::Candidate;
  using bbox_tuning::chooseCandidate;
  using bbox_tuning::Estimate;
  constexpr size_t budget = 128;

  // Larger bins produce a denser table, but the previous estimate did not fit.
  const Estimate too_large{160, 2};
  const Estimate fits{128, 3};
  EXPECT_EQ(Candidate::TryLargerBins, chooseCandidate(too_large, budget, nullptr));
  EXPECT_EQ(Candidate::Current, chooseCandidate(fits, budget, &too_large));
  EXPECT_EQ(Candidate::TryLargerBins, chooseCandidate({144, 3}, budget, &too_large));

  // Refining an already fitting table can still roll back or improve it.
  EXPECT_EQ(Candidate::Previous, chooseCandidate({112, 4}, budget, &fits));
  EXPECT_EQ(Candidate::Previous, chooseCandidate({136, 2}, budget, &fits));
  EXPECT_EQ(Candidate::Current, chooseCandidate({120, 2}, budget, &fits));
}

TEST(QueryHint, PointPolygonRejectsAnExplicitOneByteBudget) {
  const auto cpu = ExecutorDeviceType::CPU;
  run_ddl_statement("CREATE TABLE bbox_budget_pt(p POINT);");
  ScopeGuard drop_pt = [] { run_ddl_statement("DROP TABLE bbox_budget_pt;"); };
  run_ddl_statement("CREATE TABLE bbox_budget_area(poly POLYGON);");
  ScopeGuard drop_area = [] { run_ddl_statement("DROP TABLE bbox_budget_area;"); };
  run_query("INSERT INTO bbox_budget_pt VALUES ('POINT(1 1)'),('POINT(20 20)');", cpu);
  run_query("INSERT INTO bbox_budget_area VALUES ('POLYGON((0 0,5 0,5 5,0 5,0 0))');",
            cpu);
  const auto query = [](const std::string& hint) {
    return "SELECT " + hint +
           " COUNT(*) FROM bbox_budget_pt a JOIN bbox_budget_area b "
           "ON ST_Intersects(a.p,b.poly);";
  };
  for (auto dt : {cpu, ExecutorDeviceType::GPU}) {
    SKIP_NO_GPU();
    for (const std::string hint : {"", "/*+ max_join_hashtable_size(1048576) */"}) {
      QR::get()->clearCpuMemory();
      const auto row = run_query(query(hint), dt)->getNextRow(true, true);
      ASSERT_EQ(1u, row.size());
      EXPECT_EQ(1, TestHelpers::v<int64_t>(row.at(0)));
      if (dt == cpu) {
        EXPECT_EQ(size_t(1),
                  QR::get()->getNumberOfCachedItem(QueryRunner::CacheItemStatus::ALL,
                                                   CacheItemType::BBOX_INTERSECT_HT));
      }
    }
    QR::get()->clearCpuMemory();
    EXPECT_TRUE(QR::get()->runSQLThrowingException(
        query("/*+ max_join_hashtable_size(1) */"), "> 1)", dt));
    for (const std::string tuning_hint :
         {"/*+ bbox_intersect_max_size(1) */",
          "/*+ bbox_intersect_max_size(1), max_join_hashtable_size(1048576) */"}) {
      QR::get()->clearCpuMemory();
      const auto row = run_query(query(tuning_hint), dt)->getNextRow(true, true);
      ASSERT_EQ(1u, row.size());
      EXPECT_EQ(1, TestHelpers::v<int64_t>(row.at(0)));
      if (dt == cpu) {
        EXPECT_EQ(size_t(0),
                  QR::get()->getNumberOfCachedItem(QueryRunner::CacheItemStatus::ALL,
                                                   CacheItemType::BBOX_INTERSECT_HT));
      }
    }
  }
}

TEST(QueryHint, GlobalJoinBudgetWinsOverLocalBudget) {
  const auto query = [](const size_t global_bytes, const size_t local_bytes) {
    return "SELECT /*+ g_max_join_hashtable_size(" + std::to_string(global_bytes) +
           ") */ COUNT(*) FROM (SELECT /*+ max_join_hashtable_size(" +
           std::to_string(local_bytes) +
           ") */ R.v FROM JOIN_HINT_TEST R JOIN JOIN_HINT_TEST S ON R.v=S.v "
           "GROUP BY R.v) T;";
  };
  const auto cpu = ExecutorDeviceType::CPU;
  QR::get()->clearCpuMemory();
  EXPECT_NO_THROW(run_query(query(1048576, 1), cpu));
  QR::get()->clearCpuMemory();
  EXPECT_THROW(run_query(query(1, 1048576), cpu), std::runtime_error);
}

TEST(QueryHint, HashJoinSpec) {
  // this join originally a target for perfect join hash table w/ OneToOne hash table
  // layout
  std::string q1 =
      "select /*+ force_baseline_hash_join */ count(1) from JOIN_HINT_TEST R, "
      "JOIN_HINT_TEST S where R.v = S.v;";
  std::string q2 =
      "select /*+ force_one_to_many_hash_join */ count(1) from JOIN_HINT_TEST R, "
      "JOIN_HINT_TEST S where R.v = S.v;";
  std::string q1_g =
      "select /*+ g_force_baseline_hash_join */ count(1) from JOIN_HINT_TEST R, "
      "JOIN_HINT_TEST S where R.v = S.v;";
  std::string q2_g =
      "select /*+ g_force_one_to_many_hash_join */ count(1) from JOIN_HINT_TEST R, "
      "JOIN_HINT_TEST S where R.v = S.v;";
  check_hint_registered(q1, QueryHint::kforceBaselineHashJoin, false);
  check_hint_registered(q1_g, QueryHint::kforceBaselineHashJoin, true);
  check_hint_registered(q2, QueryHint::kforceOneToManyHashJoin, false);
  check_hint_registered(q2_g, QueryHint::kforceOneToManyHashJoin, true);

  std::set<QueryPlanHash> visited;
  QR::get()->runSQL(q1, ExecutorDeviceType::CPU);
  auto q1_ht_info = QR::get()->getCachedHashtableWithoutCacheKey(
      visited, CacheItemType::BASELINE_HT, DataRecyclerUtil::CPU_DEVICE_IDENTIFIER);
  auto cached_ht1 = std::get<1>(q1_ht_info);
  auto expected_ht1 = dynamic_cast<BaselineHashTable*>(cached_ht1.get());
  EXPECT_TRUE(expected_ht1);

  QR::get()->runSQL(q2, ExecutorDeviceType::CPU);
  auto q2_ht_info = QR::get()->getCachedHashtableWithoutCacheKey(
      visited, CacheItemType::PERFECT_HT, DataRecyclerUtil::CPU_DEVICE_IDENTIFIER);
  auto cached_ht2 = std::get<1>(q2_ht_info);
  auto expected_ht2 = dynamic_cast<PerfectHashTable*>(cached_ht2.get());
  EXPECT_TRUE(expected_ht2);
  EXPECT_TRUE(expected_ht2->getHashTableEntryInfo().getHashTableLayout() ==
              HashType::OneToMany);
}

TEST(QueryHint, ProjectionScanLimit) {
  std::string watchdog_q1 =
      "SELECT /*+ watchdog, watchdog_max_projected_rows_per_device(1) */ v FROM "
      "JOIN_HINT_TEST";
  std::string watchdog_q1_g =
      "SELECT /*+ g_watchdog, g_watchdog_max_projected_rows_per_device(2) */ v FROM "
      "JOIN_HINT_TEST";
  std::string projection_q1 =
      "SELECT /*+ preflight_count_query_threshold(1) */ v FROM JOIN_HINT_TEST";
  std::string projection_q1_g =
      "SELECT /*+ g_preflight_count_query_threshold(2) */ v FROM JOIN_HINT_TEST";

  check_hint_registered(
      watchdog_q1, QueryHint::kWatchdogMaxProjectedRowsPerDevice, false);
  auto watchdog_q1_hint =
      get_hint_registered(watchdog_q1, QueryHint::kWatchdogMaxProjectedRowsPerDevice);
  EXPECT_TRUE(watchdog_q1_hint.has_value());
  EXPECT_EQ(1UL, watchdog_q1_hint->watchdog_max_projected_rows_per_device);
  EXPECT_ANY_THROW(run_query(watchdog_q1, ExecutorDeviceType::CPU));

  check_hint_registered(
      watchdog_q1_g, QueryHint::kWatchdogMaxProjectedRowsPerDevice, true);
  auto watchdog_q1_g_hint =
      get_hint_registered(watchdog_q1_g, QueryHint::kWatchdogMaxProjectedRowsPerDevice);
  EXPECT_TRUE(watchdog_q1_g_hint.has_value());
  EXPECT_EQ(2UL, watchdog_q1_g_hint->watchdog_max_projected_rows_per_device);

  check_hint_registered(projection_q1, QueryHint::kPreflightCountQueryThreshold, false);
  auto projection_q1_hint =
      get_hint_registered(projection_q1, QueryHint::kPreflightCountQueryThreshold);
  EXPECT_TRUE(projection_q1_hint.has_value());
  EXPECT_EQ(1UL, projection_q1_hint->preflight_count_query_threshold);

  check_hint_registered(projection_q1_g, QueryHint::kPreflightCountQueryThreshold, true);
  auto projection_q1_g_hint =
      get_hint_registered(projection_q1_g, QueryHint::kPreflightCountQueryThreshold);
  EXPECT_TRUE(projection_q1_g_hint.has_value());
  EXPECT_EQ(2UL, projection_q1_g_hint->preflight_count_query_threshold);

  std::string watchdog_q2 =
      "SELECT /*+ watchdog, watchdog_max_projected_rows_per_device(-1) */ v FROM "
      "JOIN_HINT_TEST LIMIT "
      "2";
  auto watchdog_q2_hint =
      get_hint_registered(watchdog_q2, QueryHint::kWatchdogMaxProjectedRowsPerDevice);
  EXPECT_FALSE(watchdog_q2_hint.has_value());

  std::string projection_q2 =
      "SELECT /*+ preflight_count_query_threshold(-1) */ v FROM JOIN_HINT_TEST LIMIT 2";
  auto projection_q2_hint =
      get_hint_registered(projection_q2, QueryHint::kPreflightCountQueryThreshold);
  EXPECT_FALSE(projection_q2_hint.has_value());
}

TEST(QueryHint, NDVGroupsEstimatorCorrection) {
  const auto q1 =
      "SELECT /*+ ndv_groups_estimator_multiplier(1.0) */ * FROM JOIN_HINT_TEST R;";
  auto q1_hints = QR::get()->getParsedQueryHint(q1);
  EXPECT_TRUE(q1_hints.isHintRegistered(QueryHint::kNDVGroupsEstimatorMultiplier));

  const auto q2 =
      "SELECT /*+ ndv_groups_estimator_multiplier(0.9) */ * FROM JOIN_HINT_TEST R;";
  auto q2_hints = QR::get()->getParsedQueryHint(q2);
  EXPECT_FALSE(q2_hints.isHintRegistered(QueryHint::kNDVGroupsEstimatorMultiplier));

  const auto q3 =
      "SELECT /*+ ndv_groups_estimator_multiplier(-1.1) */ * FROM JOIN_HINT_TEST R;";
  auto q3_hints = QR::get()->getParsedQueryHint(q3);
  EXPECT_FALSE(q3_hints.isHintRegistered(QueryHint::kNDVGroupsEstimatorMultiplier));

  const auto q4 =
      "SELECT /*+ ndv_groups_estimator_multiplier(2.0) */ * FROM JOIN_HINT_TEST R;";
  auto q4_hints = QR::get()->getParsedQueryHint(q4);
  EXPECT_TRUE(q4_hints.isHintRegistered(QueryHint::kNDVGroupsEstimatorMultiplier));

  const auto q5 =
      "SELECT /*+ ndv_groups_estimator_multiplier(2.1) */ * FROM JOIN_HINT_TEST R;";
  auto q5_hints = QR::get()->getParsedQueryHint(q5);
  EXPECT_FALSE(q5_hints.isHintRegistered(QueryHint::kNDVGroupsEstimatorMultiplier));
}

int main(int argc, char** argv) {
  TestHelpers::init_logger_stderr_only(argc, argv);
  testing::InitGoogleTest(&argc, argv);

  g_enable_table_functions = true;
  g_enable_dev_table_functions = true;
  QR::init(BASE_PATH);
  int err{0};
  try {
    dropTable();
    createTable();
    populateTable();
    err = RUN_ALL_TESTS();
  } catch (const std::exception& e) {
    LOG(ERROR) << e.what();
  }
  dropTable();
  QR::reset();
  return err;
}
