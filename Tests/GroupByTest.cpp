/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "TestHelpers.h"

#include <array>
#include <boost/filesystem.hpp>
#include <fstream>
#include <sstream>

#include "../QueryEngine/CardinalityEstimator.h"
#include "../QueryEngine/Descriptors/QueryFragmentDescriptor.h"
#include "../QueryEngine/ErrorHandling.h"
#include "../QueryEngine/Execute.h"
#include "../QueryEngine/FragmentDispatchPolicy.h"
#include "../QueryEngine/GpuOomRetryPolicy.h"
#include "../QueryEngine/GroupByAndAggregate.h"
#include "../QueryEngine/InputMetadata.h"
#include "../QueryEngine/QueryPlanDagExtractor.h"
#include "../QueryEngine/RelAlgExecutionUnit.h"
#include "../QueryEngine/RelAlgExecutor.h"
#include "../QueryRunner/QueryRunner.h"
#include "LogCaptureTestHelper.h"
#include "Shared/ScalableDecimalOps.h"
#include "Shared/scope.h"

#ifndef BASE_PATH
#define BASE_PATH "./tmp"
#endif

extern bool g_is_test_env;
extern bool g_enable_watchdog;
extern bool g_enable_non_kernel_time_query_interrupt;
extern bool g_use_query_resultset_cache;
extern bool g_use_estimator_result_cache;
extern bool g_allow_cpu_retry;
extern bool g_allow_query_step_cpu_retry;
extern size_t g_big_group_threshold;
extern size_t kMaxBufferSize;
extern size_t kMaxNumElemsForBucketizedRange;
extern size_t kWatchdogBaselineNumMaxGroups;
extern bool g_trust_unenforced_table_constraints;
extern bool g_enable_result_reduction_pipeline;
extern bool g_enable_deferred_lazy_fetch;
extern bool g_enable_gpu_selected_dense_aggregate_payload_fetch;
extern bool g_enable_gpu_aggregate_payload_host_mapping;
extern bool g_enable_cpu_sub_tasks;
extern size_t g_cpu_sub_task_size;

using QR = QueryRunner::QueryRunner;
using namespace TestHelpers;

inline void run_ddl_statement(const std::string& input_str) {
  QR::get()->runDDLStatement(input_str);
}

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
class SerialKernelCapacityTest : public ::testing::Test {
 protected:
  void SetUp() override {
    Executor::nukeCacheOfExecutors();
    run_ddl_statement("DROP TABLE IF EXISTS serial_kernel_capacity;");
    run_ddl_statement(
        "CREATE TABLE serial_kernel_capacity (x INT) "
        "WITH (FRAGMENT_SIZE=2);");
    QR::get()->runSQL(
        "INSERT INTO serial_kernel_capacity VALUES (1), (2), (3), "
        "(4), (5), (6);",
        ExecutorDeviceType::CPU);
  }

  void TearDown() override {
    run_ddl_statement("DROP TABLE serial_kernel_capacity;");
    // Direct kernel calls bypass the normal query-end metadata-cache cleanup.
    Executor::nukeCacheOfExecutors();
  }

  void checkSerialCapacity(const bool is_agg) {
    auto executor = QR::get()->getExecutor();
    auto cat = QR::get()->getCatalog();
    const auto td = cat->getMetadataForTable("serial_kernel_capacity");
    const auto cd = cat->getMetadataForColumn(td->tableId, "x");
    const auto db_id = cat->getDatabaseId();
    executor->setupCaching({PhysicalInput{cd->columnId, td->tableId, db_id}},
                           {shared::TableKey{db_id, td->tableId}});
    const auto input =
        std::make_shared<const InputColDescriptor>(cd->columnId, td->tableId, db_id, 0);
    std::shared_ptr<Analyzer::Expr> target = makeExpr<Analyzer::ColumnVar>(
        cd->columnType, shared::ColumnKey{db_id, td->tableId, cd->columnId}, 0);
    std::list<std::shared_ptr<Analyzer::Expr>> groupby_exprs;
    if (is_agg) {
      target = makeExpr<Analyzer::AggExpr>(
          SQLTypeInfo(kBIGINT, false), kCOUNT, target, false, nullptr);
    } else {
      groupby_exprs.push_back(nullptr);
    }
    const RelAlgExecutionUnit unit{{input->getScanDesc()},
                                   {input},
                                   {},
                                   {},
                                   {},
                                   groupby_exprs,
                                   {target.get()},
                                   nullptr,
                                   SortInfo(),
                                   0};
    const auto table_infos = get_table_infos(unit, executor.get());
    ASSERT_EQ(table_infos.size(), size_t(1));
    ASSERT_EQ(table_infos.front().info.fragments.size(), size_t(3));
    const auto co = CompilationOptions::defaults(ExecutorDeviceType::CPU);
    const auto eo = ExecutionOptions::defaults();
    const auto resource_mgr = Executor::executor_resource_mgr_;
    ASSERT_TRUE(resource_mgr);
    using ExecutorResourceMgr_Namespace::ResourceType;
    const auto [allocated_slots, total_slots] =
        resource_mgr->get_resource_info(ResourceType::CPU_SLOTS);
    ASSERT_EQ(allocated_slots, size_t(0));
    ScopeGuard restore_resources = [&] {
      Executor::executor_resource_mgr_ = resource_mgr;
      resource_mgr->set_resource(ResourceType::CPU_SLOTS, total_slots);
    };

    // Two distinct budgets detect the stale cpu_threads() default on any host.
    // Zero selects the no-resource-manager fallback, not a zero-sized pool.
    for (const size_t idle_slots : {1, 2, 0}) {
      SCOPED_TRACE(idle_slots);
      if (idle_slots) {
        resource_mgr->set_resource(ResourceType::CPU_SLOTS, idle_slots);
      } else {
        Executor::executor_resource_mgr_ = nullptr;
      }
      const size_t expected_threads = idle_slots ? 1 + idle_slots : cpu_threads();
      size_t fragments_checked = 0;
      const auto check_result = [&](const ResultSetPtr& result) {
        ASSERT_TRUE(result);
        EXPECT_EQ(result->getQueryMemDesc().getAvailableCpuThreads(), expected_threads);
        EXPECT_EQ(result->rowCount(), is_agg ? size_t(1) : size_t(2));
        if (is_agg) {
          const auto row = result->getNextRow(false, false);
          ASSERT_EQ(row.size(), size_t(1));
          EXPECT_EQ(v<int64_t>(row[0]), int64_t(2));
        }
        ++fragments_checked;
      };
      executor->executeUpdate(
          unit,
          table_infos,
          td,
          co,
          eo,
          *cat,
          executor->getRowSetMemoryOwner(),
          [&](const UpdateLogForFragment& log, TableUpdateMetadata&) {
            check_result(log.getResultSet());
          },
          is_agg);
      EXPECT_EQ(fragments_checked, size_t(3));
    }
  }
};

TEST_F(SerialKernelCapacityTest, ProjectionUsesResourceCapacity) {
  checkSerialCapacity(/*is_agg=*/false);
}

TEST_F(SerialKernelCapacityTest, AggregateUsesResourceCapacity) {
  checkSerialCapacity(/*is_agg=*/true);
}

class SelectedDenseAggregate : public ::testing::TestWithParam<ExecutorDeviceType> {};

TEST_P(SelectedDenseAggregate, FragmentRowCounts) {
  const auto device = GetParam();
  if (skip_tests(device)) {
    GTEST_SKIP() << "GPU not available";
  }
  ScopeGuard restore = [dense = g_enable_gpu_selected_dense_aggregate_payload_fetch,
                        mapped = g_enable_gpu_aggregate_payload_host_mapping,
                        pipeline = g_enable_result_reduction_pipeline,
                        cache = g_use_query_resultset_cache,
                        retry = g_allow_cpu_retry,
                        step_retry = g_allow_query_step_cpu_retry] {
    g_enable_gpu_selected_dense_aggregate_payload_fetch = dense;
    g_enable_gpu_aggregate_payload_host_mapping = mapped;
    g_enable_result_reduction_pipeline = pipeline;
    g_use_query_resultset_cache = cache;
    g_allow_cpu_retry = retry;
    g_allow_query_step_cpu_retry = step_retry;
  };
  g_enable_gpu_aggregate_payload_host_mapping = g_enable_result_reduction_pipeline =
      false;
  g_use_query_resultset_cache = g_allow_cpu_retry = g_allow_query_step_cpu_retry = false;
  run_ddl_statement(
      "CREATE TABLE dense_fragment_counts (k INT, v BIGINT) "
      "WITH (FRAGMENT_SIZE=3);");
  ScopeGuard drop = [] { run_ddl_statement("DROP TABLE dense_fragment_counts;"); };
  // The middle fragment brackets k=1 but contains no match.
  QR::get()->runSQL(
      "INSERT INTO dense_fragment_counts VALUES "
      "(0,90),(1,17),(2,600), (0,210),(2,310),(0,410), "
      "(1,NULL),(2,910),(1,53);",
      ExecutorDeviceType::CPU);
  const std::string sql =
      "SELECT COUNT(*), COUNT(v), SUM(v), MAX(v) "
      "FROM dense_fragment_counts WHERE k=1;";
  for (const bool dense : {false, true}) {
    SCOPED_TRACE(dense);
    g_enable_gpu_selected_dense_aggregate_payload_fetch = dense;
    const auto explain = QR::get()->runSelectQuery(sql, device, true, false, true);
    const auto ir_row = explain->getRows()->getNextRow(true, true);
    ASSERT_EQ(1u, ir_row.size());
    const auto ir = boost::get<std::string>(v<NullableString>(ir_row.front()));
    EXPECT_EQ(dense && device == ExecutorDeviceType::GPU,
              ir.find("%selected_rowid = load i64") != std::string::npos);
    auto rows = QR::get()->runSQL(sql, device);
    const auto row = rows->getNextRow(false, false);
    ASSERT_EQ(4u, row.size());
    EXPECT_EQ(3, v<int64_t>(row[0]));
    EXPECT_EQ(2, v<int64_t>(row[1]));
    EXPECT_EQ(70, v<int64_t>(row[2]));
    EXPECT_EQ(53, v<int64_t>(row[3]));
    EXPECT_TRUE(rows->getNextRow(false, false).empty());
  }
}

INSTANTIATE_TEST_SUITE_P(Device,
                         SelectedDenseAggregate,
                         ::testing::Values(ExecutorDeviceType::CPU,
                                           ExecutorDeviceType::GPU),
                         [](const auto& p) {
                           return p.param == ExecutorDeviceType::CPU ? "CPU" : "GPU";
                         });

TEST(ArrayComparison, OrderedQuantifiersPreserveOperandDirection) {
  constexpr auto cpu = ExecutorDeviceType::CPU;
  auto* qr = QR::get();
  run_ddl_statement("DROP TABLE IF EXISTS array_quantifier_direction;");
  run_ddl_statement(
      "CREATE TABLE array_quantifier_direction (id INT NOT NULL, a INT[]);");
  ScopeGuard drop = [] {
    run_ddl_statement("DROP TABLE array_quantifier_direction;");
    Executor::nukeCacheOfExecutors();
  };
  qr->runSQL(
      "INSERT INTO array_quantifier_direction VALUES "
      "(1, ARRAY[2,4]), (2, ARRAY[2,8]), (3, ARRAY[6,9]);",
      cpu);
  const auto check = [](const ResultSetPtr& rows) {
    ASSERT_TRUE(rows);
    std::vector<std::array<int64_t, 3>> actual;
    for (auto row = rows->getNextRow(false, false); !row.empty();
         row = rows->getNextRow(false, false)) {
      ASSERT_EQ(3u, row.size());
      actual.push_back({v<int64_t>(row[0]), v<int64_t>(row[1]), v<int64_t>(row[2])});
    }
    std::sort(actual.begin(), actual.end());
    const std::vector<std::array<int64_t, 3>> expected{{1, 1, 1}, {2, 1, 0}, {3, 0, 0}};
    EXPECT_EQ(expected, actual);
  };
  check(qr->runSQL("SELECT id, (5 > ANY a), (5 > ALL a) FROM array_quantifier_direction;",
                   cpu));

  // SQL places the array on the right. Exercise the equivalent array-left
  // representation directly in the executor, where the operator must be commuted.
  const auto exec = qr->getExecutor();
  const auto cat = qr->getCatalog();
  const auto td = cat->getMetadataForTable("array_quantifier_direction");
  ASSERT_TRUE(td);
  const auto id = cat->getMetadataForColumn(td->tableId, "id");
  const auto a = cat->getMetadataForColumn(td->tableId, "a");
  ASSERT_TRUE(id && a);
  const auto db = cat->getDatabaseId();
  const auto table = td->tableId;
  exec->setupCaching({{id->columnId, table, db}, {a->columnId, table, db}},
                     {{db, table}});
  const auto cv = [&](const ColumnDescriptor* cd) {
    return makeExpr<Analyzer::ColumnVar>(
        cd->columnType, shared::ColumnKey{db, table, cd->columnId}, 0);
  };
  const auto row_id = cv(id);
  const auto arr = cv(a);
  Datum d{};
  d.intval = 5;
  const auto five = makeExpr<Analyzer::Constant>(SQLTypeInfo(kINT, true), false, d);
  const auto any = makeExpr<Analyzer::BinOper>(kBOOLEAN, kLT, kANY, arr, five);
  const auto all = makeExpr<Analyzer::BinOper>(kBOOLEAN, kLT, kALL, arr, five);
  const RelAlgExecutionUnit unit{
      {InputDescriptor(db, table, 0)},
      {std::make_shared<InputColDescriptor>(id->columnId, table, db, 0),
       std::make_shared<InputColDescriptor>(a->columnId, table, db, 0)},
      {},
      {},
      {},
      {nullptr},
      {row_id.get(), any.get(), all.get()},
      nullptr,
      SortInfo(),
      0};
  exec->mockDeviceIdSelectionLogicToOnlyUseSingleDevice();
  auto co = CompilationOptions::defaults(cpu);
  co.allow_lazy_fetch = false;
  ColumnCacheMap columns;
  size_t guess = 3;
  check(exec->executeWorkUnit(guess,
                              /*is_agg=*/false,
                              get_table_infos(unit, exec.get()),
                              unit,
                              co,
                              ExecutionOptions::defaults(),
                              nullptr,
                              /*has_cardinality_estimation=*/false,
                              columns));
}

TEST(Projection, LikelihoodConsumesValueWithOrdinaryLazyFetch) {
  constexpr auto cpu = ExecutorDeviceType::CPU;
  auto* qr = QR::get();
  ScopeGuard restore = [pipeline = g_enable_result_reduction_pipeline,
                        deferred = g_enable_deferred_lazy_fetch] {
    g_enable_result_reduction_pipeline = pipeline;
    g_enable_deferred_lazy_fetch = deferred;
  };
  g_enable_result_reduction_pipeline = g_enable_deferred_lazy_fetch = false;
  run_ddl_statement("DROP TABLE IF EXISTS projected_likelihood;");
  run_ddl_statement("CREATE TABLE projected_likelihood (id INT NOT NULL, b BOOLEAN);");
  ScopeGuard drop = [] {
    run_ddl_statement("DROP TABLE projected_likelihood;");
    Executor::nukeCacheOfExecutors();
  };
  qr->runSQL(
      "INSERT INTO projected_likelihood VALUES "
      "(10, TRUE), (20, FALSE), (30, NULL), (40, FALSE);",
      cpu);

  // SQL can simplify LIKELY(b) to b. Keep the wrapper in the actual work unit.
  const auto exec = qr->getExecutor();
  const auto cat = qr->getCatalog();
  const auto td = cat->getMetadataForTable("projected_likelihood");
  ASSERT_TRUE(td);
  const auto table = td->tableId;
  const auto db = cat->getDatabaseId();
  const auto id = cat->getMetadataForColumn(table, "id");
  const auto b = cat->getMetadataForColumn(table, "b");
  ASSERT_TRUE(id && b);
  exec->setupCaching({{id->columnId, table, db}, {b->columnId, table, db}},
                     {{db, table}});
  const auto cv = [&](const ColumnDescriptor* cd) {
    return makeExpr<Analyzer::ColumnVar>(
        cd->columnType, shared::ColumnKey{db, table, cd->columnId}, 0);
  };
  const auto key = cv(id);
  const auto likely = makeExpr<Analyzer::LikelihoodExpr>(cv(b), 0.9375);
  const RelAlgExecutionUnit unit{
      {InputDescriptor(db, table, 0)},
      {std::make_shared<InputColDescriptor>(id->columnId, table, db, 0),
       std::make_shared<InputColDescriptor>(b->columnId, table, db, 0)},
      {},
      {},
      {},
      {nullptr},
      {key.get(), likely.get()},
      nullptr,
      SortInfo(),
      4};
  exec->mockDeviceIdSelectionLogicToOnlyUseSingleDevice();
  auto co = CompilationOptions::defaults(cpu);
  co.allow_lazy_fetch = true;
  size_t guess = 4;
  ColumnCacheMap cache;
  const auto result = exec->executeWorkUnit(guess,
                                            /*is_agg=*/false,
                                            get_table_infos(unit, exec.get()),
                                            unit,
                                            co,
                                            ExecutionOptions::defaults(),
                                            nullptr,
                                            /*has_cardinality_estimation=*/false,
                                            cache);
  ASSERT_TRUE(result);
  ASSERT_EQ(result->getLazyFetchInfo().size(), 2u);
  EXPECT_TRUE(result->getLazyFetchInfo()[0].is_lazily_fetched);
  EXPECT_FALSE(result->getLazyFetchInfo()[1].is_lazily_fetched);
  EXPECT_FALSE(result->hasDeferredLazyFetchChunks());
  std::vector<std::pair<int64_t, int64_t>> rows;
  for (auto row = result->getNextRow(false, false); !row.empty();
       row = result->getNextRow(false, false)) {
    ASSERT_EQ(row.size(), 2u);
    rows.emplace_back(v<int64_t>(row[0]), v<int64_t>(row[1]));
  }
  std::sort(rows.begin(), rows.end());
  const decltype(rows) expected{
      {10, 1}, {20, 0}, {30, inline_int_null_value<int8_t>()}, {40, 0}};
  EXPECT_EQ(expected, rows);
}

class HighCardinalityStringEnv : public ::testing::Test {
 protected:
  void SetUp() override {
    run_ddl_statement("DROP TABLE IF EXISTS high_cardinality_str;");
    run_ddl_statement(
        "CREATE TABLE high_cardinality_str (x INT, str TEXT ENCODING DICT (32));");
    QR::get()->runSQL("INSERT INTO high_cardinality_str VALUES (1, 'hi');",
                      ExecutorDeviceType::CPU);
    QR::get()->runSQL("INSERT INTO high_cardinality_str VALUES (2, 'bye');",
                      ExecutorDeviceType::CPU);
  }

  void TearDown() override {
    // Direct work units retain table metadata and the mocked device selection.
    Executor::nukeCacheOfExecutors();
    run_ddl_statement("DROP TABLE IF EXISTS high_cardinality_str;");
  }
};

TEST_F(HighCardinalityStringEnv, PerfectHashNoFallback) {
  // make our own executor with a custom col ranges cache
  auto executor =
      Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID, "", "", SystemParameters());
  auto cat = QR::get()->getCatalog().get();
  CHECK(cat);

  auto td = cat->getMetadataForTable("high_cardinality_str");
  CHECK(td);
  auto cd = cat->getMetadataForColumn(td->tableId, "str");
  CHECK(cd);
  auto filter_cd = cat->getMetadataForColumn(td->tableId, "x");
  CHECK(filter_cd);

  auto db_id = cat->getDatabaseId();
  PhysicalInput group_phys_input{cd->columnId, td->tableId, db_id};
  PhysicalInput filter_phys_input{filter_cd->columnId, td->tableId, db_id};

  std::unordered_set<PhysicalInput> phys_inputs{group_phys_input, filter_phys_input};
  std::unordered_set<shared::TableKey> phys_table_ids;
  phys_table_ids.insert({cat->getDatabaseId(), group_phys_input.table_id});
  executor->setupCaching(phys_inputs, phys_table_ids);

  auto input_descs = std::vector<InputDescriptor>{InputDescriptor(db_id, td->tableId, 0)};
  std::list<std::shared_ptr<const InputColDescriptor>> input_col_descs;
  input_col_descs.push_back(
      std::make_shared<InputColDescriptor>(cd->columnId, td->tableId, db_id, 0));
  input_col_descs.push_back(
      std::make_shared<InputColDescriptor>(filter_cd->columnId, td->tableId, db_id, 0));

  std::vector<InputTableInfo> table_infos = get_table_infos(input_descs, executor.get());

  auto count_expr = makeExpr<Analyzer::AggExpr>(
      SQLTypeInfo(kBIGINT, false), kCOUNT, nullptr, false, nullptr);
  auto group_expr = makeExpr<Analyzer::ColumnVar>(
      cd->columnType, shared::ColumnKey{db_id, td->tableId, cd->columnId}, 0);
  auto filter_col_expr = makeExpr<Analyzer::ColumnVar>(
      filter_cd->columnType,
      shared::ColumnKey{db_id, td->tableId, filter_cd->columnId},
      0);
  Datum d{int64_t(1)};
  auto filter_val_expr = makeExpr<Analyzer::Constant>(SQLTypeInfo(kINT, false), false, d);
  auto simple_filter_expr = makeExpr<Analyzer::BinOper>(SQLTypeInfo(kBOOLEAN, false),
                                                        false,
                                                        SQLOps::kEQ,
                                                        SQLQualifier::kONE,
                                                        filter_col_expr,
                                                        filter_val_expr);
  RelAlgExecutionUnit ra_exe_unit{input_descs,
                                  input_col_descs,
                                  {simple_filter_expr},
                                  {},
                                  {},
                                  {group_expr},
                                  {count_expr.get()},
                                  nullptr,
                                  SortInfo(),
                                  0};
  executor->mockDeviceIdSelectionLogicToOnlyUseSingleDevice();

  ColumnCacheMap column_cache;
  size_t max_groups_buffer_entry_guess = 1;

  auto result =
      executor->executeWorkUnit(max_groups_buffer_entry_guess,
                                /*is_agg=*/true,
                                table_infos,
                                ra_exe_unit,
                                CompilationOptions::defaults(ExecutorDeviceType::CPU),
                                ExecutionOptions::defaults(),
                                nullptr,
                                /*has_cardinality_estimation=*/false,
                                column_cache);
  EXPECT_TRUE(result);
  EXPECT_EQ(result->rowCount(), size_t(1));
  auto row = result->getNextRow(false, false);
  EXPECT_EQ(row.size(), size_t(1));
  EXPECT_EQ(v<int64_t>(row[0]), 1);
}

std::unordered_set<PhysicalInput> setup_str_col_caching(PhysicalInput& group_phys_input,
                                                        const int64_t min,
                                                        const int64_t max,
                                                        PhysicalInput& filter_phys_input,
                                                        Executor* executor) {
  std::unordered_set<PhysicalInput> phys_inputs{group_phys_input, filter_phys_input};
  std::unordered_set<shared::TableKey> phys_table_ids;
  auto db_id = QR::get()->getCatalog()->getDatabaseId();
  phys_table_ids.insert({db_id, group_phys_input.table_id});
  executor->setupCaching(phys_inputs, phys_table_ids);
  auto filter_col_range = executor->getColRange(filter_phys_input);
  // reset the col range to trigger the optimization
  AggregatedColRange col_range_cache;
  col_range_cache.setColRange(group_phys_input,
                              ExpressionRange::makeIntRange(min, max, 0, false));
  col_range_cache.setColRange(filter_phys_input, filter_col_range);
  executor->setColRangeCache(col_range_cache);
  return phys_inputs;
}

TEST_F(HighCardinalityStringEnv, BaselineFallbackTest) {
  // make our own executor with a custom col ranges cache
  auto executor =
      Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID, "", "", SystemParameters());
  auto cat = QR::get()->getCatalog().get();
  CHECK(cat);

  auto td = cat->getMetadataForTable("high_cardinality_str");
  CHECK(td);
  auto cd = cat->getMetadataForColumn(td->tableId, "str");
  CHECK(cd);
  auto filter_cd = cat->getMetadataForColumn(td->tableId, "x");
  CHECK(filter_cd);

  auto db_id = cat->getDatabaseId();
  PhysicalInput group_phys_input{cd->columnId, td->tableId, db_id};
  PhysicalInput filter_phys_input{filter_cd->columnId, td->tableId, db_id};

  // 134217728 is 1 additional value over the max buffer size
  auto phys_inputs = setup_str_col_caching(
      group_phys_input, /*min=*/0, /*max=*/134217728, filter_phys_input, executor.get());

  auto input_descs = std::vector<InputDescriptor>{InputDescriptor(db_id, td->tableId, 0)};
  std::list<std::shared_ptr<const InputColDescriptor>> input_col_descs;
  input_col_descs.push_back(
      std::make_shared<InputColDescriptor>(cd->columnId, td->tableId, db_id, 0));
  input_col_descs.push_back(
      std::make_shared<InputColDescriptor>(filter_cd->columnId, td->tableId, db_id, 0));

  std::vector<InputTableInfo> table_infos = get_table_infos(input_descs, executor.get());

  auto count_expr = makeExpr<Analyzer::AggExpr>(
      SQLTypeInfo(kBIGINT, false), kCOUNT, nullptr, false, nullptr);
  auto group_expr = makeExpr<Analyzer::ColumnVar>(
      cd->columnType, shared::ColumnKey{db_id, td->tableId, cd->columnId}, 0);
  auto filter_col_expr = makeExpr<Analyzer::ColumnVar>(
      filter_cd->columnType,
      shared::ColumnKey{db_id, td->tableId, filter_cd->columnId},
      0);
  Datum d{int64_t(1)};
  auto filter_val_expr = makeExpr<Analyzer::Constant>(SQLTypeInfo(kINT, false), false, d);
  auto simple_filter_expr = makeExpr<Analyzer::BinOper>(SQLTypeInfo(kBOOLEAN, false),
                                                        false,
                                                        SQLOps::kEQ,
                                                        SQLQualifier::kONE,
                                                        filter_col_expr,
                                                        filter_val_expr);
  RelAlgExecutionUnit ra_exe_unit{input_descs,
                                  input_col_descs,
                                  {simple_filter_expr},
                                  {},
                                  {},
                                  {group_expr},
                                  {count_expr.get()},
                                  nullptr,
                                  SortInfo(),
                                  0};
  executor->mockDeviceIdSelectionLogicToOnlyUseSingleDevice();

  ColumnCacheMap column_cache;
  size_t max_groups_buffer_entry_guess = 1;
  // expect throw w/out cardinality estimation
  EXPECT_THROW(
      executor->executeWorkUnit(max_groups_buffer_entry_guess,
                                /*is_agg=*/true,
                                table_infos,
                                ra_exe_unit,
                                CompilationOptions::defaults(ExecutorDeviceType::CPU),
                                ExecutionOptions::defaults(),
                                nullptr,
                                /*has_cardinality_estimation=*/false,
                                column_cache),
      CardinalityEstimationRequired);

  auto result =
      executor->executeWorkUnit(max_groups_buffer_entry_guess,
                                /*is_agg=*/true,
                                table_infos,
                                ra_exe_unit,
                                CompilationOptions::defaults(ExecutorDeviceType::CPU),
                                ExecutionOptions::defaults(),
                                nullptr,
                                /*has_cardinality_estimation=*/true,
                                column_cache);
  EXPECT_TRUE(result);
  EXPECT_EQ(result->rowCount(), size_t(1));
  auto row = result->getNextRow(false, false);
  EXPECT_EQ(row.size(), size_t(1));
  EXPECT_EQ(v<int64_t>(row[0]), 1);
}

TEST_F(HighCardinalityStringEnv, BaselineNoFilters) {
  // Exercise the same one-entry-over-limit boundary without making sanitizers scan
  // the production-sized perfect-hash buffer. The limit is restored before this test
  // returns, including when execution throws.
  const auto original_max_buffer_size = kMaxBufferSize;
  ScopeGuard reset_max_buffer_size = [original_max_buffer_size] {
    kMaxBufferSize = original_max_buffer_size;
  };
  kMaxBufferSize = 1 << 20;

  // make our own executor with a custom col ranges cache
  auto executor =
      Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID, "", "", SystemParameters());
  auto cat = QR::get()->getCatalog().get();
  CHECK(cat);

  auto td = cat->getMetadataForTable("high_cardinality_str");
  CHECK(td);
  auto cd = cat->getMetadataForColumn(td->tableId, "str");
  CHECK(cd);
  auto filter_cd = cat->getMetadataForColumn(td->tableId, "x");
  CHECK(filter_cd);

  auto db_id = cat->getDatabaseId();
  PhysicalInput group_phys_input{cd->columnId, td->tableId, db_id};
  PhysicalInput filter_phys_input{filter_cd->columnId, td->tableId, db_id};

  // The inclusive range contains one more entry than the configured perfect-hash limit.
  const auto max_perfect_hash_entry_count =
      static_cast<int64_t>(kMaxBufferSize / (2 * sizeof(int64_t)));
  auto phys_inputs = setup_str_col_caching(group_phys_input,
                                           /*min=*/0,
                                           /*max=*/max_perfect_hash_entry_count,
                                           filter_phys_input,
                                           executor.get());

  auto input_descs = std::vector<InputDescriptor>{InputDescriptor(db_id, td->tableId, 0)};
  std::list<std::shared_ptr<const InputColDescriptor>> input_col_descs;
  input_col_descs.push_back(
      std::make_shared<InputColDescriptor>(cd->columnId, td->tableId, db_id, 0));
  input_col_descs.push_back(
      std::make_shared<InputColDescriptor>(filter_cd->columnId, td->tableId, db_id, 0));

  std::vector<InputTableInfo> table_infos = get_table_infos(input_descs, executor.get());

  auto count_expr = makeExpr<Analyzer::AggExpr>(
      SQLTypeInfo(kBIGINT, false), kCOUNT, nullptr, false, nullptr);
  auto group_expr = makeExpr<Analyzer::ColumnVar>(
      cd->columnType, shared::ColumnKey{db_id, td->tableId, cd->columnId}, 0);

  RelAlgExecutionUnit ra_exe_unit{input_descs,
                                  input_col_descs,
                                  {},
                                  {},
                                  {},
                                  {group_expr},
                                  {count_expr.get()},
                                  nullptr,
                                  SortInfo(),
                                  0};
  executor->mockDeviceIdSelectionLogicToOnlyUseSingleDevice();

  ColumnCacheMap column_cache;
  size_t max_groups_buffer_entry_guess = 1;
  // no filters, so expect no throw w/out cardinality estimation
  auto result =
      executor->executeWorkUnit(max_groups_buffer_entry_guess,
                                /*is_agg=*/true,
                                table_infos,
                                ra_exe_unit,
                                CompilationOptions::defaults(ExecutorDeviceType::CPU),
                                ExecutionOptions::defaults(),
                                nullptr,
                                /*has_cardinality_estimation=*/false,
                                column_cache);
  EXPECT_TRUE(result);
  EXPECT_EQ(result->rowCount(), size_t(2));
  {
    auto row = result->getNextRow(false, false);
    EXPECT_EQ(row.size(), size_t(1));
    EXPECT_EQ(v<int64_t>(row[0]), 1);
  }
  {
    auto row = result->getNextRow(false, false);
    EXPECT_EQ(row.size(), size_t(1));
    EXPECT_EQ(v<int64_t>(row[0]), 1);
  }
}

namespace {

ResultSetPtr estimator_partial(const RelAlgExecutionUnit& unit) {
  return std::make_shared<ResultSet>(
      unit.estimator, ExecutorDeviceType::CPU, 0, nullptr, nullptr);
}

template <typename Element>
void check_estimator_merge(const RelAlgExecutionUnit& unit,
                           const int expected_first,
                           const int expected_last) {
  const auto executor_id = Executor::UNITARY_EXECUTOR_ID;
  std::vector<std::pair<ResultSetPtr, std::vector<size_t>>> partials;
  EXPECT_FALSE(reduce_estimator_results(unit, partials, executor_id));
  auto first = estimator_partial(unit);
  partials.emplace_back(first, std::vector<size_t>{});
  ASSERT_EQ(first, reduce_estimator_results(unit, partials, executor_id));
  EXPECT_EQ(1u, first->getNDVEstimator());

  const auto last = unit.estimator->getBufferSize() / sizeof(Element) - 1;
  const auto set_ends = [last](const ResultSetPtr& result, Element front, Element back) {
    auto* data = reinterpret_cast<Element*>(result->getHostEstimatorBuffer());
    data[0] = front;
    data[last] = back;
  };
  set_ends(first, 1, 0);
  for (const auto& ends : {std::pair{2, 8}, std::pair{4, 2}}) {
    auto next = estimator_partial(unit);
    set_ends(next, ends.first, ends.second);
    partials.emplace_back(next, std::vector<size_t>{});
  }
  ASSERT_EQ(first, reduce_estimator_results(unit, partials, executor_id));
  const auto* merged = reinterpret_cast<const Element*>(first->getHostEstimatorBuffer());
  EXPECT_EQ(expected_first, merged[0]);
  EXPECT_EQ(expected_last, merged[last]);
}

}  // namespace

TEST(EstimatorReduction, MergesPartialsByRepresentation) {
  ScopeGuard restore = [prior = g_enable_result_reduction_pipeline] {
    g_enable_result_reduction_pipeline = prior;
  };
  const auto key = makeExpr<Analyzer::ColumnVar>(
      SQLTypeInfo(kINT, true), shared::ColumnKey{1, 1, 1}, 0);
  const RelAlgExecutionUnit source{{}, {}, {}, {}, {}, {key}, {}, nullptr, SortInfo(), 0};
  g_enable_result_reduction_pipeline = false;
  const auto linear = source.createNdvExecutionUnit(1);
  ASSERT_EQ(1024u * 1024u, linear.estimator->getBufferSize());
  EXPECT_EQ(linear.estimator->getBufferSize(),
            linear.estimator->getRuntimeFunctionParameter());
  check_estimator_merge<int8_t>(linear, 7, 10);
  const auto large = source.createNdvExecutionUnit(std::numeric_limits<int64_t>::max());
  EXPECT_TRUE(dynamic_cast<const Analyzer::LargeNDVEstimator*>(large.estimator.get()));

  g_enable_result_reduction_pipeline = true;
  const auto hll = source.createNdvExecutionUnit(1);
  ASSERT_TRUE(dynamic_cast<const Analyzer::HllNDVEstimator*>(hll.estimator.get()));
  EXPECT_EQ(Analyzer::HllNDVEstimator::kPrecisionBits,
            hll.estimator->getRuntimeFunctionParameter());
  check_estimator_merge<int32_t>(hll, 4, 8);
}

TEST(EstimatorReduction, BitmapMergeObservesSessionCancellation) {
  const auto executor = Executor::getExecutor(1);
  const std::string session = "bitmap-estimator-reduction", submission = "submission";
  ScopeGuard restore = [&, prior = g_enable_non_kernel_time_query_interrupt] {
    executor->clearQuerySessionStatus(session, submission);
    g_enable_non_kernel_time_query_interrupt = prior;
  };
  g_enable_non_kernel_time_query_interrupt = true;
  executor->enrollQuerySession(session,
                               "SELECT",
                               submission,
                               executor->getExecutorId(),
                               QuerySessionStatus::RUNNING_QUERY_KERNEL);
  executor->updateQuerySessionStatus(
      session, submission, QuerySessionStatus::RUNNING_REDUCTION);
  executor->interrupt(session, session);
  ASSERT_TRUE(executor->checkNonKernelTimeInterrupted());

  const auto estimator =
      makeExpr<Analyzer::NDVEstimator>(std::list<std::shared_ptr<Analyzer::Expr>>{});
  const RelAlgExecutionUnit unit{{}, {}, {}, {}, {}, {}, {}, estimator, SortInfo(), 0};
  std::vector<std::pair<ResultSetPtr, std::vector<size_t>>> partials{
      {estimator_partial(unit), {}}, {estimator_partial(unit), {}}};
  try {
    reduce_estimator_results(unit, partials, executor->getExecutorId());
    FAIL() << "Expected interrupted estimator reduction";
  } catch (const QueryExecutionError& e) {
    EXPECT_TRUE(e.hasErrorCode(ErrorCode::INTERRUPTED));
  }
}

class InputMetadataTest : public ::testing::Test {
 protected:
  void SetUp() override {
    run_ddl_statement("DROP TABLE IF EXISTS meta_shards;");
    run_ddl_statement(
        "CREATE TABLE meta_shards (x INT NOT NULL, SHARD KEY(x)) "
        "WITH (SHARD_COUNT=2, FRAGMENT_SIZE=2);");
  }
  void TearDown() override {
    g_enable_input_metadata_reuse = prior_;
    run_ddl_statement("DROP TABLE IF EXISTS meta_shards;");
  }

 private:
  const bool prior_ = g_enable_input_metadata_reuse;
};

TEST_F(InputMetadataTest, PhysicalOrderAndIndependentFragmentVectors) {
  auto* qr = QR::get();
  const auto cat = qr->getCatalog();
  const auto td = cat->getMetadataForTable("meta_shards");
  const shared::TableKey key{cat->getDatabaseId(), td->tableId};
  const auto executor = qr->getExecutor();
  const auto shards = cat->getPhysicalTablesDescriptors(td);
  ASSERT_EQ(2u, shards.size());
  InputTableInfoCache counts(executor.get());
  for (const bool enabled : {false, true}) {
    g_enable_input_metadata_reuse = enabled;
    counts.clear();
    EXPECT_EQ(0u, counts.getPhysicalNumTuples(key));
    const auto empty = build_table_info(shards);
    ASSERT_EQ(2u, empty.fragments.size());
    EXPECT_EQ(0u, empty.getPhysicalNumTuples());
    for (size_t i = 0; i < shards.size(); ++i) {
      EXPECT_EQ(shards[i]->tableId, empty.fragments[i].physicalTableId);
    }
  }

  qr->runSQL("INSERT INTO meta_shards VALUES (1), (2), (3), (4), (5), (6);",
             ExecutorDeviceType::CPU);
  const auto col = cat->getMetadataForColumn(td->tableId, "x")->columnId;
  // Even keys go to shard 0, odd keys to shard 1.
  constexpr std::array<int, 4> minima{2, 6, 1, 5};
  constexpr std::array<int, 4> maxima{4, 6, 3, 5};
  for (const bool enabled : {false, true}) {
    g_enable_input_metadata_reuse = enabled;
    counts.clear();
    EXPECT_EQ(6u, counts.getPhysicalNumTuples(key));
    InputTableInfoCache cache(executor.get());
    auto snapshot = cache.getTableInfo(key);
    ASSERT_EQ(4u, snapshot.fragments.size());
    EXPECT_EQ(6u, snapshot.getPhysicalNumTuples());
    for (size_t i = 0; i < snapshot.fragments.size(); ++i) {
      const auto& frag = snapshot.fragments[i];
      EXPECT_EQ(shards[i / 2]->tableId, frag.physicalTableId);
      const auto& metadata = *frag.getChunkMetadataMapPhysical().at(col);
      const size_t rows = i % 2 == 0 ? 2 : 1;
      EXPECT_EQ(rows, frag.getPhysicalNumTuples());
      EXPECT_EQ(rows, metadata.numElements);
      EXPECT_EQ(minima[i], metadata.chunkStats.min.intval);
      EXPECT_EQ(maxima[i], metadata.chunkStats.max.intval);
    }
    const auto devices = snapshot.fragments.front().deviceIds;
    ASSERT_FALSE(devices.empty());
    snapshot.fragments.front().deviceIds.clear();
    snapshot.fragments.front().setPhysicalNumTuples(0);
    snapshot.fragments.pop_back();
    const auto hit = cache.getTableInfo(key);
    ASSERT_EQ(4u, hit.fragments.size());
    EXPECT_EQ(2u, hit.fragments.front().getPhysicalNumTuples());
    EXPECT_EQ(devices, hit.fragments.front().deviceIds);
    EXPECT_EQ(6u, cache.getPhysicalNumTuples(key));

    auto remapped = cache.getTableInfo(key);
    for (auto& frag : remapped.fragments) {
      frag.deviceIds.resize(MemoryLevel::GPU_LEVEL + 1);
      frag.deviceIds[MemoryLevel::GPU_LEVEL] = 3;
    }
    cache.updateTableInfo(key, std::move(remapped), {3});
    const auto updated = cache.getTableInfo(key);
    ASSERT_EQ(4u, updated.fragments.size());
    for (const auto& frag : updated.fragments) {
      EXPECT_EQ(3, frag.deviceIds.at(MemoryLevel::GPU_LEVEL));
    }
    EXPECT_EQ(devices, hit.fragments.front().deviceIds);
  }
}

TEST_F(InputMetadataTest, RepeatedTableInputs) {
  ScopeGuard restore = [cache = g_use_query_resultset_cache,
                        retry = g_allow_cpu_retry,
                        step_retry = g_allow_query_step_cpu_retry] {
    g_use_query_resultset_cache = cache;
    g_allow_cpu_retry = retry;
    g_allow_query_step_cpu_retry = step_retry;
  };
  g_use_query_resultset_cache = g_allow_cpu_retry = g_allow_query_step_cpu_retry = false;
  auto* qr = QR::get();
  qr->runSQL("INSERT INTO meta_shards VALUES (1), (2), (3), (4), (5), (6);",
             ExecutorDeviceType::CPU);
  for (const auto dt : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    SKIP_NO_GPU();
    for (const bool enabled : {false, true}) {
      g_enable_input_metadata_reuse = enabled;
      auto result = qr->runSQL(
          "SELECT COUNT(*), SUM(a.x), SUM(b.x) FROM meta_shards a "
          "JOIN meta_shards b ON a.x = b.x WHERE a.x >= 2;",
          dt);
      const auto row = result->getNextRow(false, false);
      ASSERT_EQ(3u, row.size());
      EXPECT_EQ(5, v<int64_t>(row[0]));
      EXPECT_EQ(20, v<int64_t>(row[1]));
      EXPECT_EQ(20, v<int64_t>(row[2]));
      EXPECT_TRUE(result->getNextRow(false, false).empty());
    }
  }
}

TEST(StaticGroupByWatchdog, DescriptorThresholds) {
  using Kind = QueryDescriptionType;
  ColRangeInfo range{Kind::GroupByBaselineHash, 0, 0, 0, false};
  EXPECT_FALSE(range.exceedsGroupByWatchdogLimit(2, 7, 7, 9));
  EXPECT_TRUE(range.exceedsGroupByWatchdogLimit(2, 8, 7, 9));
  range = {Kind::GroupByPerfectHash, -10, 9, 2, true};
  EXPECT_FALSE(range.exceedsGroupByWatchdogLimit(1, 8, 7, 9));
  ++range.max;
  EXPECT_TRUE(range.exceedsGroupByWatchdogLimit(1, 8, 7, 9));
  EXPECT_FALSE(range.exceedsGroupByWatchdogLimit(2, 8, 7, 9));
  range = {Kind::GroupByPerfectHash, 0, -1, 0, false};
  EXPECT_FALSE(range.exceedsGroupByWatchdogLimit(1, 0, 0, 0));
  range.min = 1;
  EXPECT_TRUE(range.exceedsGroupByWatchdogLimit(1, 0, 0, 0));
  // A baseline allocation is guarded by its requested entry count, not its key span.
  range = {Kind::GroupByBaselineHash, 0, -1, 0, false};
  EXPECT_FALSE(range.exceedsGroupByWatchdogLimit(1, 7, 7, 0));
  EXPECT_TRUE(range.exceedsGroupByWatchdogLimit(1, 8, 7, 0));
  range = {Kind::GroupByPerfectHash, INT64_MIN, INT64_MAX, 0, false};
  EXPECT_TRUE(range.exceedsGroupByWatchdogLimit(1, 0, 7, 9));
  range.hash_type_ = Kind::Projection;
  EXPECT_FALSE(range.exceedsGroupByWatchdogLimit(1, 8, 7, 9));
}

TEST(StaticGroupByWatchdog, LaterAggregateKeepsFixedServerLimit) {
  constexpr auto cpu = ExecutorDeviceType::CPU;
  const auto watchdog = g_enable_watchdog;
  const auto pipeline = g_enable_result_reduction_pipeline;
  const auto baseline_limit = kWatchdogBaselineNumMaxGroups;
  const auto result_cache = g_use_query_resultset_cache;
  ScopeGuard restore = [=] {
    g_enable_watchdog = watchdog;
    g_enable_result_reduction_pipeline = pipeline;
    kWatchdogBaselineNumMaxGroups = baseline_limit;
    g_use_query_resultset_cache = result_cache;
  };
  g_use_query_resultset_cache = false;
  g_enable_result_reduction_pipeline = false;
  g_enable_watchdog = true;
  const std::string table{"static_watchdog_steps"};
  run_ddl_statement("DROP TABLE IF EXISTS " + table + ";");
  ScopeGuard drop = [&] { run_ddl_statement("DROP TABLE " + table + ";"); };
  run_ddl_statement("CREATE TABLE " + table + " (k INT NOT NULL, v DOUBLE NOT NULL);");
  const auto empty =
      QR::get()->runSQL("SELECT k, COUNT(*) FROM " + table + " GROUP BY k;", cpu);
  ASSERT_EQ(0u, empty->rowCount());
  kWatchdogBaselineNumMaxGroups = 0;
  QR::get()->runSQL("INSERT INTO " + table + " VALUES (1,2), (1,4), (2,2), (3,7);", cpu);
  const std::string inner = "SELECT k, MIN(v) AS m FROM " + table + " GROUP BY k";
  const std::string sql = "SELECT m, COUNT(*) FROM (" + inner + ") q GROUP BY m;";
  const auto first = QR::get()->runSQL(inner + ";", cpu);
  ASSERT_EQ(QueryDescriptionType::GroupByPerfectHash, first->getQueryDescriptionType());
  ASSERT_EQ(3u, first->rowCount());
  // Only the outer floating-point group key requires baseline hashing.
  try {
    QR::get()->runSQL(sql, cpu);
    FAIL() << "later baseline aggregate bypassed the fixed server limit";
  } catch (const std::runtime_error& e) {
    EXPECT_STREQ("Query would use too much memory", e.what());
  }
  for (bool resource_aware : {false, true}) {
    g_enable_watchdog = resource_aware;
    g_enable_result_reduction_pipeline = resource_aware;
    auto result = QR::get()->runSQL(sql, cpu);
    ASSERT_EQ(QueryDescriptionType::GroupByBaselineHash,
              result->getQueryDescriptionType());
    std::vector<std::pair<double, int64_t>> groups;
    for (auto row = result->getNextRow(false, false); !row.empty();
         row = result->getNextRow(false, false)) {
      ASSERT_EQ(2u, row.size());
      groups.emplace_back(v<double>(row[0]), v<int64_t>(row[1]));
    }
    std::sort(groups.begin(), groups.end());
    EXPECT_EQ((std::vector<std::pair<double, int64_t>>{{2.0, 2}, {7.0, 1}}), groups);
  }
}

class CardinalityCacheSource : public ::testing::Test {
 protected:
  void SetUp() override {
    g_use_estimator_result_cache = true;
    g_use_query_resultset_cache = g_enable_result_reduction_pipeline = false;
    g_allow_cpu_retry = g_allow_query_step_cpu_retry = false;
    g_big_group_threshold = 0;  // Estimate a baseline GROUP BY even on this small input.
    run_ddl_statement("DROP TABLE IF EXISTS estimate_source;");
    run_ddl_statement(
        "CREATE TABLE estimate_source (k INT NOT NULL, x DOUBLE NOT NULL)"
        " WITH (FRAGMENT_SIZE=2);");
    QR::get()->runSQL("INSERT INTO estimate_source VALUES (1,2),(1,3),(2,2),(3,7);",
                      ExecutorDeviceType::CPU);
    Executor::clearCardinalityCache();
  }

  void TearDown() override {
    Executor::clearCardinalityCache();
    run_ddl_statement("DROP TABLE estimate_source;");
    g_use_estimator_result_cache = estimator_;
    g_use_query_resultset_cache = results_;
    g_enable_result_reduction_pipeline = pipeline_;
    g_allow_cpu_retry = retry_;
    g_allow_query_step_cpu_retry = step_retry_;
    g_big_group_threshold = threshold_;
  }

  // Copy keys actually inserted by SQL. The projection count map is unrelated.
  static std::unordered_set<CardinalityCacheKey> keys() {
    heavyai::shared_lock<heavyai::shared_mutex> lock(Executor::recycler_mutex_);
    std::unordered_set<CardinalityCacheKey> result;
    for (const auto& entry : Executor::cardinality_cache_) {
      result.insert(entry.first);
    }
    return result;
  }

  static std::vector<InputTableInfo> describe_temp(Executor* exec,
                                                   const RelAlgExecutionUnit& unit,
                                                   const ResultSetPtr& rows,
                                                   const int table_id = -1) {
    const TemporaryTables temps{{table_id, rows}};
    const auto previous = exec->temporary_tables_;
    ScopeGuard restore = [&] { exec->temporary_tables_ = previous; };
    exec->temporary_tables_ = &temps;
    return get_table_infos(unit, exec);
  }

  using Groups = std::vector<std::pair<double, int64_t>>;
  static Groups grouped(const std::string& sql,
                        const ExecutorDeviceType device,
                        const std::vector<size_t>& fragments = {}) {
    auto eo = QR::defaultExecutionOptionsForRunSQL();
    eo.outer_fragment_indices = fragments;
    const auto rows = QR::get()->runSQL(sql, CompilationOptions::defaults(device), eo);
    Groups result;
    for (auto row = rows->getNextRow(false, false); !row.empty();
         row = rows->getNextRow(false, false)) {
      result.emplace_back(v<double>(row.at(0)), v<int64_t>(row.at(1)));
    }
    std::sort(result.begin(), result.end());
    return result;
  }

 private:
  const bool estimator_{g_use_estimator_result_cache};
  const bool results_{g_use_query_resultset_cache};
  const bool pipeline_{g_enable_result_reduction_pipeline};
  const bool retry_{g_allow_cpu_retry};
  const bool step_retry_{g_allow_query_step_cpu_retry};
  const size_t threshold_{g_big_group_threshold};
};

TEST_F(CardinalityCacheSource, DisabledEstimatorCacheLeavesEntriesUntouched) {
  const std::string sql = "SELECT x, COUNT(*) FROM estimate_source GROUP BY x;";
  const Groups expected{{2, 2}, {3, 1}, {7, 1}};
  const auto cpu = ExecutorDeviceType::CPU;
  g_use_estimator_result_cache = false;
  EXPECT_EQ(expected, grouped(sql, cpu));
  EXPECT_TRUE(keys().empty());

  g_use_estimator_result_cache = true;
  EXPECT_EQ(expected, grouped(sql, cpu));
  const auto populated = keys();
  ASSERT_FALSE(populated.empty());
  g_use_estimator_result_cache = false;
  EXPECT_EQ(expected, grouped(sql, cpu));
  EXPECT_EQ(populated, keys());
  g_use_estimator_result_cache = true;
  EXPECT_EQ(expected, grouped(sql, cpu));
  EXPECT_EQ(populated, keys());
}

TEST_F(CardinalityCacheSource, TemporaryProjectionWatchdogUsesLogicalSize) {
  const auto cpu = ExecutorDeviceType::CPU;
  const auto exec = QR::get()->getExecutor();
  const auto col = makeExpr<Analyzer::ColumnVar>(
      SQLTypeInfo(kINT, true), shared::ColumnKey{0, -1, 0}, 0);
  RelAlgExecutionUnit unit{{InputDescriptor(0, -1, 0)},
                           {},
                           {},
                           {},
                           {},
                           {nullptr},
                           {col.get()},
                           nullptr,
                           SortInfo(),
                           0};
  unit.query_hint.registerHint(QueryHint::kWatchdogMaxProjectedRowsPerDevice);
  unit.query_hint.watchdog_max_projected_rows_per_device = 2;
  for (const bool pipeline : {false, true}) {
    g_enable_result_reduction_pipeline = pipeline;
    for (const bool empty : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "pipeline=" << pipeline << ", empty=" << empty);
      const auto rows =
          QR::get()->runSQL(empty ? "SELECT k FROM estimate_source WHERE k < 0;"
                                  : "SELECT k FROM estimate_source;",
                            cpu);
      const auto infos = describe_temp(exec.get(), unit, rows);
      ASSERT_EQ(1u, infos.size());
      const auto& ti = infos.front().info;
      ASSERT_FALSE(ti.fragments.empty());
      if (!pipeline) {
        ASSERT_EQ(1u, ti.fragments.size());
        EXPECT_EQ(0u, ti.getPhysicalNumTuples());
        EXPECT_EQ(0u, ti.fragments.front().getPhysicalNumTuples());
      }
      if (empty) {
        EXPECT_NO_THROW(fragment_dispatch::check_work_unit_watchdog(unit, infos, cpu, 1));
      } else {
        EXPECT_THROW(fragment_dispatch::check_work_unit_watchdog(unit, infos, cpu, 1),
                     WatchdogException);
        auto boundary = unit;
        boundary.query_hint.watchdog_max_projected_rows_per_device = 5;
        EXPECT_NO_THROW(
            fragment_dispatch::check_work_unit_watchdog(boundary, infos, cpu, 1));
        boundary.query_hint.watchdog_max_projected_rows_per_device = 4;
        EXPECT_THROW(fragment_dispatch::check_work_unit_watchdog(boundary, infos, cpu, 1),
                     WatchdogException);
        boundary.scan_limit = 4;
        EXPECT_NO_THROW(
            fragment_dispatch::check_work_unit_watchdog(boundary, infos, cpu, 1));
      }
      EXPECT_EQ(empty ? 0u : 4u, ti.getNumTuples());
    }
  }
}

TEST_F(CardinalityCacheSource, MissingTemporaryInputReportsNode) {
  const auto rows =
      QR::get()->runSQL("SELECT k FROM estimate_source;", ExecutorDeviceType::CPU);
  const auto exec = QR::get()->getExecutor();
  const auto col = makeExpr<Analyzer::ColumnVar>(
      SQLTypeInfo(kINT, true), shared::ColumnKey{0, -2, 0}, 0);
  const RelAlgExecutionUnit unit{{InputDescriptor(0, -2, 0)},
                                 {},
                                 {},
                                 {},
                                 {},
                                 {nullptr},
                                 {col.get()},
                                 nullptr,
                                 SortInfo(),
                                 0};
  try {
    describe_temp(exec.get(), unit, rows, -1);
    FAIL() << "unexpected metadata for unregistered node 2";
  } catch (const std::runtime_error& e) {
    EXPECT_STREQ("Failed to find previous query result for node 2", e.what());
  }
  const auto inputs = describe_temp(exec.get(), unit, rows, -2);
  ASSERT_EQ(1u, inputs.size());
  EXPECT_EQ(4u, inputs.front().info.getNumTuples());
}

TEST_F(CardinalityCacheSource, QualifierPreservesMissingColumnRange) {
  ScopeGuard release_executor = [] { Executor::nukeCacheOfExecutors(); };
  const auto exec = QR::get()->getExecutor();
  const auto cat = QR::get()->getCatalog();
  const auto td = cat->getMetadataForTable("estimate_source");
  ASSERT_TRUE(td);
  const auto cd = cat->getMetadataForColumn(td->tableId, "k");
  ASSERT_TRUE(cd);
  const auto db = cat->getDatabaseId();
  const auto table = td->tableId;
  const auto col = makeExpr<Analyzer::ColumnVar>(
      cd->columnType, shared::ColumnKey{db, table, cd->columnId}, 0);
  Datum d{};
  d.intval = 1;
  const auto one = makeExpr<Analyzer::Constant>(SQLTypeInfo(kINT, true), false, d);
  const std::list<std::shared_ptr<Analyzer::Expr>> quals{
      makeExpr<Analyzer::BinOper>(kBOOLEAN, kGT, kONE, col, one)};
  const auto infos = get_table_infos(
      std::vector<InputDescriptor>{InputDescriptor(db, table, 0)}, exec.get());
  exec->setupCaching({{cd->columnId, table, db}}, {{db, table}});
  const auto known = getExpressionRange(col.get(), infos, exec.get(), quals);
  ASSERT_EQ(ExpressionRangeType::Integer, known.getType());
  EXPECT_EQ(2, known.getIntMin());
  EXPECT_EQ(3, known.getIntMax());

  exec->setColRangeCache(AggregatedColRange{});
  const auto missing = getExpressionRange(col.get(), infos, exec.get(), quals);
  EXPECT_EQ(ExpressionRangeType::Invalid, missing.getType());
}

TEST_F(CardinalityCacheSource, InsertEvictsEstimateForSubquery) {
  constexpr auto cpu = ExecutorDeviceType::CPU;
  const std::string sql =
      "SELECT m, COUNT(*) FROM "
      "(SELECT k, MIN(x) AS m FROM estimate_source GROUP BY k) s "
      "GROUP BY m;";
  // The integer inner key uses perfect hashing; the floating-point outer key
  // requires a baseline estimate whose input is the temporary grouped result.
  const Groups before{{2.0, 2}, {7.0, 1}};
  ASSERT_EQ(grouped(sql, cpu), before);
  const auto real_keys = keys();
  ASSERT_EQ(real_keys.size(), size_t(1));
  const auto key = *real_keys.begin();
  const auto catalog = QR::get()->getCatalog();
  const shared::TableKey source{catalog->getDatabaseId(),
                                catalog->getMetadataForTable("estimate_source")->tableId};
  EXPECT_TRUE(key.containsTableKey(source));
  auto exec = QR::get()->getExecutor();
  const auto cached = exec->getCachedCardinality(key);
  ASSERT_TRUE(cached.first);
  ASSERT_GT(cached.second, size_t(0));
  ASSERT_EQ(grouped(sql, cpu), before);
  EXPECT_EQ(cached, exec->getCachedCardinality(key));
  QR::get()->runSQL("INSERT INTO estimate_source VALUES (3,2);", cpu);
  EXPECT_FALSE(exec->getCachedCardinality(key).first);
  EXPECT_EQ(grouped(sql, cpu), (Groups{{2.0, 3}}));
}

TEST_F(CardinalityCacheSource, DeviceSharingAndFragmentScopes) {
  constexpr auto cpu = ExecutorDeviceType::CPU;
  constexpr auto gpu = ExecutorDeviceType::GPU;
  const std::string sql = "SELECT x, COUNT(*) FROM estimate_source GROUP BY x;";
  const Groups all{{2.0, 2}, {3.0, 1}, {7.0, 1}};
  const auto check_fragments =
      [&](std::vector<size_t> ids, const Groups& expected, size_t expected_entries) {
        EXPECT_EQ(grouped(sql, cpu, ids), expected);
        EXPECT_EQ(keys().size(), expected_entries);
      };
  check_fragments({0}, {{2, 1}, {3, 1}}, 1);
  check_fragments({1}, {{2, 1}, {7, 1}}, 2);
  check_fragments({0, 1}, all, 3);
  const auto distinct_subsets = keys();
  check_fragments({1, 0, 1}, all, 3);
  EXPECT_EQ(keys(), distinct_subsets);
  check_fragments({}, all, 4);

  if (skip_tests(gpu)) {
    return;
  }
  const auto off_keys = keys();
  ASSERT_EQ(grouped(sql, gpu), all);
  EXPECT_EQ(keys(), off_keys);
  Executor::clearCardinalityCache();
  ASSERT_EQ(grouped(sql, gpu), all);
  const auto gpu_only = keys();
  ASSERT_EQ(gpu_only.size(), size_t(1));
  EXPECT_TRUE(off_keys.count(*gpu_only.begin()));
  ASSERT_EQ(grouped(sql, cpu), all);
  EXPECT_EQ(keys(), gpu_only);
  g_enable_result_reduction_pipeline = true;
  ASSERT_EQ(grouped(sql, cpu), all);
  ASSERT_EQ(keys().size(), size_t(2));
  ASSERT_EQ(grouped(sql, gpu), all);
  EXPECT_EQ(keys().size(), size_t(3));
}

TEST_F(CardinalityCacheSource, ColumnFreeInputsRetainPhysicalDependencies) {
  const auto catalog = QR::get()->getCatalog();
  const shared::TableKey source{catalog->getDatabaseId(),
                                catalog->getMetadataForTable("estimate_source")->tableId};
  const auto unit = [](const shared::TableKey& key) {
    return RelAlgExecutionUnit{{InputDescriptor(key.db_id, key.table_id, 0)},
                               {},
                               {},
                               {},
                               {},
                               {},
                               {},
                               nullptr,
                               SortInfo(),
                               0};
  };
  auto exec = QR::get()->getExecutor();
  const CardinalityCacheKey scan(unit(source));
  ASSERT_TRUE(scan.containsTableKey(source));
  exec->addToCardinalityCache(scan, 17);
  exec->addToCardinalityCache(scan, 19);
  EXPECT_EQ(exec->getCachedCardinality(scan), Executor::CachedCardinality(true, 17));
  auto hinted = unit(source);
  hinted.query_hint.registerHint(QueryHint::kNDVGroupsEstimatorMultiplier);
  hinted.query_hint.ndv_groups_estimator_multiplier = 1.5000001;
  exec->addToCardinalityCache(CardinalityCacheKey(hinted), 21);
  hinted.query_hint.ndv_groups_estimator_multiplier = 1.5000002;
  EXPECT_FALSE(exec->getCachedCardinality(CardinalityCacheKey(hinted)).first);
  constexpr int temporary_id = -7;
  const auto tmp = unit({0, temporary_id});
  TemporaryTableSourceInfoMap producers{{temporary_id, {41, 73, {source}}}};
  const CardinalityCacheKey original(tmp, {}, &producers);
  ASSERT_TRUE(original.containsTableKey(source));
  exec->addToCardinalityCache(original, 11);
  EXPECT_EQ(exec->getCachedCardinality(original), Executor::CachedCardinality(true, 11));
  // Same result id and producer hashes but different physical dependencies.
  producers.at(temporary_id).physical_table_keys = {{source.db_id + 1, source.table_id}};
  EXPECT_FALSE(
      exec->getCachedCardinality(CardinalityCacheKey(tmp, {}, &producers)).first);
  producers.at(temporary_id).physical_table_keys.clear();
  EXPECT_FALSE(CardinalityCacheKey(tmp, {}, &producers).isCacheable());
  EXPECT_FALSE(CardinalityCacheKey(tmp).isCacheable());
  QR::get()->runSQL("INSERT INTO estimate_source VALUES (3,2);", ExecutorDeviceType::CPU);
  EXPECT_FALSE(exec->getCachedCardinality(scan).first);
  EXPECT_FALSE(exec->getCachedCardinality(original).first);
}

class LowCardinalityThresholdTest : public ::testing::Test {
 protected:
  void SetUp() override {
    run_ddl_statement("DROP TABLE IF EXISTS low_cardinality;");
    run_ddl_statement("CREATE TABLE low_cardinality (fl text,ar text, dep text);");

    // write some data to a file
    boost::filesystem::path filename =
        boost::filesystem::temp_directory_path() / boost::filesystem::unique_path();

    filename.replace_extension(boost::filesystem::path{".csv"});

    std::fstream f(filename.native(), std::ios::binary | std::ios::out | std::ios::trunc);

    CHECK(f.is_open());
    for (size_t i = 0; i < g_big_group_threshold; i++) {
      f << i << ", " << i + 1 << ", " << i + 2 << std::endl;
    }
    f.close();

    // Note the path::string() method  returns the appropriate type on win and linux
    run_ddl_statement("COPY low_cardinality FROM '" + filename.string() +
                      "' WITH (header='false');");
  }

  void TearDown() override { run_ddl_statement("DROP TABLE IF EXISTS low_cardinality;"); }
};

TEST_F(LowCardinalityThresholdTest, GroupBy) {
  for (auto dt : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    SKIP_NO_GPU();

    auto result = QR::get()->runSQL(
        R"(select fl,ar,dep from low_cardinality group by fl,ar,dep;)", dt);
    EXPECT_EQ(result->rowCount(), g_big_group_threshold);
  }
}

TEST_F(LowCardinalityThresholdTest, ResourceAwareWatchdogAdmitsCpuGroupBy) {
  const auto original_watchdog_state = g_enable_watchdog;
  const auto original_pipeline_state = g_enable_result_reduction_pipeline;
  const auto original_group_limit = kWatchdogBaselineNumMaxGroups;
  ScopeGuard restore_globals = [=] {
    g_enable_watchdog = original_watchdog_state;
    g_enable_result_reduction_pipeline = original_pipeline_state;
    kWatchdogBaselineNumMaxGroups = original_group_limit;
  };

  g_enable_watchdog = true;
  g_enable_result_reduction_pipeline = true;
  kWatchdogBaselineNumMaxGroups = 0;

  auto result = QR::get()->runSQL(
      R"(SELECT fl, ar, dep FROM low_cardinality GROUP BY fl, ar, dep;)",
      ExecutorDeviceType::CPU);
  EXPECT_EQ(result->rowCount(), g_big_group_threshold);
}

TEST(DecimalProduct, DistinctUsesCompleteCoefficient) {
  run_ddl_statement("DROP TABLE IF EXISTS exact_product_distinct;");
  const bool retry = g_allow_cpu_retry;
  const bool step_retry = g_allow_query_step_cpu_retry;
  ScopeGuard restore = [&] {
    g_allow_cpu_retry = retry;
    g_allow_query_step_cpu_retry = step_retry;
    run_ddl_statement("DROP TABLE IF EXISTS exact_product_distinct;");
  };
  g_allow_cpu_retry = g_allow_query_step_cpu_retry = false;
  if (g_enable_scalable_decimal_ops) {
    // In units of 10^-12 the coefficients include 10^20, 10^20-1, 0 and 2^64.
    // Neither a double key nor a low-word key suffices.
    run_ddl_statement(
        "CREATE TABLE exact_product_distinct (g INT, a DECIMAL(18,6), b DECIMAL(18,6)) "
        "WITH (FRAGMENT_SIZE=2);");
    QR::get()->runSQL(
        "INSERT INTO exact_product_distinct VALUES (1,10000,10000),"
        "(1,9999.999999,10000.000001),(1,10000.000001,9999.999999),"
        "(1,10000,10000),(1,NULL,10000),(2,NULL,1),(2,1,NULL),"
        "(3,-10000,10000),(3,0,10000),(3,4294.967296,4294.967296);",
        ExecutorDeviceType::CPU);
  } else {
    // Same duplicates, NULLs and groups, all in the ordinary scalar range.
    run_ddl_statement(
        "CREATE TABLE exact_product_distinct (g INT, a DECIMAL(4,2), b DECIMAL(4,2)) "
        "WITH (FRAGMENT_SIZE=2);");
    QR::get()->runSQL(
        "INSERT INTO exact_product_distinct VALUES (1,1,1),(1,.99,1.01),(1,1.01,.99),"
        "(1,1,1),(1,NULL,1),(2,NULL,1),(2,1,NULL),(3,-1,1),(3,0,1),(3,2,2);",
        ExecutorDeviceType::CPU);
  }
  for (auto dt : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    SKIP_NO_GPU();
    for (const bool empty : {false, true}) {
      auto rs = QR::get()->runSQL(
          std::string("SELECT COUNT(DISTINCT a*b) FROM exact_product_distinct") +
              (empty ? " WHERE g=7;" : ";"),
          dt);
      ASSERT_EQ(rs->rowCount(), size_t(1));
      EXPECT_EQ(rs->getColType(0).get_type(), kBIGINT);
      EXPECT_EQ(v<int64_t>(rs->getNextRow(false, false).at(0)), empty ? 0 : 5);
    }
    auto grouped = QR::get()->runSQL(
        "SELECT g,COUNT(DISTINCT a*b) FROM exact_product_distinct GROUP BY g ORDER BY g;",
        dt);
    ASSERT_EQ(grouped->rowCount(), size_t(3));
    const std::array<int64_t, 3> counts{2, 0, 3};
    for (size_t i = 0; i < counts.size(); ++i) {
      const auto row = grouped->getNextRow(false, false);
      EXPECT_EQ(v<int64_t>(row.at(0)), static_cast<int64_t>(i + 1));
      EXPECT_EQ(v<int64_t>(row.at(1)), counts[i]);
    }
  }
}

static void check_decimal_product_cache(const std::string& targets,
                                        const std::vector<WideDecimalLayout>& layouts,
                                        bool with_count = false) {
  SCOPED_TRACE(targets);
  const auto product_columns = layouts.size();
  auto* qr = QR::get();
  const auto executor = qr->getExecutor();
  auto& holder = executor->getResultSetRecyclerHolder();
  ScopeGuard restore = [enabled = g_enable_data_recycler,
                        reuse = g_use_query_resultset_cache,
                        skip = g_allow_query_step_skipping,
                        automatic = g_allow_auto_resultset_caching,
                        pipeline = g_enable_result_reduction_pipeline] {
    g_enable_data_recycler = enabled;
    g_use_query_resultset_cache = reuse;
    g_allow_query_step_skipping = skip;
    g_allow_auto_resultset_caching = automatic;
    g_enable_result_reduction_pipeline = pipeline;
  };
  g_enable_data_recycler = g_use_query_resultset_cache = g_allow_query_step_skipping =
      true;
  g_enable_result_reduction_pipeline = true;
  g_allow_auto_resultset_caching = false;
  const auto co = CompilationOptions::defaults(ExecutorDeviceType::CPU);
  const auto run = [&](const std::string& sql, bool accepts_wide) {
    const auto session = qr->getSession();
    RelAlgExecutor ra(executor.get(),
                      qr->getRelAlgDag(sql),
                      *session,
                      QR::create_query_state(session, sql));
    auto eo = QR::defaultExecutionOptionsForRunSQL();
    eo.accepts_wide_decimal_result = accepts_wide;
    return ra.executeRelAlgQuery(co, eo, false, false, nullptr);
  };

  for (bool seed_wide : {false, true}) {
    SCOPED_TRACE(seed_wide);
    const std::string table = seed_wide ? "cache_wide_first" : "cache_scalar_first";
    run_ddl_statement("DROP TABLE IF EXISTS " + table + ";");
    run_ddl_statement("CREATE TABLE " + table +
                      " (g INT, a DECIMAL(18,6), b DECIMAL(18,6), c DECIMAL(8,2));");
    ScopeGuard drop = [&] { run_ddl_statement("DROP TABLE " + table + ";"); };
    qr->runSQL("INSERT INTO " + table + " VALUES (7,2,3,2);", ExecutorDeviceType::CPU);
    const std::string sql =
        "SELECT /*+ keep_result */ " + targets + " FROM " + table + ";";
    const auto check_layout = [&](const ResultSet& rows, bool wide) {
      ASSERT_EQ(product_columns + with_count, rows.getTargetInfos().size());
      for (size_t i = 0; i < product_columns; ++i) {
        ASSERT_EQ(wide ? layouts[i] : WideDecimalLayout::None,
                  rows.getTargetInfos()[i].wide_decimal_layout);
        ASSERT_TRUE(rows.getColType(i).is_decimal());
        EXPECT_EQ(12, rows.getColType(i).get_scale());
      }
      if (with_count) {
        EXPECT_EQ(WideDecimalLayout::None,
                  rows.getTargetInfos().back().wide_decimal_layout);
      }
    };
    auto seed_result = run(sql, seed_wide);
    auto seed = seed_result.getRows();
    ASSERT_NO_FATAL_FAILURE(
        check_layout(*seed, g_enable_scalable_decimal_ops && seed_wide));
    auto dag = qr->getRelAlgDag(sql);
    const auto& root = dag->getNodes().back();
    RaExecutionSequence cold(root.get(), executor.get(), false);
    ASSERT_NE(EMPTY_HASHED_PLAN_DAG_KEY, root->getQueryPlanDagHash());
    const auto key = QueryPlanDagExtractor::applyLimitClauseToCacheKey(
        root->getQueryPlanDagHash(), SortInfo());
    if (g_enable_scalable_decimal_ops) {
      ASSERT_FALSE(holder.hasCachedQueryResultSet(key));
      // Seed the genuine materialization; neither step skipping nor execution
      // may reuse its context-dependent layout in the other consumer.
      seed->setQueryPlanHash(key);
      seed->setTargetMetaInfo(seed_result.getTargetsMeta());
      seed->setInputTableKeys(ScanNodeTableKeyCollector::getScanNodeTableKey(root.get()));
      std::vector<std::shared_ptr<Analyzer::Expr>> exprs;
      holder.putQueryResultSetToCache(key,
                                      seed->getInputTableKeys(),
                                      seed,
                                      seed->getBufferSizeBytes(ExecutorDeviceType::CPU),
                                      exprs);
    }
    // With the feature off, keep_result must have populated the ordinary cache itself.
    ASSERT_TRUE(holder.hasCachedQueryResultSet(key));
    const auto metric = holder.getResultSetRecycler()->getCachedItemMetric(
        CacheItemType::QUERY_RESULTSET, DataRecyclerUtil::CPU_DEVICE_IDENTIFIER, key);
    ASSERT_TRUE(metric);
    const auto refs = metric->getRefCount();
    auto warm = qr->getRelAlgDag(sql);
    const auto& query_root = warm->getNodes().back();
    ASSERT_TRUE(query_root->getOutputMetainfo().empty());
    RaExecutionSequence probe(query_root.get(), executor.get(), false);
    EXPECT_EQ(g_enable_scalable_decimal_ops, query_root->getOutputMetainfo().empty());
    ASSERT_EQ(root->getQueryPlanDagHash(), query_root->getQueryPlanDagHash());
    const auto before_run = metric->getRefCount();
    auto actual = run(sql, !seed_wide).getRows();
    const bool actual_wide = g_enable_scalable_decimal_ops && !seed_wide;
    ASSERT_NO_FATAL_FAILURE(check_layout(*actual, actual_wide));
    if (g_enable_scalable_decimal_ops) {
      EXPECT_FALSE(actual->isCached());
      EXPECT_EQ(refs, metric->getRefCount());
    } else {
      EXPECT_GT(metric->getRefCount(), before_run);
    }
    ASSERT_EQ(1U, actual->rowCount());
    const auto row = actual->getNextRow(false, false);
    ASSERT_EQ(product_columns + with_count, row.size());
    for (size_t i = 0; i < product_columns; ++i) {
      if (!actual_wide) {
        EXPECT_EQ(INT64_C(6000000000000), v<int64_t>(row[i]));
      } else {
        const auto& value = boost::get<result_set::FinalizedDecimalTarget>(row[i]);
        ASSERT_TRUE(value.coefficient);
        EXPECT_EQ(12, value.scale);
        EXPECT_EQ(6000000000000ULL, value.coefficient->words[0]);
        EXPECT_EQ(0ULL, value.coefficient->words[1]);
      }
    }
    if (with_count) {
      EXPECT_EQ(1, v<int64_t>(row.back()));
    }

    const bool projection = targets == "a*b";
    if (!projection && targets != "MAX(a*b)") {
      continue;
    }
    const std::string ordinary = "SELECT /*+ keep_result */ " +
                                 std::string(projection ? "g*2" : "MIN(g*2),MAX(c*c)") +
                                 " FROM " + table + ";";
    const auto first = run(ordinary, false).getRows();
    const auto ordinary_key = first->getQueryPlanHash();
    ASSERT_TRUE(holder.hasCachedQueryResultSet(ordinary_key));
    const auto ordinary_metric = holder.getResultSetRecycler()->getCachedItemMetric(
        CacheItemType::QUERY_RESULTSET,
        DataRecyclerUtil::CPU_DEVICE_IDENTIFIER,
        ordinary_key);
    ASSERT_TRUE(ordinary_metric);
    const auto before = ordinary_metric->getRefCount();
    const auto hit = run(ordinary, true).getRows();
    EXPECT_GT(ordinary_metric->getRefCount(), before);
    const auto ordinary_row = hit->getNextRow(false, false);
    EXPECT_EQ(14, v<int64_t>(ordinary_row.at(0)));
    if (!projection) {
      EXPECT_EQ(WideDecimalLayout::None, hit->getTargetInfos()[1].wide_decimal_layout);
      EXPECT_EQ(40000, v<int64_t>(ordinary_row.at(1)));
    }
  }
}

TEST(DecimalProduct, CacheDoesNotSubstituteTerminalAndScalarLayouts) {
  check_decimal_product_cache("a*b", {WideDecimalLayout::Value128});
}

TEST(DecimalProduct, ExtremaCacheDoesNotSubstituteTerminalAndScalarLayouts) {
  check_decimal_product_cache("MIN(a*b)", {WideDecimalLayout::Min256});
  check_decimal_product_cache("MAX(a*b)", {WideDecimalLayout::Max256});
  check_decimal_product_cache("MIN(a*b),MAX(a*b),COUNT(*)",
                              {WideDecimalLayout::Min256, WideDecimalLayout::Max256},
                              true);
}

TEST(CpuSubtaskGroupBy, ReusesArenaSlotContextsAcrossQueries) {
  const auto original_pipeline_state = g_enable_result_reduction_pipeline;
  const auto original_subtask_state = g_enable_cpu_sub_tasks;
  const auto original_subtask_size = g_cpu_sub_task_size;
  ScopeGuard restore_globals = [=] {
    g_enable_result_reduction_pipeline = original_pipeline_state;
    g_enable_cpu_sub_tasks = original_subtask_state;
    g_cpu_sub_task_size = original_subtask_size;
  };

  constexpr auto table_name = "cpu_subtask_groupby_contexts";
  run_ddl_statement("DROP TABLE IF EXISTS cpu_subtask_groupby_contexts;");
  ScopeGuard drop_table = [] {
    run_ddl_statement("DROP TABLE IF EXISTS cpu_subtask_groupby_contexts;");
  };
  run_ddl_statement(
      "CREATE TABLE cpu_subtask_groupby_contexts "
      "(slot_key INTEGER, bucket INTEGER, metric_value BIGINT) "
      "WITH (FRAGMENT_SIZE=64);");

  std::ostringstream insert;
  insert << "INSERT INTO " << table_name << " VALUES ";
  constexpr size_t row_count = 256;
  for (size_t row_idx = 0; row_idx < row_count; ++row_idx) {
    if (row_idx) {
      insert << ',';
    }
    const auto slot_key = row_idx + 1 == row_count ? size_t(500000) : row_idx;
    insert << '(' << slot_key << ',' << row_idx % 4 << ',' << row_idx + 1 << ')';
  }
  insert << ';';
  QR::get()->runSQL(insert.str(), ExecutorDeviceType::CPU);

  g_enable_result_reduction_pipeline = true;
  g_enable_cpu_sub_tasks = true;
  g_cpu_sub_task_size = 1;

  const auto wide_result = QR::get()->runSQL(
      "SELECT slot_key, SUM(metric_value) FROM cpu_subtask_groupby_contexts "
      "GROUP BY slot_key;",
      ExecutorDeviceType::CPU);
  ASSERT_NE(wide_result, nullptr);
  ASSERT_EQ(row_count, wide_result->rowCount());

  const std::array<int64_t, 4> expected_sums{8128, 8192, 8256, 8320};
  for (size_t iteration = 0; iteration < 3; ++iteration) {
    const auto result = QR::get()->runSQL(
        "SELECT bucket, SUM(metric_value), COUNT(*) "
        "FROM cpu_subtask_groupby_contexts "
        "GROUP BY bucket ORDER BY bucket;",
        ExecutorDeviceType::CPU);
    ASSERT_NE(result, nullptr);
    ASSERT_EQ(expected_sums.size(), result->rowCount());
    for (size_t bucket = 0; bucket < expected_sums.size(); ++bucket) {
      const auto row = result->getNextRow(false, false);
      ASSERT_EQ(size_t(3), row.size());
      EXPECT_EQ(static_cast<int64_t>(bucket), v<int64_t>(row[0]));
      EXPECT_EQ(expected_sums[bucket], v<int64_t>(row[1]));
      EXPECT_EQ(int64_t(64), v<int64_t>(row[2]));
    }
  }
}

class BigCardinalityThresholdTest : public ::testing::Test {
 protected:
  void SetUp() override {
    g_enable_watchdog = true;
    auto const max_num_elem_for_bucketized_range = g_big_group_threshold + 1;

    run_ddl_statement("DROP TABLE IF EXISTS big_cardinality;");
    run_ddl_statement("CREATE TABLE big_cardinality (fl text,ar text, dep text);");

    // write some data to a file
    boost::filesystem::path filename =
        boost::filesystem::temp_directory_path() / boost::filesystem::unique_path();

    filename.replace_extension(boost::filesystem::path{".csv"});

    std::fstream f(filename.native(), std::ios::binary | std::ios::out | std::ios::trunc);
    CHECK(f.is_open()) << filename.string();

    // add enough groups to trigger the watchdog exception if we use a poor estimate
    for (size_t i = 0; i < max_num_elem_for_bucketized_range; i++) {
      f << i << ", " << i + 1 << ", " << i + 2 << std::endl;
    }
    f.close();

    run_ddl_statement("COPY big_cardinality FROM '" + filename.string() +
                      "' WITH (header='false');");
  }

  void TearDown() override {
    g_enable_watchdog = false;
    run_ddl_statement("DROP TABLE IF EXISTS big_cardinality;");
  }

  size_t initial_g_watchdog_baseline_max_groups{0};
};

TEST_F(BigCardinalityThresholdTest, EmptyFilters) {
  for (auto dt : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    SKIP_NO_GPU();

    auto result = QR::get()->runSQL(
        R"(SELECT fl,ar,dep FROM big_cardinality WHERE fl = 'a' GROUP BY fl,ar,dep;)",
        dt);
    EXPECT_EQ(result->rowCount(), size_t(0));
  }
}

// A set-based COUNT(DISTINCT) (here over a DOUBLE, which has no value range) allocates
// one heap-allocated set per group-by entry while each kernel initializes its output
// buffer. That heap is not part of the output buffer, so the Executor Resource Manager
// has to budget it separately; otherwise it admits queries whose real host memory use is
// a multiple of what it grants and nothing bounds it.
class CountDistinctSetMemoryTest : public ::testing::Test {
 protected:
  static constexpr size_t kNumGroups = 200000;

  // Derived from the query shape, 200000 groups with one perfect-hash entry each (the
  // sizes can be read from Execute.cpp's VLOG(1) of the per-kernel request):
  //  - output buffer: about 16 bytes per entry, 3.2 MB
  //  - set heap: kCountDistinctSetHeapBytesPerEntry (80 bytes) per entry, 16 MB
  // So the buffer alone needs 3.2 MB and buffer plus sets 19.2 MB. 9 MB admits the first
  // but not the second, with about 2x margin on both sides; 256 MB is far above both.
  static constexpr size_t kLimitBetweenBufferAndSets = 9 * 1000 * 1000;
  static constexpr size_t kLimitAboveBoth = 256 * 1000 * 1000;

  void SetUp() override {
    resource_mgr_ = Executor::executor_resource_mgr_;
    if (!resource_mgr_) {
      GTEST_SKIP() << "ExecutorResourceMgr is disabled";
    }
    original_cpu_result_mem_ =
        resource_mgr_
            ->get_resource_info(
                ExecutorResourceMgr_Namespace::ResourceType::CPU_RESULT_MEM)
            .second;

    for (size_t i = 0; i < kNumGroups; ++i) {
      csv_ << i << ", " << i << ".5\n";  // every group has one distinct value
    }
    csv_.close();
    createTable();
  }

  // (Re)creates count_distinct_set_mem from csv_. A fragment_size of 0 keeps the default.
  void createTable(const size_t fragment_size = 0) {
    run_ddl_statement("DROP TABLE IF EXISTS count_distinct_set_mem;");
    run_ddl_statement(
        "CREATE TABLE count_distinct_set_mem (k INT, d DOUBLE)" +
        (fragment_size ? " WITH (fragment_size = " + std::to_string(fragment_size) + ")"
                       : std::string()) +
        ";");
    run_ddl_statement("COPY count_distinct_set_mem FROM '" + csv_.path() +
                      "' WITH (header='false');");
  }

  void TearDown() override {
    if (resource_mgr_) {
      setCpuResultMemLimit(original_cpu_result_mem_);
    }
    run_ddl_statement("DROP TABLE IF EXISTS count_distinct_set_mem;");
  }

  void setCpuResultMemLimit(const size_t bytes) {
    resource_mgr_->set_resource(
        ExecutorResourceMgr_Namespace::ResourceType::CPU_RESULT_MEM, bytes);
  }

  // Builds SELECT COUNT(*), SUM(c) over `SELECT k, <agg> AS c ... GROUP BY k`: the number
  // of groups and the sum of the per-group aggregate. SUM(c) keeps the aggregate in the
  // plan (the planner drops one that nothing reads) and, for COUNT(DISTINCT), checks the
  // values. c must be an integer because run() reads int64 values.
  static std::string groupByQuery(const std::string& agg) {
    return "SELECT COUNT(*), SUM(c) FROM (SELECT k, " + agg +
           " AS c FROM count_distinct_set_mem GROUP BY k) x;";
  }

  // Runs on CPU: a set-based COUNT(DISTINCT) cannot run on GPU and is retried there
  // anyway.
  static std::vector<int64_t> run(const std::string& sql) {
    const auto rows = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
    CHECK_EQ(size_t(1), rows->rowCount());
    const auto row = rows->getNextRow(false, false);
    std::vector<int64_t> values;
    for (const auto& value : row) {
      values.push_back(v<int64_t>(value));
    }
    return values;
  }

  decltype(Executor::executor_resource_mgr_) resource_mgr_;
  size_t original_cpu_result_mem_{0};
  TestHelpers::TempFile csv_;  // removed when the fixture is destroyed
};

// The output buffer alone fits the limit, buffer plus per-group sets does not: the query
// must be rejected up front rather than admitted and left to exhaust host memory.
TEST_F(CountDistinctSetMemoryTest, RejectedWhenSetHeapExceedsLimit) {
  setCpuResultMemLimit(kLimitBetweenBufferAndSets);

  // Same group-by without a set-based aggregate needs only the output buffer.
  const auto control = run(groupByQuery("MAX(k)"));
  ASSERT_EQ(control.size(), size_t(2));
  EXPECT_EQ(control[0], static_cast<int64_t>(kNumGroups));

  try {
    run(groupByQuery("COUNT(DISTINCT d)"));
    FAIL() << "Expected the query to be rejected for needing too much CPU result memory";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("CPU result memory"), std::string::npos)
        << e.what();
    // The resource manager only reports sizes; the executor adds what the user can act
    // on.
    EXPECT_NE(std::string(e.what()).find("set-based COUNT(DISTINCT)"), std::string::npos)
        << e.what();
  }
}

TEST_F(CountDistinctSetMemoryTest, RunsWhenWithinLimit) {
  setCpuResultMemLimit(kLimitAboveBoth);
  const auto result = run(groupByQuery("COUNT(DISTINCT d)"));
  ASSERT_EQ(result.size(), size_t(2));
  EXPECT_EQ(result[0], static_cast<int64_t>(kNumGroups));
  EXPECT_EQ(result[1], static_cast<int64_t>(kNumGroups));  // one distinct d per group
}

// With several fragments the step requests several CPU slots, so the ERM first tries to
// shrink the slot count. One slot's buffer plus sets still exceeds the limit, so the
// query must be rejected with the message that explains why fewer slots cannot help.
TEST_F(CountDistinctSetMemoryTest, RejectedWhenOneSlotExceedsLimit) {
  // Four fragments of 50000 rows, so the step requests several CPU slots.
  createTable(/*fragment_size=*/50000);
  setCpuResultMemLimit(kLimitBetweenBufferAndSets);

  try {
    run(groupByQuery("COUNT(DISTINCT d)"));
    FAIL() << "Expected the query to be rejected for needing too much CPU result memory";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("even a single CPU slot needs"),
              std::string::npos)
        << e.what();
    EXPECT_NE(std::string(e.what()).find("set-based COUNT(DISTINCT)"), std::string::npos)
        << e.what();
  }
}

namespace {

RelAlgExecutionUnit makeSyntheticGroupByUnit(const int32_t db_id,
                                             const int32_t table_id) {
  std::list<std::shared_ptr<Analyzer::Expr>> groupby_exprs;
  groupby_exprs.emplace_back();
  groupby_exprs.emplace_back();
  return RelAlgExecutionUnit{{InputDescriptor(db_id, table_id, 0)},
                             {},
                             {},
                             {},
                             {},
                             groupby_exprs,
                             {},
                             nullptr,
                             SortInfo(),
                             0};
}

RelAlgExecutionUnit makeSyntheticJoinGroupByUnit(const int32_t outer_db_id,
                                                 const int32_t outer_table_id,
                                                 const int32_t inner_db_id,
                                                 const int32_t inner_table_id,
                                                 const bool group_by_outer) {
  const auto group_db_id = group_by_outer ? outer_db_id : inner_db_id;
  const auto group_table_id = group_by_outer ? outer_table_id : inner_table_id;
  const auto rte_idx = group_by_outer ? 0 : 1;
  std::list<std::shared_ptr<Analyzer::Expr>> groupby_exprs;
  groupby_exprs.emplace_back(
      makeExpr<Analyzer::ColumnVar>(SQLTypeInfo(kBIGINT, false),
                                    shared::ColumnKey{group_db_id, group_table_id, 1},
                                    rte_idx));
  return RelAlgExecutionUnit{{InputDescriptor(outer_db_id, outer_table_id, 0),
                              InputDescriptor(inner_db_id, inner_table_id, 1)},
                             {},
                             {},
                             {},
                             {},
                             groupby_exprs,
                             {},
                             nullptr,
                             SortInfo(),
                             0};
}

TEST(SlabLimitedSpeculativeGroupByBound, CapsOnlyOversizedProvenBounds) {
  auto executor = QR::get()->getExecutor().get();
  ASSERT_NE(executor, nullptr);
  if (executor->maxGpuSlabSize() == 0) {
    GTEST_SKIP() << "GPU slab sizing is unavailable";
  }

  const auto exe_unit = makeSyntheticGroupByUnit(/*db_id=*/1, /*table_id=*/1);
  EXPECT_EQ(std::nullopt,
            fragment_dispatch::slab_limited_speculative_groupby_entry_guess(
                exe_unit, executor, /*proven_upper_bound=*/1));

  const auto oversized_upper_bound = executor->maxGpuSlabSize();
  const auto speculative_bound =
      fragment_dispatch::slab_limited_speculative_groupby_entry_guess(
          exe_unit, executor, oversized_upper_bound);
  ASSERT_TRUE(speculative_bound.has_value());
  EXPECT_GT(*speculative_bound, size_t(0));
  EXPECT_LT(*speculative_bound, oversized_upper_bound);
  EXPECT_EQ(std::nullopt,
            fragment_dispatch::slab_limited_speculative_groupby_entry_guess(
                exe_unit, executor, *speculative_bound));
}

RelAlgExecutionUnit makeSyntheticNonAmplifyingJoinGroupByUnit(
    const shared::TableKey& outer_table_key,
    const int32_t outer_join_column_id,
    const shared::TableKey& inner_table_key,
    const int32_t inner_join_column_id,
    const int32_t inner_to_temporary_join_column_id,
    const int32_t inner_group_column_id,
    const shared::TableKey& temporary_table_key,
    const RelAlgNode* temporary_source) {
  const auto bigint_type = SQLTypeInfo(kBIGINT, false);
  auto outer_join_column = makeExpr<Analyzer::ColumnVar>(
      bigint_type,
      shared::ColumnKey{
          outer_table_key.db_id, outer_table_key.table_id, outer_join_column_id},
      0);
  auto inner_join_column = makeExpr<Analyzer::ColumnVar>(
      bigint_type,
      shared::ColumnKey{
          inner_table_key.db_id, inner_table_key.table_id, inner_join_column_id},
      1);
  auto temporary_join_column = makeExpr<Analyzer::ColumnVar>(
      bigint_type,
      shared::ColumnKey{temporary_table_key.db_id, temporary_table_key.table_id, 0},
      2);
  auto inner_to_temporary_join_column =
      makeExpr<Analyzer::ColumnVar>(bigint_type,
                                    shared::ColumnKey{inner_table_key.db_id,
                                                      inner_table_key.table_id,
                                                      inner_to_temporary_join_column_id},
                                    1);
  JoinQualsPerNestingLevel join_quals{
      JoinCondition{{makeExpr<Analyzer::BinOper>(SQLTypeInfo(kBOOLEAN, false),
                                                 false,
                                                 kEQ,
                                                 kONE,
                                                 outer_join_column,
                                                 inner_join_column)},
                    JoinType::INNER},
      JoinCondition{{makeExpr<Analyzer::BinOper>(SQLTypeInfo(kBOOLEAN, false),
                                                 false,
                                                 kEQ,
                                                 kONE,
                                                 inner_to_temporary_join_column,
                                                 temporary_join_column)},
                    JoinType::INNER}};

  std::list<std::shared_ptr<Analyzer::Expr>> groupby_exprs;
  groupby_exprs.emplace_back(outer_join_column);
  groupby_exprs.emplace_back(makeExpr<Analyzer::ColumnVar>(
      bigint_type,
      shared::ColumnKey{
          inner_table_key.db_id, inner_table_key.table_id, inner_group_column_id},
      1));
  RelAlgExecutionUnit exe_unit{
      {InputDescriptor(outer_table_key.db_id, outer_table_key.table_id, 0),
       InputDescriptor(inner_table_key.db_id, inner_table_key.table_id, 1),
       InputDescriptor(temporary_table_key.db_id, temporary_table_key.table_id, 2)},
      {},
      {},
      {},
      join_quals,
      groupby_exprs,
      {},
      nullptr,
      SortInfo(),
      0};
  exe_unit.table_id_to_node_map[temporary_table_key] = temporary_source;
  return exe_unit;
}

RelAlgExecutionUnit makeSyntheticUniqueTemporaryJoinGroupByUnit(
    const shared::TableKey& outer_table_key,
    const int32_t outer_join_column_id,
    const shared::TableKey& temporary_table_key,
    const RelAlgNode* temporary_source) {
  const auto bigint_type = SQLTypeInfo(kBIGINT, false);
  auto outer_join_column = makeExpr<Analyzer::ColumnVar>(
      bigint_type,
      shared::ColumnKey{
          outer_table_key.db_id, outer_table_key.table_id, outer_join_column_id},
      0);
  auto temporary_join_column = makeExpr<Analyzer::ColumnVar>(
      bigint_type,
      shared::ColumnKey{temporary_table_key.db_id, temporary_table_key.table_id, 0},
      1);
  JoinQualsPerNestingLevel join_quals{
      JoinCondition{{makeExpr<Analyzer::BinOper>(SQLTypeInfo(kBOOLEAN, false),
                                                 false,
                                                 kEQ,
                                                 kONE,
                                                 outer_join_column,
                                                 temporary_join_column)},
                    JoinType::INNER}};
  std::list<std::shared_ptr<Analyzer::Expr>> groupby_exprs{outer_join_column};
  RelAlgExecutionUnit exe_unit{
      {InputDescriptor(outer_table_key.db_id, outer_table_key.table_id, 0),
       InputDescriptor(temporary_table_key.db_id, temporary_table_key.table_id, 1)},
      {},
      {},
      {},
      join_quals,
      groupby_exprs,
      {},
      nullptr,
      SortInfo(),
      0};
  exe_unit.table_id_to_node_map[temporary_table_key] = temporary_source;
  return exe_unit;
}

RelAlgExecutionUnit makeSyntheticCompositeTemporaryJoinGroupByUnit(
    const shared::TableKey& outer_table_key,
    const std::vector<int32_t>& outer_group_column_ids,
    const shared::TableKey& temporary_table_key,
    const std::vector<int32_t>& temporary_join_column_ids,
    const RelAlgNode* temporary_source,
    const bool reverse_join_operands = false) {
  CHECK(!outer_group_column_ids.empty());
  CHECK(!temporary_join_column_ids.empty());
  CHECK_LE(temporary_join_column_ids.size(), outer_group_column_ids.size());
  const auto bigint_type = SQLTypeInfo(kBIGINT, false);
  std::vector<std::shared_ptr<Analyzer::Expr>> outer_columns;
  outer_columns.reserve(outer_group_column_ids.size());
  std::list<std::shared_ptr<Analyzer::Expr>> groupby_exprs;
  for (const auto column_id : outer_group_column_ids) {
    auto column = makeExpr<Analyzer::ColumnVar>(
        bigint_type,
        shared::ColumnKey{outer_table_key.db_id, outer_table_key.table_id, column_id},
        0);
    outer_columns.push_back(column);
    groupby_exprs.emplace_back(std::move(column));
  }

  std::vector<std::shared_ptr<Analyzer::Expr>> temporary_columns;
  temporary_columns.reserve(temporary_join_column_ids.size());
  for (const auto column_id : temporary_join_column_ids) {
    temporary_columns.emplace_back(makeExpr<Analyzer::ColumnVar>(
        bigint_type,
        shared::ColumnKey{
            temporary_table_key.db_id, temporary_table_key.table_id, column_id},
        1));
  }
  outer_columns.resize(temporary_join_column_ids.size());
  std::shared_ptr<Analyzer::Expr> outer_join_operand =
      outer_columns.size() == size_t(1)
          ? outer_columns.front()
          : makeExpr<Analyzer::ExpressionTuple>(outer_columns);
  std::shared_ptr<Analyzer::Expr> temporary_join_operand =
      temporary_columns.size() == size_t(1)
          ? temporary_columns.front()
          : makeExpr<Analyzer::ExpressionTuple>(temporary_columns);
  if (reverse_join_operands) {
    std::swap(outer_join_operand, temporary_join_operand);
  }
  JoinQualsPerNestingLevel join_quals{
      JoinCondition{{makeExpr<Analyzer::BinOper>(SQLTypeInfo(kBOOLEAN, false),
                                                 false,
                                                 kEQ,
                                                 kONE,
                                                 outer_join_operand,
                                                 temporary_join_operand)},
                    JoinType::INNER}};
  RelAlgExecutionUnit exe_unit{
      {InputDescriptor(outer_table_key.db_id, outer_table_key.table_id, 0),
       InputDescriptor(temporary_table_key.db_id, temporary_table_key.table_id, 1)},
      {},
      {},
      {},
      join_quals,
      groupby_exprs,
      {},
      nullptr,
      SortInfo(),
      0};
  exe_unit.table_id_to_node_map[temporary_table_key] = temporary_source;
  return exe_unit;
}

RelAlgExecutionUnit makeSyntheticProjectionUnit(const int32_t db_id,
                                                const int32_t table_id) {
  return RelAlgExecutionUnit{{InputDescriptor(db_id, table_id, 0)},
                             {},
                             {},
                             {},
                             {},
                             {},
                             {},
                             nullptr,
                             SortInfo(),
                             0};
}

InputTableInfo makeFragmentedTableInfo(const int32_t db_id,
                                       const int32_t table_id,
                                       const size_t fragment_count,
                                       const size_t row_count) {
  CHECK_GT(fragment_count, size_t(0));
  Fragmenter_Namespace::TableInfo table_info;
  table_info.setPhysicalNumTuples(row_count);
  const auto rows_per_fragment = row_count / fragment_count;
  const auto remainder = row_count % fragment_count;
  for (size_t fragment_idx = 0; fragment_idx < fragment_count; ++fragment_idx) {
    Fragmenter_Namespace::FragmentInfo fragment_info;
    fragment_info.fragmentId = static_cast<int>(fragment_idx);
    const auto fragment_rows = rows_per_fragment + (fragment_idx < remainder ? 1 : 0);
    fragment_info.setPhysicalNumTuples(fragment_rows);
    table_info.fragments.push_back(fragment_info);
  }
  return {{db_id, table_id}, table_info};
}

InputTableInfo makeGpuDistributedFragmentedTableInfo(
    const int32_t db_id,
    const int32_t table_id,
    const std::vector<std::pair<int, size_t>>& device_rows) {
  Fragmenter_Namespace::TableInfo table_info;
  size_t total_rows = 0;
  for (size_t fragment_idx = 0; fragment_idx < device_rows.size(); ++fragment_idx) {
    const auto [device_id, row_count] = device_rows[fragment_idx];
    Fragmenter_Namespace::FragmentInfo fragment_info;
    fragment_info.fragmentId = static_cast<int>(fragment_idx);
    fragment_info.deviceIds = {/*disk=*/0, /*cpu=*/0, /*gpu=*/device_id};
    fragment_info.setPhysicalNumTuples(row_count);
    table_info.fragments.push_back(fragment_info);
    total_rows += row_count;
  }
  table_info.setPhysicalNumTuples(total_rows);
  return {{db_id, table_id}, table_info};
}

}  // namespace

class FragmentInputMemory : public ::testing::Test, protected QueryFragmentDescriptor {
 protected:
  FragmentInputMemory()
      : QueryFragmentDescriptor(RelAlgExecutionUnit{},
                                {},
                                {Buffer_Namespace::MemoryInfo{8, 4, 0, false, {}}},
                                1.0,
                                {}) {}
  void TearDown() override { g_enable_result_reduction_pipeline = saved_pipeline_; }
  void check(size_t rows, size_t row_bytes, bool multifrag = false) {
    Fragmenter_Namespace::FragmentInfo fragment;
    fragment.setPhysicalNumTuples(rows);
    checkDeviceMemoryUsage(
        fragment, 0, row_bytes, heavyai::QueryDescriptionType::Projection, multifrag);
  }

 private:
  const bool saved_pipeline_ = g_enable_result_reduction_pipeline;
};

TEST_F(FragmentInputMemory, DefaultReportsFullAccumulatedRequest) {
  g_enable_result_reduction_pipeline = false;
  LogCapture log;
  EXPECT_NO_THROW(check(4, 8));  // Exactly the device limit.
  EXPECT_THROW(check(1, 8), QueryMustRunOnCpu);
  EXPECT_TRUE(
      log.contains("Not enough memory on device 0 for input chunks totaling 40 "
                   "bytes (available device memory: 32 bytes)"));
}

TEST_F(FragmentInputMemory, DefaultRejectsByteOverflow) {
  g_enable_result_reduction_pipeline = false;
  LogCapture log;
  EXPECT_THROW(check(std::numeric_limits<size_t>::max() / 8 + 1, 8), QueryMustRunOnCpu);
  EXPECT_TRUE(log.contains("Input byte count on device 0 exceeds size_t"));
}

TEST_F(FragmentInputMemory, DefaultRejectsTupleOverflow) {
  g_enable_result_reduction_pipeline = false;
  LogCapture log;
  EXPECT_NO_THROW(check(std::numeric_limits<size_t>::max(), 0));
  EXPECT_THROW(check(1, 1), QueryMustRunOnCpu);
  EXPECT_TRUE(log.contains("Input tuple count on device 0 exceeds size_t"));
}

TEST_F(FragmentInputMemory, PipelineUsesTheSelectedDispatchScope) {
  g_enable_result_reduction_pipeline = true;
  EXPECT_NO_THROW(check(4, 8));
  EXPECT_NO_THROW(check(4, 8));  // Separate launches each fit.
  EXPECT_NO_THROW(check(4, 8, true));
  try {
    check(1, 8, true);
    FAIL() << "Expected a multifragment GPU memory error";
  } catch (const QueryExecutionError& e) {
    EXPECT_TRUE(e.hasErrorCode(ErrorCode::OUT_OF_GPU_MEM));
    EXPECT_TRUE(e.wasMultifragKernelLaunch());
  }
}

TEST(KernelPerFragmentGroupByDispatch, KeepsSmallFragmentedTempGroupByMultifrag) {
  if (skip_tests(ExecutorDeviceType::GPU)) {
    GTEST_SKIP() << "GPU not available";
  }
  auto executor = QR::get()->getExecutor().get();
  ASSERT_NE(executor, nullptr);
  ASSERT_GT(executor->maxGpuSlabSize(), size_t(0));
  // Earlier tests in this binary install a one-device selection mock on the shared
  // unitary executor. This heuristic check should use the default available GPU set.
  executor->clearDevicesToUse();

  const auto q18_temp_unit = makeSyntheticGroupByUnit(/*db_id=*/0, /*table_id=*/-17);
  const std::vector<InputTableInfo> q18_temp_table_infos{
      makeFragmentedTableInfo(/*db_id=*/0,
                              /*table_id=*/-17,
                              /*fragment_count=*/376,
                              /*row_count=*/63707)};

  // Q18 regressed when this small fragmented temporary result was split into hundreds
  // of per-fragment kernels. It should stay as one multifragment GPU group-by.
  EXPECT_FALSE(fragment_dispatch::should_prefer_kernel_per_fragment_groupby(
      q18_temp_unit,
      q18_temp_table_infos,
      /*max_groups_buffer_entry_guess=*/63707,
      executor));

  const auto large_table_unit = makeSyntheticGroupByUnit(/*db_id=*/1, /*table_id=*/1);
  constexpr size_t row_width = 2 * sizeof(int64_t);
  ASSERT_GE(executor->maxGpuSlabSize(), row_width * size_t(16));
  // Model a global result buffer at the slab limit while keeping each of the 16
  // fragment buffers small enough to fit. This remains a KPF candidate on a single
  // GPU, where the per-device batch upper bound otherwise covers the whole table.
  const auto large_group_count = executor->maxGpuSlabSize() / row_width;
  const std::vector<InputTableInfo> large_table_infos{
      makeFragmentedTableInfo(/*db_id=*/1,
                              /*table_id=*/1,
                              /*fragment_count=*/16,
                              /*row_count=*/large_group_count)};

  // The Q18 guard must not disable the existing large-table KPF path.
  EXPECT_TRUE(fragment_dispatch::should_prefer_kernel_per_fragment_groupby(
      large_table_unit, large_table_infos, large_group_count, executor));

  executor->clearDevicesToUse();
  executor->mockDeviceIdSelectionLogicToOnlyUseSingleDevice();

  const auto outer_key_join_unit = makeSyntheticJoinGroupByUnit(
      /*outer_db_id=*/2,
      /*outer_table_id=*/2,
      /*inner_db_id=*/2,
      /*inner_table_id=*/-2,
      /*group_by_outer=*/true);
  const std::vector<InputTableInfo> join_table_infos{
      makeFragmentedTableInfo(/*db_id=*/2,
                              /*table_id=*/2,
                              /*fragment_count=*/16,
                              /*row_count=*/large_group_count),
      makeFragmentedTableInfo(/*db_id=*/2,
                              /*table_id=*/-2,
                              /*fragment_count=*/1,
                              /*row_count=*/1024)};

  // A grouped join whose keys depend only on the fragmented outer input can bound each
  // kernel's group buffer by the outer fragment. With one selected GPU, this avoids one
  // oversized multifragment kernel while preserving the normal multifrag path elsewhere.
  EXPECT_TRUE(fragment_dispatch::should_prefer_kernel_per_fragment_groupby(
      outer_key_join_unit, join_table_infos, large_group_count, executor));
  EXPECT_TRUE(fragment_dispatch::should_prefer_kernel_per_fragment_groupby(
      outer_key_join_unit,
      join_table_infos,
      /*max_groups_buffer_entry_guess=*/1,
      executor));

  AggregatedColRange dense_range_cache;
  dense_range_cache.setColRange(
      PhysicalInput{/*col_id=*/1, /*table_id=*/2, /*db_id=*/2},
      ExpressionRange::makeIntRange(/*min=*/0, /*max=*/1023, /*bucket=*/0, false));
  executor->setColRangeCache(dense_range_cache);
  ScopeGuard clear_dense_range_cache = [executor] {
    executor->setColRangeCache(AggregatedColRange{});
  };

  // A bounded dense key range that fits one global GPU buffer should remain a
  // multifragment launch even when the aggregate also consumes a temporary join input.
  EXPECT_FALSE(fragment_dispatch::should_prefer_kernel_per_fragment_groupby(
      outer_key_join_unit, join_table_infos, large_group_count, executor));

  const auto inner_key_join_unit = makeSyntheticJoinGroupByUnit(
      /*outer_db_id=*/2,
      /*outer_table_id=*/2,
      /*inner_db_id=*/2,
      /*inner_table_id=*/-2,
      /*group_by_outer=*/false);
  EXPECT_FALSE(fragment_dispatch::should_prefer_kernel_per_fragment_groupby(
      inner_key_join_unit, join_table_infos, large_group_count, executor));

  executor->clearDevicesToUse();
}

class NonAmplifyingJoinGroupByDispatch : public ::testing::Test {
 protected:
  void SetUp() override {
    dropTables();
    run_ddl_statement(
        "CREATE TABLE kpf_outer(k BIGINT NOT NULL, customer_key BIGINT NOT NULL) "
        "WITH (fragment_size=2);");
    run_ddl_statement(
        "CREATE TABLE kpf_orders("
        "order_key BIGINT NOT NULL, customer_key BIGINT NOT NULL, attr BIGINT, "
        "CONSTRAINT kpf_orders_pk PRIMARY KEY(order_key));");
    run_ddl_statement(
        "CREATE TABLE kpf_customer("
        "customer_key BIGINT NOT NULL, "
        "CONSTRAINT kpf_customer_pk PRIMARY KEY(customer_key));");
    QR::get()->runSQL(
        "INSERT INTO kpf_outer VALUES "
        "(1, 10), (2, 20), (3, 30), (4, 40), (5, 50), (6, 60);",
        ExecutorDeviceType::CPU);
    QR::get()->runSQL(
        "INSERT INTO kpf_orders VALUES "
        "(1, 10, 101), (2, 20, 102), (3, 30, 103), "
        "(4, 40, 104), (5, 50, 105), (6, 60, 106);",
        ExecutorDeviceType::CPU);
    QR::get()->runSQL(
        "INSERT INTO kpf_customer VALUES "
        "(10), (20), (30), (40), (50), (60);",
        ExecutorDeviceType::CPU);
  }

  void TearDown() override { dropTables(); }

  static void dropTables() {
    run_ddl_statement("DROP TABLE IF EXISTS kpf_outer;");
    run_ddl_statement("DROP TABLE IF EXISTS kpf_orders;");
    run_ddl_statement("DROP TABLE IF EXISTS kpf_customer;");
  }
};

TEST_F(NonAmplifyingJoinGroupByDispatch, UsesOuterFragmentBoundForUniqueInnerInputs) {
  if (skip_tests(ExecutorDeviceType::GPU)) {
    GTEST_SKIP() << "GPU not available";
  }
  auto executor = QR::get()->getExecutor().get();
  auto catalog = QR::get()->getCatalog();
  ASSERT_NE(executor, nullptr);
  ASSERT_NE(catalog, nullptr);
  executor->clearDevicesToUse();

  const auto outer_td = catalog->getMetadataForTable("kpf_outer");
  const auto orders_td = catalog->getMetadataForTable("kpf_orders");
  const auto customer_td = catalog->getMetadataForTable("kpf_customer");
  ASSERT_NE(outer_td, nullptr);
  ASSERT_NE(orders_td, nullptr);
  ASSERT_NE(customer_td, nullptr);
  const auto outer_key_cd = catalog->getMetadataForColumn(outer_td->tableId, "k");
  const auto orders_key_cd =
      catalog->getMetadataForColumn(orders_td->tableId, "order_key");
  const auto orders_customer_cd =
      catalog->getMetadataForColumn(orders_td->tableId, "customer_key");
  const auto orders_attr_cd = catalog->getMetadataForColumn(orders_td->tableId, "attr");
  ASSERT_NE(outer_key_cd, nullptr);
  ASSERT_NE(orders_key_cd, nullptr);
  ASSERT_NE(orders_customer_cd, nullptr);
  ASSERT_NE(orders_attr_cd, nullptr);

  const auto customer_scan = std::make_shared<RelScan>(
      customer_td, std::vector<std::string>{"customer_key"}, *catalog);
  std::vector<std::unique_ptr<const RexScalar>> customer_projection_exprs;
  customer_projection_exprs.emplace_back(
      std::make_unique<RexInput>(customer_scan.get(), 0));
  const auto customer_project = std::make_shared<RelProject>(
      customer_projection_exprs, std::vector<std::string>{"customer_key"}, customer_scan);

  const auto db_id = catalog->getDatabaseId();
  const shared::TableKey outer_table_key{db_id, outer_td->tableId};
  const shared::TableKey orders_table_key{db_id, orders_td->tableId};
  const shared::TableKey temporary_customer_key{0, -17001};
  const auto exe_unit =
      makeSyntheticNonAmplifyingJoinGroupByUnit(outer_table_key,
                                                outer_key_cd->columnId,
                                                orders_table_key,
                                                orders_key_cd->columnId,
                                                orders_customer_cd->columnId,
                                                orders_attr_cd->columnId,
                                                temporary_customer_key,
                                                customer_project.get());

  constexpr size_t fragment_count = 16;
  constexpr size_t outer_row_count = 16 * 1024 * 1024;
  const std::vector<InputTableInfo> table_infos{
      makeFragmentedTableInfo(db_id, outer_td->tableId, fragment_count, outer_row_count),
      makeFragmentedTableInfo(db_id, orders_td->tableId, 1, 1024 * 1024),
      makeFragmentedTableInfo(0, temporary_customer_key.table_id, 1, 1024)};

  const auto previous_constraint_trust = g_trust_unenforced_table_constraints;
  ScopeGuard restore_constraint_trust = [&] {
    g_trust_unenforced_table_constraints = previous_constraint_trust;
  };
  g_trust_unenforced_table_constraints = false;
  EXPECT_EQ(std::nullopt,
            fragment_dispatch::non_amplifying_join_groupby_initial_guess(exe_unit,
                                                                         table_infos));

  g_trust_unenforced_table_constraints = true;
  EXPECT_EQ(std::optional<size_t>(outer_row_count / fragment_count),
            fragment_dispatch::non_amplifying_join_groupby_initial_guess(exe_unit,
                                                                         table_infos));
}

TEST_F(NonAmplifyingJoinGroupByDispatch,
       UsesProjectedTrustedPrimaryKeyForTemporaryJoinBound) {
  auto catalog = QR::get()->getCatalog();
  ASSERT_NE(catalog, nullptr);
  const auto outer_td = catalog->getMetadataForTable("kpf_outer");
  const auto customer_td = catalog->getMetadataForTable("kpf_customer");
  ASSERT_NE(outer_td, nullptr);
  ASSERT_NE(customer_td, nullptr);
  const auto outer_key_cd = catalog->getMetadataForColumn(outer_td->tableId, "k");
  ASSERT_NE(outer_key_cd, nullptr);

  const auto customer_scan = std::make_shared<RelScan>(
      customer_td, std::vector<std::string>{"customer_key"}, *catalog);
  std::vector<std::unique_ptr<const RexScalar>> projection_exprs;
  projection_exprs.emplace_back(std::make_unique<RexInput>(customer_scan.get(), 0));
  const auto customer_project = std::make_shared<RelProject>(
      projection_exprs, std::vector<std::string>{"customer_key"}, customer_scan);

  const auto db_id = catalog->getDatabaseId();
  const shared::TableKey outer_table_key{db_id, outer_td->tableId};
  const shared::TableKey temporary_table_key{0, -17002};
  const auto exe_unit =
      makeSyntheticUniqueTemporaryJoinGroupByUnit(outer_table_key,
                                                  outer_key_cd->columnId,
                                                  temporary_table_key,
                                                  customer_project.get());
  constexpr size_t temporary_row_count = 23;
  const std::vector<InputTableInfo> table_infos{
      makeFragmentedTableInfo(db_id, outer_td->tableId, 1, 1024),
      makeFragmentedTableInfo(temporary_table_key.db_id,
                              temporary_table_key.table_id,
                              1,
                              temporary_row_count)};

  const auto previous_constraint_trust = g_trust_unenforced_table_constraints;
  ScopeGuard restore_constraint_trust = [&] {
    g_trust_unenforced_table_constraints = previous_constraint_trust;
  };
  g_trust_unenforced_table_constraints = false;
  EXPECT_EQ(std::nullopt,
            fragment_dispatch::unique_temp_join_group_cardinality_upper_bound(
                exe_unit, table_infos));

  g_trust_unenforced_table_constraints = true;
  EXPECT_EQ(std::optional<size_t>(temporary_row_count),
            fragment_dispatch::unique_temp_join_group_cardinality_upper_bound(
                exe_unit, table_infos));
}

TEST_F(NonAmplifyingJoinGroupByDispatch, RejectsProjectedNonUniqueTemporaryJoinColumn) {
  auto catalog = QR::get()->getCatalog();
  ASSERT_NE(catalog, nullptr);
  const auto outer_td = catalog->getMetadataForTable("kpf_outer");
  const auto orders_td = catalog->getMetadataForTable("kpf_orders");
  ASSERT_NE(outer_td, nullptr);
  ASSERT_NE(orders_td, nullptr);
  const auto outer_key_cd = catalog->getMetadataForColumn(outer_td->tableId, "k");
  ASSERT_NE(outer_key_cd, nullptr);

  const auto orders_scan = std::make_shared<RelScan>(
      orders_td, std::vector<std::string>{"order_key", "customer_key", "attr"}, *catalog);
  std::vector<std::unique_ptr<const RexScalar>> projection_exprs;
  projection_exprs.emplace_back(std::make_unique<RexInput>(orders_scan.get(), 1));
  const auto orders_project = std::make_shared<RelProject>(
      projection_exprs, std::vector<std::string>{"customer_key"}, orders_scan);

  const auto db_id = catalog->getDatabaseId();
  const shared::TableKey outer_table_key{db_id, outer_td->tableId};
  const shared::TableKey temporary_table_key{0, -17003};
  const auto exe_unit = makeSyntheticUniqueTemporaryJoinGroupByUnit(
      outer_table_key, outer_key_cd->columnId, temporary_table_key, orders_project.get());
  const std::vector<InputTableInfo> table_infos{
      makeFragmentedTableInfo(db_id, outer_td->tableId, 1, 1024),
      makeFragmentedTableInfo(
          temporary_table_key.db_id, temporary_table_key.table_id, 1, 23)};

  const auto previous_constraint_trust = g_trust_unenforced_table_constraints;
  ScopeGuard restore_constraint_trust = [&] {
    g_trust_unenforced_table_constraints = previous_constraint_trust;
  };
  g_trust_unenforced_table_constraints = true;
  EXPECT_EQ(std::nullopt,
            fragment_dispatch::unique_temp_join_group_cardinality_upper_bound(
                exe_unit, table_infos));
}

TEST_F(NonAmplifyingJoinGroupByDispatch,
       UsesCompositeTemporaryAggregateKeyForTupleJoinBound) {
  auto catalog = QR::get()->getCatalog();
  ASSERT_NE(catalog, nullptr);
  const auto outer_td = catalog->getMetadataForTable("kpf_outer");
  const auto orders_td = catalog->getMetadataForTable("kpf_orders");
  ASSERT_NE(outer_td, nullptr);
  ASSERT_NE(orders_td, nullptr);
  const auto outer_key_cd = catalog->getMetadataForColumn(outer_td->tableId, "k");
  const auto outer_customer_cd =
      catalog->getMetadataForColumn(outer_td->tableId, "customer_key");
  ASSERT_NE(outer_key_cd, nullptr);
  ASSERT_NE(outer_customer_cd, nullptr);

  const auto orders_scan = std::make_shared<RelScan>(
      orders_td, std::vector<std::string>{"order_key", "customer_key", "attr"}, *catalog);
  std::vector<std::unique_ptr<const RexAgg>> aggregate_exprs;
  const auto keyset_aggregate = std::make_shared<RelAggregate>(
      2,
      aggregate_exprs,
      std::vector<std::string>{"order_key", "customer_key"},
      orders_scan);

  const auto db_id = catalog->getDatabaseId();
  const shared::TableKey outer_table_key{db_id, outer_td->tableId};
  const shared::TableKey temporary_table_key{0, -17004};
  constexpr size_t temporary_row_count = 29;
  const std::vector<InputTableInfo> table_infos{
      makeFragmentedTableInfo(db_id, outer_td->tableId, 1, 1024),
      makeFragmentedTableInfo(temporary_table_key.db_id,
                              temporary_table_key.table_id,
                              1,
                              temporary_row_count)};
  const std::vector<int32_t> outer_group_column_ids{outer_key_cd->columnId,
                                                    outer_customer_cd->columnId};
  const std::vector<int32_t> temporary_join_column_ids{0, 1};

  for (const bool reverse_join_operands : {false, true}) {
    const auto exe_unit =
        makeSyntheticCompositeTemporaryJoinGroupByUnit(outer_table_key,
                                                       outer_group_column_ids,
                                                       temporary_table_key,
                                                       temporary_join_column_ids,
                                                       keyset_aggregate.get(),
                                                       reverse_join_operands);
    EXPECT_EQ(std::optional<size_t>(temporary_row_count),
              fragment_dispatch::unique_temp_join_group_cardinality_upper_bound(
                  exe_unit, table_infos));
  }
}

TEST_F(NonAmplifyingJoinGroupByDispatch, RejectsIncompleteCompositeTemporaryJoinMapping) {
  auto catalog = QR::get()->getCatalog();
  ASSERT_NE(catalog, nullptr);
  const auto outer_td = catalog->getMetadataForTable("kpf_outer");
  const auto orders_td = catalog->getMetadataForTable("kpf_orders");
  ASSERT_NE(outer_td, nullptr);
  ASSERT_NE(orders_td, nullptr);
  const auto outer_key_cd = catalog->getMetadataForColumn(outer_td->tableId, "k");
  const auto outer_customer_cd =
      catalog->getMetadataForColumn(outer_td->tableId, "customer_key");
  ASSERT_NE(outer_key_cd, nullptr);
  ASSERT_NE(outer_customer_cd, nullptr);

  const auto orders_scan = std::make_shared<RelScan>(
      orders_td, std::vector<std::string>{"order_key", "customer_key", "attr"}, *catalog);
  std::vector<std::unique_ptr<const RexAgg>> aggregate_exprs;
  const auto keyset_aggregate = std::make_shared<RelAggregate>(
      2,
      aggregate_exprs,
      std::vector<std::string>{"order_key", "customer_key"},
      orders_scan);

  const auto db_id = catalog->getDatabaseId();
  const shared::TableKey outer_table_key{db_id, outer_td->tableId};
  const shared::TableKey temporary_table_key{0, -17005};
  const auto exe_unit = makeSyntheticCompositeTemporaryJoinGroupByUnit(
      outer_table_key,
      {outer_key_cd->columnId, outer_customer_cd->columnId},
      temporary_table_key,
      {0},
      keyset_aggregate.get());
  const std::vector<InputTableInfo> table_infos{
      makeFragmentedTableInfo(db_id, outer_td->tableId, 1, 1024),
      makeFragmentedTableInfo(
          temporary_table_key.db_id, temporary_table_key.table_id, 1, 29)};

  EXPECT_EQ(std::nullopt,
            fragment_dispatch::unique_temp_join_group_cardinality_upper_bound(
                exe_unit, table_infos));
}

TEST_F(NonAmplifyingJoinGroupByDispatch, RejectsNonUniqueCompositeTemporaryJoinColumns) {
  auto catalog = QR::get()->getCatalog();
  ASSERT_NE(catalog, nullptr);
  const auto outer_td = catalog->getMetadataForTable("kpf_outer");
  const auto orders_td = catalog->getMetadataForTable("kpf_orders");
  ASSERT_NE(outer_td, nullptr);
  ASSERT_NE(orders_td, nullptr);
  const auto outer_key_cd = catalog->getMetadataForColumn(outer_td->tableId, "k");
  const auto outer_customer_cd =
      catalog->getMetadataForColumn(outer_td->tableId, "customer_key");
  ASSERT_NE(outer_key_cd, nullptr);
  ASSERT_NE(outer_customer_cd, nullptr);

  const auto orders_scan = std::make_shared<RelScan>(
      orders_td, std::vector<std::string>{"order_key", "customer_key", "attr"}, *catalog);
  std::vector<std::unique_ptr<const RexScalar>> projection_exprs;
  projection_exprs.emplace_back(std::make_unique<RexInput>(orders_scan.get(), 1));
  projection_exprs.emplace_back(std::make_unique<RexInput>(orders_scan.get(), 2));
  const auto orders_project = std::make_shared<RelProject>(
      projection_exprs, std::vector<std::string>{"customer_key", "attr"}, orders_scan);

  const auto db_id = catalog->getDatabaseId();
  const shared::TableKey outer_table_key{db_id, outer_td->tableId};
  const shared::TableKey temporary_table_key{0, -17006};
  const auto exe_unit = makeSyntheticCompositeTemporaryJoinGroupByUnit(
      outer_table_key,
      {outer_key_cd->columnId, outer_customer_cd->columnId},
      temporary_table_key,
      {0, 1},
      orders_project.get());
  const std::vector<InputTableInfo> table_infos{
      makeFragmentedTableInfo(db_id, outer_td->tableId, 1, 1024),
      makeFragmentedTableInfo(
          temporary_table_key.db_id, temporary_table_key.table_id, 1, 29)};

  const auto previous_constraint_trust = g_trust_unenforced_table_constraints;
  ScopeGuard restore_constraint_trust = [&] {
    g_trust_unenforced_table_constraints = previous_constraint_trust;
  };
  g_trust_unenforced_table_constraints = true;
  EXPECT_EQ(std::nullopt,
            fragment_dispatch::unique_temp_join_group_cardinality_upper_bound(
                exe_unit, table_infos));
}

TEST_F(NonAmplifyingJoinGroupByDispatch, RetriesWhenGlobalGroupsExceedInitialGuess) {
  if (skip_tests(ExecutorDeviceType::GPU)) {
    GTEST_SKIP() << "GPU not available";
  }
  const auto previous_constraint_trust = g_trust_unenforced_table_constraints;
  const auto previous_reduction_pipeline = g_enable_result_reduction_pipeline;
  ScopeGuard restore_flags = [&] {
    g_trust_unenforced_table_constraints = previous_constraint_trust;
    g_enable_result_reduction_pipeline = previous_reduction_pipeline;
  };
  g_trust_unenforced_table_constraints = true;
  g_enable_result_reduction_pipeline = true;
  Executor::clearCardinalityCache();

  const auto result = QR::get()->runSQL(
      "SELECT o.k, i.attr, COUNT(*) "
      "FROM kpf_outer o JOIN kpf_orders i ON o.k = i.order_key "
      "GROUP BY o.k, i.attr ORDER BY o.k;",
      ExecutorDeviceType::GPU);
  ASSERT_NE(result, nullptr);
  ASSERT_EQ(size_t(6), result->rowCount());
  for (int64_t expected_key = 1; expected_key <= 6; ++expected_key) {
    const auto row = result->getNextRow(false, false);
    ASSERT_EQ(size_t(3), row.size());
    EXPECT_EQ(expected_key, v<int64_t>(row[0]));
    EXPECT_EQ(expected_key + 100, v<int64_t>(row[1]));
    EXPECT_EQ(int64_t(1), v<int64_t>(row[2]));
  }
}

TEST(KernelPerFragmentProjectionDispatch, BalancesFragmentAlignedGpuBatches) {
  constexpr size_t fragment_rows = 16;
  std::vector<std::pair<int, size_t>> device_rows;
  for (size_t fragment_idx = 0; fragment_idx < 12; ++fragment_idx) {
    device_rows.emplace_back(/*device_id=*/0, fragment_rows);
    device_rows.emplace_back(/*device_id=*/1,
                             fragment_idx == 11 ? size_t(12) : fragment_rows);
  }
  const std::vector<InputTableInfo> table_infos{makeGpuDistributedFragmentedTableInfo(
      /*db_id=*/1, /*table_id=*/1, device_rows)};

  // A 125-row allocation cap permits two kernels per device. Balance six fragments
  // into each kernel instead of filling one 112-row kernel and sizing its short tail
  // to the same capacity.
  EXPECT_EQ(std::optional<size_t>(96),
            fragment_dispatch::projection_batched_fragment_output_upper_bound(
                table_infos, /*max_rows_per_batch=*/125));

  // When one per-device allocation fits, account for indivisible fragment placement
  // rather than using the lower global-row average.
  EXPECT_EQ(std::optional<size_t>(192),
            fragment_dispatch::projection_batched_fragment_output_upper_bound(
                table_infos, /*max_rows_per_batch=*/200));
}

TEST(ProjectionOutputSizing, SemiAntiBumpCapacityUsesOnlyProvenOuterRows) {
  ScopeGuard restore = [old = g_enable_gpu_oom_retry_policy] {
    g_enable_gpu_oom_retry_policy = old;
  };
  using fragment_dispatch::kernel_per_fragment_projection_input_rows;
  const auto gpu = ExecutorDeviceType::GPU;
  const std::vector<std::vector<int64_t>> fragments{{2, 11}, {1, 7}};
  QueryMemoryDescriptor desc(QueryDescriptionType::Projection, 0, 0, false, {8});
  desc.addColSlotInfo({{8, 8}});
  for (const auto join : {JoinType::SEMI, JoinType::ANTI, JoinType::INNER}) {
    RelAlgExecutionUnit unit{{InputDescriptor(1, 1, 0), InputDescriptor(1, 2, 1)},
                             {},
                             {},
                             {},
                             {{{}, join}},
                             {},
                             {},
                             nullptr,
                             SortInfo(),
                             0};
    unit.use_bump_allocator = true;
    for (const bool retry : {false, true}) {
      g_enable_gpu_oom_retry_policy = retry;
      const auto rows = kernel_per_fragment_projection_input_rows(unit, gpu, fragments);
      const auto expected = join == JoinType::INNER ? 42 : (retry ? 3 : 21);
      EXPECT_EQ(expected, rows);
      EXPECT_EQ(desc.getRowSize() * expected, desc.getBufferSizeBytes(gpu, rows));
      EXPECT_EQ(join == JoinType::INNER ? 14 : (retry ? 0 : 7),
                kernel_per_fragment_projection_input_rows(unit, gpu, {{0, 7}}));
      EXPECT_EQ(join == JoinType::INNER ? 42 : 21,
                kernel_per_fragment_projection_input_rows(
                    unit, ExecutorDeviceType::CPU, fragments));
    }
    unit.use_bump_allocator = false;
    EXPECT_EQ(join == JoinType::INNER ? 42 : 21,
              kernel_per_fragment_projection_input_rows(unit, gpu, fragments));
  }
}

TEST(ProjectionOutputSizing, UsesOnlyCompleteDeviceAlignedPreflightCounts) {
  const std::vector<InputTableInfo> table_infos{makeGpuDistributedFragmentedTableInfo(
      /*db_id=*/1,
      /*table_id=*/1,
      {{0, 16}, {1, 16}, {0, 16}, {1, 16}})};
  auto exe_unit = makeSyntheticProjectionUnit(/*db_id=*/1, /*table_id=*/1);
  exe_unit.per_device_cardinality = {{{0, 2}, 7}, {{1, 3}, 11}};
  EXPECT_EQ(
      std::optional<size_t>(11),
      fragment_dispatch::exact_per_device_projection_output_bound(exe_unit, table_infos));

  exe_unit.per_device_cardinality = {{{0, 2}, 7}, {{1}, 11}};
  EXPECT_EQ(
      std::nullopt,
      fragment_dispatch::exact_per_device_projection_output_bound(exe_unit, table_infos));

  exe_unit.per_device_cardinality = {{{0, 1}, 7}, {{2, 3}, 11}};
  EXPECT_EQ(
      std::nullopt,
      fragment_dispatch::exact_per_device_projection_output_bound(exe_unit, table_infos));

  exe_unit.per_device_cardinality = {{{0, 2}, 7}, {{1, 2, 3}, 11}};
  EXPECT_EQ(
      std::nullopt,
      fragment_dispatch::exact_per_device_projection_output_bound(exe_unit, table_infos));
}

TEST(ProjectionOutputSizing, CanonicalizesCachedPerDevicePreflightCounts) {
  const Executor::FilteredCountCacheValue first{42, {{{3, 1}, 7}, {{2, 0}, 11}}};
  const Executor::FilteredCountCacheValue differently_completed{
      42, {{{0, 2}, 11}, {{1, 3}, 7}}};
  const Executor::PerDeviceCardinality expected{{{0, 2}, 11}, {{1, 3}, 7}};

  EXPECT_EQ(first, differently_completed);
  EXPECT_EQ(expected, first.per_device_cardinality);
}

int main(int argc, char** argv) {
  g_is_test_env = true;

  TestHelpers::init_logger_stderr_only(argc, argv);
  testing::InitGoogleTest(&argc, argv);
  namespace po = boost::program_options;

  po::options_description desc("Options");

  logger::LogOptions log_options(argv[0]);
  log_options.max_files_ = 0;  // stderr only by default
  desc.add(log_options.get_options());
  desc.add_options()(
      "enable-scalable-decimal-ops",
      po::value<bool>(&g_enable_scalable_decimal_ops)->implicit_value(true),
      "Enable scalable decimal operations before Calcite starts");

  po::variables_map vm;
  po::store(po::command_line_parser(argc, argv).options(desc).run(), vm);
  po::notify(vm);

  QR::init(BASE_PATH);

  int err{0};
  try {
    err = RUN_ALL_TESTS();
  } catch (const std::exception& e) {
    LOG(ERROR) << e.what();
  }
  // Direct work-unit tests can leave cached executors holding catalog resources.
  Executor::nukeCacheOfExecutors();
  QR::reset();
  return err;
}
