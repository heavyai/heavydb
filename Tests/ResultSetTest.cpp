/*
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file    ResultSetTest.cpp
 * @brief   Unit tests for the result set interface.
 *
 */

#include "Tests/ResultSetTestUtils.h"

#include "DataMgr/Allocators/CudaAllocator.h"
#include "DataMgr/BufferMgr/BufferMgr.h"
#include "QueryEngine/ArrowDecimalTarget.h"
#include "QueryEngine/ArrowResultSet.h"
#include "QueryEngine/ColumnarResults.h"
#ifdef HAVE_CUDA
#include "QueryEngine/DeviceColumnarFragmentStats.h"
#include "QueryEngine/GpuMemUtils.h"
#include "QueryEngine/GroupByAndAggregate.h"
#include "QueryEngine/InPlaceSort.h"
#endif
#include "QueryEngine/Descriptors/RowSetMemoryOwner.h"
#include "QueryEngine/DynamicWatchdog.h"
#include "QueryEngine/ErrorHandling.h"
#include "QueryEngine/Execute.h"
#include "QueryEngine/ExpressionRange.h"
#include "QueryEngine/FromTableReordering.h"
#include "QueryEngine/GpuSharedMemoryUtils.h"
#include "QueryEngine/InputMetadata.h"
#include "QueryEngine/JoinHashTable/PerfectJoinHashTable.h"
#include "QueryEngine/OutputBufferInitialization.h"
#include "QueryEngine/QueryMemoryInitializer.h"
#include "QueryEngine/QueryPlanDagExtractor.h"
#include "QueryEngine/QueryTemplateGenerator.h"
#include "QueryEngine/ResultSet.h"
#include "QueryEngine/ResultSetReductionHelpers.h"
#include "QueryEngine/ResultSetReductionJIT.h"
#include "QueryEngine/RuntimeFunctions.h"
#include "QueryEngine/ThriftSerializers.h"
#include "QueryRunner/QueryRunner.h"
#include "Shared/ThriftTypesConvert.h"
#include "Shared/checked_alloc.h"
#include "Shared/scope.h"
#include "Shared/thread_count.h"
#include "StringDictionary/StringDictionary.h"
#include "Tests/DataMgrTestHelpers.h"
#include "Tests/TestHelpers.h"

#include <gtest/gtest.h>
#include <numeric>
#include <thrift/protocol/TBinaryProtocol.h>
#include <thrift/transport/TBufferTransports.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <future>
#include <map>
#include <queue>
#include <random>
#include <set>

#ifndef BASE_PATH
#define BASE_PATH "./tmp"
#endif

using QR = QueryRunner::QueryRunner;

extern bool g_is_test_env;
extern bool g_enable_watchdog;
extern bool g_allow_cpu_retry;
extern bool g_allow_query_step_cpu_retry;
extern bool g_enable_result_reduction_pipeline;
extern bool g_enable_materialized_dictionary_sort;
extern bool g_enable_direct_dictionary_sort;
extern bool g_enable_deferred_lazy_fetch;
extern bool g_enable_temporary_resultset_payload_peer_access;
extern bool g_enable_partitioned_baseline_gpu_reduction;
extern size_t g_max_memory_allocation_size;
extern size_t g_parallel_top_min;
extern size_t g_parallel_top_max;
extern size_t g_watchdog_baseline_sort_max;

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

static auto make_count_partial(const Executor& executor,
                               const std::vector<TargetInfo>& targets,
                               const QueryMemoryDescriptor& desc,
                               const int64_t count,
                               std::shared_ptr<RowSetMemoryOwner> owner = nullptr) {
  if (!owner) {
    owner = std::make_shared<RowSetMemoryOwner>(65536, executor.getExecutorId());
  }
  auto rs =
      std::make_unique<ResultSet>(targets, ExecutorDeviceType::CPU, desc, owner, 0, 0);
  auto storage = rs->allocateStorage();
  rs->initializeStorage();
  auto buf = storage->getUnderlyingBuffer();
  *reinterpret_cast<int64_t*>(buf) = 7;
  *reinterpret_cast<int64_t*>(buf + desc.getColOffInBytes(0)) = count;
  return rs;
}

TEST(ReductionInterrupt, MarksOnlyTheAssignedSession) {
  auto target = Executor::getExecutor(1);
  auto other = Executor::getExecutor(2);
  const std::string a = "reduction-owner-a", b = "reduction-owner-b", t = "submission";
  ScopeGuard restore = [&,
                        prior = g_enable_non_kernel_time_query_interrupt,
                        watchdog = g_enable_dynamic_watchdog] {
    target->clearQuerySessionStatus(a, t);
    other->clearQuerySessionStatus(b, t);
    g_enable_non_kernel_time_query_interrupt = prior;
    g_enable_dynamic_watchdog = watchdog;
  };
  g_enable_non_kernel_time_query_interrupt = true;
  g_enable_dynamic_watchdog = false;
  const auto enroll = [&](const auto& executor, const std::string& session) {
    executor->enrollQuerySession(session,
                                 "SELECT",
                                 t,
                                 executor->getExecutorId(),
                                 QuerySessionStatus::RUNNING_QUERY_KERNEL);
    executor->updateQuerySessionStatus(session, t, QuerySessionStatus::RUNNING_REDUCTION);
  };
  enroll(target, a);
  enroll(other, b);
  ASSERT_FALSE(check_interrupt());
  target->interrupt(a, a);
  EXPECT_TRUE(target->checkNonKernelTimeInterrupted());
  EXPECT_FALSE(other->checkNonKernelTimeInterrupted());
  EXPECT_FALSE(check_interrupt());
  // A cancellation arriving before registration cannot be cleared by a late launch.
  EXPECT_THROW(target->registerCpuKernelInterrupt(true, false), QueryExecutionError);
  EXPECT_NO_THROW(other->registerCpuKernelInterrupt(true, false));

  const std::vector<TargetInfo> targets{
      {true, kCOUNT, SQLTypeInfo(kBIGINT, false), SQLTypeInfo(kNULLT), true, false}};
  auto desc = perfect_hash_one_col_desc(targets, 8, 7, 38, {8});
  desc.setHasKeylessHash(false);
  ASSERT_EQ(size_t(2 * sizeof(int64_t)), desc.getRowSize());
  const auto partial = [&](const auto& executor, const int64_t count) {
    return make_count_partial(*executor, targets, desc, count);
  };
  auto a1 = partial(target, 2), a2 = partial(target, 3);
  auto b1 = partial(other, 2), b2 = partial(other, 3);
  // Use a single native loop for both invocations. The first bin is a poll point.
  ResultSetReductionJIT jit(
      desc, targets, a1->getTargetInitVals(), target->getExecutorId());
  const auto code = jit.codegen();
  ASSERT_NE(nullptr, code.func_ptr);
  try {
    a1->getStorage()->reduce(*a2->getStorage(), {}, code, target->getExecutorId());
    FAIL() << "Marked executor completed a reduction";
  } catch (const std::runtime_error& e) {
    EXPECT_STREQ("Query execution has interrupted during result set reduction", e.what());
  }
  b1->getStorage()->reduce(*b2->getStorage(), {}, code, other->getExecutorId());
  const auto row = b1->getNextRow(false, false);
  ASSERT_EQ(size_t(1), row.size());
  EXPECT_EQ(int64_t(5), TestHelpers::v<int64_t>(row.front()));
  EXPECT_TRUE(b1->getNextRow(false, false).empty());

  ScopeGuard restore_direct = [direct = g_enable_direct_columnarization] {
    g_enable_direct_columnarization = direct;
  };
  g_enable_direct_columnarization = false;
  const auto convert = [&](const ResultSet& rows, const auto& executor) {
    return ColumnarResults(rows.getRowSetMemOwner(),
                           rows,
                           targets.size(),
                           {targets.front().sql_type},
                           executor->getExecutorId(),
                           0,
                           true,
                           ColumnarResults::RowOrderMode::Unordered)
        .size();
  };
  ASSERT_GT(a2->entryCount(), a2->rowCount());
  try {
    convert(*a2, target);
    FAIL() << "Cancelled parallel column conversion succeeded";
  } catch (const QueryExecutionError& e) {
    EXPECT_TRUE(e.hasErrorCode(ErrorCode::INTERRUPTED));
  }
  EXPECT_EQ(1u, convert(*b2, other));
}

TEST(ReductionInterrupt, ConcurrentCpuKernelsPollTheirOwnSession) {
  const auto a = Executor::getExecutor(1), b = Executor::getExecutor(2);
  const std::string first = "cpu-owner-first", second = "cpu-owner-second",
                    t = "submission";
  ScopeGuard restore = [&, prior = g_enable_non_kernel_time_query_interrupt] {
    a->clearQuerySessionStatus(first, t);
    b->clearQuerySessionStatus(second, t);
    g_enable_non_kernel_time_query_interrupt = prior;
  };
  g_enable_non_kernel_time_query_interrupt = true;
  for (const auto& [executor, session] :
       {std::make_pair(a, first), std::make_pair(b, second)}) {
    executor->enrollQuerySession(session,
                                 "SELECT",
                                 t,
                                 executor->getExecutorId(),
                                 QuerySessionStatus::RUNNING_QUERY_KERNEL);
  }
  ASSERT_FALSE(check_interrupt());
  dynamic_watchdog_init(10000);
  const auto deadline = dynamic_watchdog_init(DW_DEADLINE);
  ASSERT_NE(0u, deadline);
  {
    auto running_b = b->registerCpuKernelInterrupt(true, true);
    const auto binding_b = CpuKernelInterruptScope::current();
    std::async(std::launch::async, [&] {
      {
        auto running_a = a->registerCpuKernelInterrupt(true, true);
        a->interrupt(first, first);
        EXPECT_TRUE(check_interrupt());
        EXPECT_EQ(0u, dynamic_watchdog_init(DW_DEADLINE));
        // A parallel callback can run on a worker with another binding. Check
        // the actual host poll ABI and restore the previous owner on return.
        {
          CpuKernelInterruptScope peer(binding_b);
          EXPECT_FALSE(check_interrupt());
          EXPECT_EQ(deadline, dynamic_watchdog_init(DW_DEADLINE));
        }
        EXPECT_TRUE(check_interrupt());
        b->interrupt(second, second);
      }
      a->clearQuerySessionStatus(first, t);
    }).get();
    // The first session's cleanup cannot clear the second one's interrupt.
    EXPECT_TRUE(check_interrupt());
    EXPECT_EQ(0u, dynamic_watchdog_init(DW_DEADLINE));
  }
  EXPECT_FALSE(check_interrupt());
  EXPECT_EQ(deadline, dynamic_watchdog_init(DW_DEADLINE));
  // Native callers without a kernel binding retain their standalone API.
  ScopeGuard reset = [] { check_interrupt_init(INT_RESET); };
  check_interrupt_init(INT_ABORT);
  EXPECT_TRUE(check_interrupt());
}

TEST(ReductionInterrupt, WatchdogCancellationSurvivesKernelOnOwningReduction) {
  const auto a = Executor::getExecutor(1), b = Executor::getExecutor(2);
  const std::string first = "watchdog-reduce-a", second = "watchdog-reduce-b",
                    t = "submission";
  ScopeGuard restore = [&,
                        nonkernel = g_enable_non_kernel_time_query_interrupt,
                        runtime = g_enable_runtime_query_interrupt,
                        watchdog = g_enable_dynamic_watchdog] {
    a->clearQuerySessionStatus(first, t);
    b->clearQuerySessionStatus(second, t);
    g_enable_non_kernel_time_query_interrupt = nonkernel;
    g_enable_runtime_query_interrupt = runtime;
    g_enable_dynamic_watchdog = watchdog;
  };
  g_enable_non_kernel_time_query_interrupt = g_enable_runtime_query_interrupt = false;
  g_enable_dynamic_watchdog = true;
  for (const auto& [executor, session] :
       {std::make_pair(a, first), std::make_pair(b, second)}) {
    executor->enrollQuerySession(session,
                                 "SELECT",
                                 t,
                                 executor->getExecutorId(),
                                 QuerySessionStatus::RUNNING_QUERY_KERNEL);
  }
  {
    auto kernel = a->registerCpuKernelInterrupt(false, true);
    a->interrupt(first, first);
  }
  a->updateQuerySessionStatus(first, t, QuerySessionStatus::RUNNING_REDUCTION);
  b->updateQuerySessionStatus(second, t, QuerySessionStatus::RUNNING_REDUCTION);

  const std::vector<TargetInfo> targets{
      {true, kCOUNT, SQLTypeInfo(kBIGINT, false), SQLTypeInfo(kNULLT), true, false}};
  auto desc = perfect_hash_one_col_desc(targets, 8, 7, 38, {8});
  desc.setHasKeylessHash(false);
  for (bool columnar : {false, true}) {
    SCOPED_TRACE(columnar);
    desc.setOutputColumnar(columnar);
    auto ac = make_count_partial(*a, targets, desc, 2);
    auto bc = make_count_partial(*b, targets, desc, 2);
    auto a_src = make_count_partial(*a, targets, desc, 3);
    auto b_src = make_count_partial(*b, targets, desc, 3);
    ResultSetReductionJIT jit(desc, targets, ac->getTargetInitVals(), a->getExecutorId());
    const auto code = jit.codegen();
    ASSERT_EQ(!columnar, code.func_ptr != nullptr);
    ASSERT_NE(0u, dynamic_watchdog_init(60000));  // No expiry during either merge.
    std::async(std::launch::async, [&] {
      try {
        ac->getStorage()->reduce(*a_src->getStorage(), {}, code, a->getExecutorId());
        FAIL() << "Cancelled owner's watchdog did not interrupt its reduction";
      } catch (const std::runtime_error& e) {
        EXPECT_STREQ(
            "Query execution has exceeded the time limit or was interrupted "
            "during result set reduction",
            e.what());
      }
      bc->getStorage()->reduce(*b_src->getStorage(), {}, code, b->getExecutorId());
    }).get();
    const auto row = bc->getNextRow(false, false);
    ASSERT_EQ(size_t(1), row.size());
    EXPECT_EQ(int64_t(5), TestHelpers::v<int64_t>(row.front()));
    EXPECT_TRUE(bc->getNextRow(false, false).empty());
  }
}

static void check_unitary_reduction_interrupt(const bool watchdog) {
  constexpr auto id = Executor::UNITARY_EXECUTOR_ID;
  const auto ex = Executor::getExecutor(id);
  const std::string session = "unitary-ctas", other = "unitary-other", t = "submission";
  ScopeGuard restore = [&,
                        watchdog = g_enable_dynamic_watchdog,
                        nonkernel = g_enable_non_kernel_time_query_interrupt] {
    ex->clearQuerySessionStatus(session, t);
    ex->clearQuerySessionStatus(other, t);
    g_enable_dynamic_watchdog = watchdog;
    g_enable_non_kernel_time_query_interrupt = nonkernel;
  };
  g_enable_dynamic_watchdog = watchdog;
  g_enable_non_kernel_time_query_interrupt = true;
  ASSERT_FALSE(ex->registerUnitaryReductionInterrupt(session, t));
  ex->enrollQuerySession(
      session, "SELECT", t, id, QuerySessionStatus::RUNNING_QUERY_KERNEL);
  ASSERT_FALSE(ex->registerUnitaryReductionInterrupt(session, "other submission"));
  auto token = ex->registerUnitaryReductionInterrupt(session, t);
  ASSERT_TRUE(token);
  auto named = std::make_shared<RowSetMemoryOwner>(65536, id);
  auto unowned = std::make_shared<RowSetMemoryOwner>(65536, id);
  named->setUnitaryReductionInterrupt(token);
  if (watchdog) {
    auto kernel = ex->registerCpuKernelInterrupt(true, true);
    ex->interrupt(session, session);
  }
  ex->updateQuerySessionStatus(session, t, QuerySessionStatus::RUNNING_REDUCTION);
  ex->enrollQuerySession(
      other, "SELECT", t, id, QuerySessionStatus::RUNNING_QUERY_KERNEL);
  auto peer_token = ex->registerUnitaryReductionInterrupt(other, t);
  ASSERT_TRUE(peer_token);
  auto peer = std::make_shared<RowSetMemoryOwner>(65536, id);
  peer->setUnitaryReductionInterrupt(peer_token);
  if (!watchdog) {
    ASSERT_EQ(std::vector<size_t>{id}, ex->getExecutorIdsRunningQuery(session));
    ex->interrupt(session, other);
  }
  ASSERT_TRUE(token->load());
  ASSERT_FALSE(peer_token->load());
  ASSERT_FALSE(ex->checkNonKernelTimeInterrupted());
  const std::vector<TargetInfo> targets{
      {true, kCOUNT, SQLTypeInfo(kBIGINT, false), SQLTypeInfo(kNULLT), true, false}};
  auto desc = perfect_hash_one_col_desc(targets, 8, 7, 38, {8});
  desc.setHasKeylessHash(false);
  for (bool columnar : {false, true}) {
    SCOPED_TRACE(columnar);
    desc.setOutputColumnar(columnar);
    auto run = [&](const auto& owner, size_t reduce_id, bool expect_stop) {
      auto dst = make_count_partial(*ex, targets, desc, 2, owner);
      auto src = make_count_partial(*ex, targets, desc, 3, owner);
      ResultSetReductionJIT jit(desc, targets, dst->getTargetInitVals(), id);
      const auto code = jit.codegen();
      ASSERT_EQ(!columnar, code.func_ptr != nullptr);
      if (watchdog) {
        ASSERT_NE(0u, dynamic_watchdog_init(60000));
      }
      if (expect_stop) {
        ResultSetManager manager;
        std::vector<ResultSet*> inputs{dst.get(), src.get()};
        try {
          manager.reduce(inputs, reduce_id);
          FAIL() << "Named cancelled submission completed a merge";
        } catch (const std::runtime_error& e) {
          const char* expected =
              watchdog ? "Query execution has exceeded the time limit or was interrupted "
                         "during result set reduction"
              : columnar ? "Query execution was interrupted during result set reduction"
                         : "Query execution has interrupted during result set reduction";
          EXPECT_STREQ(expected, e.what());
        }
        return;
      }
      // Reuse the real native loop with no executor lookup for INVALID.
      dst->getStorage()->reduce(*src->getStorage(), {}, code, reduce_id, owner.get());
      const auto row = dst->getNextRow(false, false);
      ASSERT_EQ(size_t(1), row.size());
      EXPECT_EQ(int64_t(5), TestHelpers::v<int64_t>(row.front()));
    };
    std::async(std::launch::async, [&] {
      run(named, id, true);
      CpuKernelInterruptScope outer({nullptr, token.get()});
      run(peer, id, false);
      run(unowned, id, false);
      run(named, Executor::INVALID_EXECUTOR_ID, false);
      if (watchdog) {
        EXPECT_EQ(0u, dynamic_watchdog_init(DW_DEADLINE));
      }
    }).get();
  }
  token.reset();
  EXPECT_FALSE(named->getUnitaryReductionInterrupt());
}

TEST(ReductionInterrupt, UnitaryWatchdogNeedsTheNamedSubmissionsResultOwner) {
  check_unitary_reduction_interrupt(true);
}

TEST(ReductionInterrupt, UnitaryCancellationDuringReductionWithoutWatchdog) {
  check_unitary_reduction_interrupt(false);
}

TEST(HashJoinSizing, SparseResultOccupancyIsNotSlotCapacity) {
  auto qr = QR::get();
  qr->runDDLStatement("CREATE TABLE tmp_hash_sizing (k INT NOT NULL);");
  ScopeGuard restore = [qr, pipeline = g_enable_result_reduction_pipeline] {
    g_enable_result_reduction_pipeline = pipeline;
    qr->runDDLStatement("DROP TABLE tmp_hash_sizing;");
  };
  qr->runSQL("INSERT INTO tmp_hash_sizing VALUES (1), (16), (16);",
             ExecutorDeviceType::CPU);
  auto result = qr->runSQL("SELECT k, COUNT(*) FROM tmp_hash_sizing GROUP BY k;",
                           ExecutorDeviceType::CPU);
  const auto capacity = result->entryCount();
  ASSERT_EQ(2u, result->rowCount());
  ASSERT_GT(capacity, 2u);
  Fragmenter_Namespace::TableInfo info;
  auto& fragment = info.fragments.emplace_back();
  fragment.resultSet = result.get();
  fragment.resultSetMutex = std::make_shared<std::mutex>();
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  for (const bool pipeline : {false, true}) {
    g_enable_result_reduction_pipeline = pipeline;
    EXPECT_EQ(pipeline ? 2u : capacity, get_hash_join_table_num_tuples(info));
    EXPECT_EQ(pipeline ? 2u : capacity, get_hash_join_fragment_num_tuples(info));
    EXPECT_EQ(2 * capacity,
              get_hash_join_table_slot_count(info, Data_Namespace::CPU_LEVEL));
    ColumnarResults cols(owner,
                         *result,
                         2,
                         {result->getColType(0), result->getColType(1)},
                         Executor::UNITARY_EXECUTOR_ID,
                         0);
    EXPECT_EQ(2u, cols.size());
  }
}

TEST(JoinReordering, SparseGroupCountChangesOnlyTheOptInPermutation) {
  const auto qr = QR::get();
  const auto cpu = ExecutorDeviceType::CPU;
  qr->runDDLStatement("CREATE TABLE sparse_order (k INT NOT NULL);");
  ScopeGuard restore = [qr, pipeline = g_enable_result_reduction_pipeline] {
    g_enable_result_reduction_pipeline = pipeline;
    qr->runDDLStatement("DROP TABLE sparse_order;");
  };
  qr->runSQL("INSERT INTO sparse_order VALUES (1), (16);", cpu);
  auto sparse = qr->runSQL("SELECT k, COUNT(*) FROM sparse_order GROUP BY k;", cpu);
  ASSERT_EQ(2u, sparse->rowCount());
  ASSERT_GT(sparse->entryCount(), 4u);
  std::vector<InputTableInfo> inputs(2);
  auto& frag = inputs[0].info.fragments.emplace_back();
  frag.resultSet = sparse.get();
  frag.resultSetMutex = std::make_shared<std::mutex>();
  inputs[1].info.setPhysicalNumTuples(4);
  auto a = std::make_shared<Analyzer::ColumnVar>(
      SQLTypeInfo{kINT, true}, shared::ColumnKey{0, 0, 0}, 0);
  auto b = std::make_shared<Analyzer::ColumnVar>(
      SQLTypeInfo{kINT, true}, shared::ColumnKey{1, 1, 1}, 1);
  auto condition = std::make_shared<Analyzer::BinOper>(kINT, kGT, kONE, a, b);
  JoinQualsPerNestingLevel quals{{{condition}, JoinType::INNER}};
  for (bool pipeline : {false, true}) {
    g_enable_result_reduction_pipeline = pipeline;
    EXPECT_EQ((pipeline ? std::vector<size_t>{1, 0} : std::vector<size_t>{0, 1}),
              get_node_input_permutation(quals, inputs, nullptr));
  }
}

TEST(SparseArrowDictionary, StoredAndTransientIdsAcrossSegments) {
  ScopeGuard restore = [pipeline = g_enable_result_reduction_pipeline] {
    g_enable_result_reduction_pipeline = pipeline;
  };
  constexpr size_t n = 10017;  // Above the parallel collection threshold.
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  const shared::StringDictKey key{-1, 7};
  auto dict =
      std::make_shared<StringDictionary>(key, "", /*isTemp=*/true, /*recover=*/false);
  dict->getOrAdd("unused");
  const int32_t stored = dict->getOrAdd("stored");
  auto* proxy = owner->addStringDict(dict, key, dict->storageEntryCount());
  const int32_t transient = proxy->getOrAddTransient(std::string_view{"transient"});
  ASSERT_GE(stored, 0);
  ASSERT_LT(transient, -1);
  const int32_t null_id = inline_int_null_value<int32_t>();
  SQLTypeInfo text(kTEXT, false);
  text.set_compression(kENCODING_DICT);
  text.set_comp_param(key.dict_id);
  text.setStringDictKey(key);
  text.set_size(4);
  const TargetInfo target{false, kMIN, text, SQLTypeInfo(kNULLT), false, false};
  QueryMemoryDescriptor desc(QueryDescriptionType::Projection, 0, 0, false, {8});
  desc.setEntryCount(n);
  desc.setAvailableCpuThreads(2);
  desc.addColSlotInfo({{4, 8}});
  desc.addColSlotInfo({{4, 8}});
  desc.addColSlotInfo({{4, 8}});
  auto rows = std::make_shared<ResultSet>(std::vector<TargetInfo>{target, target, target},
                                          ExecutorDeviceType::CPU,
                                          desc,
                                          owner,
                                          0,
                                          0);
  auto* buffer = rows->allocateStorage()->getUnderlyingBuffer();
  for (size_t r = 0; r < n; ++r) {
    auto* row = buffer + r * desc.getRowSize();
    write_int(row, r, 8);
    write_int(row + desc.getColOffInBytes(0), r % 2 ? transient : stored, 8);
    write_int(row + desc.getColOffInBytes(1), r % 3 ? stored : null_id, 8);
    write_int(row + desc.getColOffInBytes(2), transient, 8);
  }
  for (const bool pipeline : {false, true}) {
    SCOPED_TRACE(pipeline);
    g_enable_result_reduction_pipeline = pipeline;
    const auto pairs = rows->getUniqueStringsForDictEncodedTargetCols({1, 0});
    ASSERT_EQ(2u, pairs.size());
    for (size_t i = 0; i < pairs.size(); ++i) {
      const auto& [ids, strings] = pairs[i];
      ASSERT_EQ(i ? 2u : 1u, ids.size());
      ASSERT_EQ(ids.size(), strings.size());
      std::map<int32_t, std::string> expected{{stored, "stored"}};
      if (i) {
        expected.emplace(transient, "transient");
      }
      for (size_t j = 0; j < ids.size(); ++j) {
        ASSERT_EQ(1u, expected.count(ids[j]));
        EXPECT_EQ(expected.at(ids[j]), strings[j]);
        expected.erase(ids[j]);
      }
      EXPECT_TRUE(expected.empty());
    }
    // Force three sparse builders with a worker allowance of two.
    ArrowResultSetConverter converter(rows,
                                      nullptr,
                                      ExecutorDeviceType::CPU,
                                      0,
                                      {"a", "b", "c"},
                                      -1,
                                      ArrowTransport::WIRE,
                                      std::numeric_limits<size_t>::max(),
                                      0.0);
    const auto batch = converter.convertToArrow();
    ASSERT_EQ(static_cast<int64_t>(n), batch->num_rows());
    for (int c = 0; c < 3; ++c) {
      const auto col =
          std::dynamic_pointer_cast<arrow::DictionaryArray>(batch->column(c));
      ASSERT_TRUE(col);
      const auto values =
          std::dynamic_pointer_cast<arrow::StringArray>(col->dictionary());
      ASSERT_TRUE(values);
      ASSERT_EQ(c ? 1 : 2, values->length());
      for (size_t r = 0; r < n; ++r) {
        const bool is_null = c == 1 && r % 3 == 0;
        ASSERT_EQ(is_null, col->IsNull(r));
        if (!is_null) {
          const auto idx = col->GetValueIndex(r);
          ASSERT_GE(idx, 0);
          ASSERT_LT(idx, values->length());
          ASSERT_EQ(c == 2 || (c == 0 && r % 2) ? "transient" : "stored",
                    values->GetString(idx));
        }
      }
    }
  }
}

TEST(Sort, StoredDictionaryKeysAcrossAppendedProjections) {
  const ScopeGuard restore = [enabled = g_enable_materialized_dictionary_sort,
                              pipeline = g_enable_result_reduction_pipeline] {
    g_enable_materialized_dictionary_sort = enabled;
    g_enable_result_reduction_pipeline = pipeline;
  };
  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  const shared::StringDictKey key{-1, 7};
  auto dict = std::make_shared<StringDictionary>(key, "", true, false);
  const auto zulu = dict->getOrAdd("zulu");
  const auto alpha = dict->getOrAdd("alpha");
  const auto mike = dict->getOrAdd("mike");
  ASSERT_LT(zulu, alpha);
  ASSERT_LT(alpha, mike);
  const std::array<int32_t, 3> lexical_ids{alpha, mike, zulu};
  owner->addStringDict(dict, key, dict->storageEntryCount());
  const auto hidden = dict->getOrAdd("hidden");
  SQLTypeInfo text(kTEXT, false);
  text.set_compression(kENCODING_DICT);
  text.set_comp_param(key.dict_id);
  text.setStringDictKey(key);
  text.set_size(4);
  for (bool columnar : {false, true}) {
    const int8_t width = columnar ? 4 : 8;
    const auto make = [&](size_t first,
                          size_t n,
                          const SQLTypeInfo& type,
                          int32_t special,
                          bool lazy = false) {
      const TargetInfo target{false, kMIN, type, SQLTypeInfo(kNULLT), false, false};
      QueryMemoryDescriptor desc(QueryDescriptionType::Projection, 0, 0, false, {8});
      desc.setEntryCount(n);
      desc.setOutputColumnar(columnar);
      desc.addColSlotInfo({{4, width}});
      auto* source = lazy ? owner->allocate(n * sizeof(int32_t), 0) : nullptr;
      const std::vector<TargetInfo> targets{target};
      auto rows = lazy ? std::make_unique<ResultSet>(
                             targets,
                             std::vector<ColumnLazyFetchInfo>{
                                 {true, 0, type, LazyRowId::StorageLocal}},
                             std::vector<std::vector<const int8_t*>>{{source}},
                             ColumnBufferLayouts{},
                             std::vector<std::vector<int64_t>>{{0}},
                             std::vector<int64_t>{int64_t(n)},
                             ExecutorDeviceType::CPU,
                             0,
                             0,
                             desc,
                             owner,
                             0,
                             0)
                       : std::make_unique<ResultSet>(
                             targets, ExecutorDeviceType::CPU, desc, owner, 0, 0);
      auto* buffer = rows->allocateStorage({0})->getUnderlyingBuffer();
      for (size_t i = 0; i < n; ++i) {
        const auto row = first + i;
        write_int(buffer + i * (columnar ? 8 : desc.getRowSize()),
                  i == 1 ? EMPTY_KEY_64 : int64_t(row),
                  8);
        const auto id = i == 0 ? special : lexical_ids[row % 3];
        if (lazy) {
          write_int(source + (n - i - 1) * sizeof(int32_t), id, 4);
        }
        write_int(buffer + desc.getColOffInBytes(0) +
                      i * (columnar ? width : desc.getRowSize()),
                  lazy ? int64_t(n - i - 1) : id,
                  width);
      }
      return rows;
    };
    for (bool pipeline : {false, true}) {
      g_enable_result_reduction_pipeline = pipeline;
      for (bool enabled : {false, true}) {
        g_enable_materialized_dictionary_sort = enabled;
        for (bool descending : {false, true}) {
          // Exercise compact local ranks and the parallel permutation initializer.
          for (size_t n : {12001u, 51001u}) {
            const bool lazy = !columnar && n == 51001;
            const std::list<Analyzer::OrderEntry> order{{1, descending, false}};
            for (bool with_null : {false, true}) {
              SCOPED_TRACE(::testing::Message()
                           << columnar << "/" << pipeline << "/" << enabled << "/"
                           << descending << "/" << with_null << "/" << n);
              auto rows = make(0, n, text, alpha, lazy);
              auto tail =
                  make(n, n, text, with_null ? NULL_INT : lexical_ids[n % 3], lazy);
              rows->append(*tail);
              {
                // Observe dispatch through the general sort's existing timer, not
                // elapsed time. A detached fast path would always enter it.
                auto ids = logger::thread_local_ids().setNewThreadId();
                const ScopeGuard reset = [old = g_enable_debug_timer] {
                  g_enable_debug_timer = old;
                };
                g_enable_debug_timer = true;
                auto trace = DEBUG_TIMER("projection sort");
                rows->sort(order, 0, ExecutorDeviceType::CPU, executor.get());
                const auto events = trace.stopAndGetJson();
                ASSERT_FALSE(events.empty());
                ASSERT_EQ(!enabled || with_null,
                          events.find("topPermutationImpl") != std::string::npos);
              }
              const auto check_order = [&](const Permutation& perm) {
                ASSERT_EQ(2 * n - 2, perm.size());
                std::vector<bool> seen(2 * n);
                for (size_t i = 0; i < perm.size(); ++i) {
                  const auto row = perm[i];
                  ASSERT_LT(row, seen.size());
                  ASSERT_NE(1u, row % n);
                  ASSERT_FALSE(seen[row]);
                  seen[row] = true;
                  if (with_null && i == perm.size() - 1) {
                    ASSERT_EQ(n, row);
                  } else if (i) {
                    const auto prev = perm[i - 1] % 3;
                    ASSERT_TRUE(descending ? prev >= row % 3 : prev <= row % 3);
                  }
                }
              };
              const auto& sorted = rows->getPermutationBuffer();
              check_order(sorted);
              if (enabled) {
                // Prove admission and the actual ordering independently of fallback.
                auto copy = sorted;
                std::reverse(copy.begin(), copy.end());
                ASSERT_EQ(!with_null,
                          rows->sortWithMaterializedDictionaryKey(
                              order, PermutationView(copy.data(), copy.size())));
                if (with_null) {
                  ASSERT_TRUE(std::equal(copy.begin(), copy.end(), sorted.rbegin()));
                } else {
                  check_order(copy);
                }
              }
            }
          }
        }
      }
    }
    // Only check eligibility for out-of-generation and foreign dictionary IDs.
    // They must never be compared using the first buffer's ranks.
    const auto declines = [&](const SQLTypeInfo& type, int32_t id) {
      constexpr size_t n = 12001;
      auto rows = make(0, n, text, alpha);
      auto tail = make(n, n, type, id);
      rows->append(*tail);
      const std::list<Analyzer::OrderEntry> order{{1, false, false}};
      rows->initMaterializedSortBuffers(order, false);
      Permutation perm;
      for (size_t i = 0; i < 2 * n; ++i) {
        if (i % n != 1) {
          perm.push_back(i);
        }
      }
      const auto before = perm;
      ASSERT_FALSE(rows->sortWithMaterializedDictionaryKey(
          order, PermutationView(perm.data(), perm.size())));
      ASSERT_EQ(before, perm);
    };
    declines(text, -2);
    declines(text, hidden);
    auto not_null = text;
    not_null.set_notnull(true);
    declines(not_null, NULL_INT);
    auto other = text;
    other.set_comp_param(8);
    other.setStringDictKey({-1, 8});
    declines(other, alpha);
  }
}

TEST(Sort, DirectDictionaryPermutation) {
  ScopeGuard restore = [direct = g_enable_direct_dictionary_sort,
                        materialize = g_enable_materialized_dictionary_sort,
                        pipeline = g_enable_result_reduction_pipeline,
                        parallel = g_enable_stringdict_parallel_sort] {
    g_enable_direct_dictionary_sort = direct;
    g_enable_materialized_dictionary_sort = materialize;
    g_enable_result_reduction_pipeline = pipeline;
    g_enable_stringdict_parallel_sort = parallel;
  };
  g_enable_materialized_dictionary_sort = true;
  g_enable_result_reduction_pipeline = true;
  g_enable_stringdict_parallel_sort = true;
  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  const shared::StringDictKey key{-1, 7};
  auto dict = std::make_shared<StringDictionary>(key, "", true, false);
  const auto z = dict->getOrAdd("z");
  const auto a = dict->getOrAdd("a");
  const auto wide = dict->getOrAdd(std::string(64, 'x'));
  // Exercise the production local-sort cost gate, without a test-only override.
  constexpr size_t n = 100001;
  for (size_t i = 0; i < 26 * n; ++i) {
    dict->getOrAdd(std::to_string(i));
  }
  owner->addStringDict(dict, key, dict->storageEntryCount());
  SQLTypeInfo text(kTEXT, false);
  text.set_compression(kENCODING_DICT);
  text.set_comp_param(key.dict_id);
  text.setStringDictKey(key);
  text.set_size(4);
  const TargetInfo target{false, kMIN, text, SQLTypeInfo(kNULLT), false, false};
  QueryMemoryDescriptor desc(QueryDescriptionType::Projection, 0, 0, false, {8});
  desc.setEntryCount(n);
  desc.addColSlotInfo({{4, 8}});
  for (const bool desc_order : {false, true}) {
    const std::list<Analyzer::OrderEntry> order{{1, desc_order, false}};
    for (const auto last : {z, wide, NULL_INT}) {
      const auto id = [&](size_t i) { return i == n - 1 ? last : i % 2 ? a : z; };
      std::vector<int32_t> reference;
      for (const bool direct : {false, true}) {
        g_enable_direct_dictionary_sort = direct;
        ResultSet rows({target}, ExecutorDeviceType::CPU, desc, owner, 0, 0);
        auto* buffer = rows.allocateStorage({0})->getUnderlyingBuffer();
        for (size_t i = 0; i < n; ++i) {
          auto* row = buffer + i * desc.getRowSize();
          write_int(row, i, 8);
          write_int(row + desc.getColOffInBytes(0), id(i), 8);
        }
        if (direct) {
          Permutation perm(n);
          std::iota(perm.begin(), perm.end(), 0);
          const auto before = perm;
          ASSERT_EQ(last == z,
                    rows.sortWithMaterializedDictionaryKey(
                        order, PermutationView(perm.data(), n), true));
          if (last != z) {
            EXPECT_TRUE(perm == before);
          } else {
            EXPECT_EQ(id(perm.front()), desc_order ? z : a);
          }
        }
        rows.sort(order, 0, ExecutorDeviceType::CPU, executor.get());
        const auto& perm = rows.getPermutationBuffer();
        ASSERT_EQ(n, perm.size());
        std::vector<bool> seen(n);
        for (size_t i = 0; i < n; ++i) {
          ASSERT_LT(perm[i], n);
          ASSERT_FALSE(seen[perm[i]]);
          seen[perm[i]] = true;
          if (direct) {
            ASSERT_EQ(reference[i], id(perm[i]));
          } else {
            reference.push_back(id(perm[i]));
          }
        }
      }
    }
  }
}

TEST(Sort, DictionaryProjectionAcrossFragments) {
  auto* qr = QR::get();
  const auto cpu = ExecutorDeviceType::CPU;
  const ScopeGuard restore = [qr, saved = g_enable_materialized_dictionary_sort] {
    g_enable_materialized_dictionary_sort = saved;
    qr->runDDLStatement("DROP TABLE IF EXISTS dict_sort_fragments;");
  };
  qr->runDDLStatement("DROP TABLE IF EXISTS dict_sort_fragments;");
  qr->runDDLStatement(
      "CREATE TABLE dict_sort_fragments (id INT, s TEXT ENCODING DICT(32)) WITH "
      "(fragment_size=8000);");
  // Establish reverse lexical ID order independently of the parallel import.
  qr->runSQL("INSERT INTO dict_sort_fragments VALUES (-2,'beta');", cpu);
  constexpr int n = 24000;
  TestHelpers::TempFile csv;
  for (int i = 0; i < n; ++i) {
    csv << i << (i % 2 ? ",beta\n" : ",alpha\n");
  }
  csv.close();
  qr->runDDLStatement("COPY dict_sort_fragments FROM '" + csv.path() +
                      "' WITH (header='false');");
  qr->runSQL("INSERT INTO dict_sort_fragments VALUES (-1,NULL);", cpu);
  for (bool enabled : {false, true}) {
    g_enable_materialized_dictionary_sort = enabled;
    for (bool expression : {false, true}) {
      auto rows = qr->runSQL(
          expression ? "SELECT id, CASE WHEN id = 0 THEN 'zulu' ELSE s END AS k FROM "
                       "dict_sort_fragments WHERE id >= -1 ORDER BY k DESC NULLS FIRST;"
                     : "SELECT id, s FROM dict_sort_fragments WHERE id >= 0 ORDER BY s "
                       "DESC NULLS FIRST;",
          cpu);
      ASSERT_EQ(size_t(n + expression), rows->rowCount());
      std::vector<bool> seen(n + 1);
      for (int i = 0; i < n + expression; ++i) {
        const auto id = v<int64_t>(rows->getNextRow(true, false).at(0));
        ASSERT_GE(id, expression ? -1 : 0);
        ASSERT_LT(id, n);
        ASSERT_FALSE(seen[id + 1]);
        seen[id + 1] = true;
        if (expression && i < 2) {
          ASSERT_EQ(i - 1, id);
        } else {
          ASSERT_EQ(i < n / 2 + (expression ? 2 : 0), id % 2 == 1);
        }
      }
    }
  }
}

TEST(Sort, EmptyDictionaryEncodingsTieBeforeSecondaryKey) {
  const ScopeGuard restore = [saved = g_enable_result_reduction_pipeline] {
    g_enable_result_reduction_pipeline = saved;
  };
  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  const shared::StringDictKey key{-1, 7};
  auto dict = std::make_shared<StringDictionary>(key, "", true, false);
  const auto alpha = dict->getOrAdd("alpha");
  const auto zulu = dict->getOrAdd("zulu");
  auto* proxy = owner->addStringDict(dict, key, dict->storageEntryCount());
  const auto empty_id = proxy->getOrAddTransient(std::string_view{""});
  ASSERT_LT(empty_id, -1);
  ASSERT_NE(NULL_INT, empty_id);
  SQLTypeInfo text(kTEXT, true);
  text.set_compression(kENCODING_DICT);
  text.set_comp_param(key.dict_id);
  text.setStringDictKey(key);
  text.set_size(4);
  const TargetInfo target{false, kMIN, text, SQLTypeInfo(kNULLT), false, false};
  QueryMemoryDescriptor desc(QueryDescriptionType::Projection, 0, 0, false, {8});
  desc.setEntryCount(2);
  desc.addColSlotInfo({{4, 8}});
  desc.addColSlotInfo({{4, 8}});
  for (const bool pipeline : {false, true}) {
    g_enable_result_reduction_pipeline = pipeline;
    for (const bool descending : {false, true}) {
      ResultSet rows({target, target}, ExecutorDeviceType::CPU, desc, owner, 0, 0);
      auto* buffer = rows.allocateStorage()->getUnderlyingBuffer();
      for (size_t i = 0; i < 2; ++i) {
        auto* row = buffer + i * desc.getRowSize();
        write_int(row, i, 8);
        write_int(row + desc.getColOffInBytes(0), i ? empty_id : NULL_INT, 8);
        write_int(row + desc.getColOffInBytes(1), i ? alpha : zulu, 8);
      }
      rows.sort({{1, descending, true}, {2, false, false}},
                0,
                ExecutorDeviceType::CPU,
                executor.get());
      // Both encodings sort as empty text, so the secondary key decides.
      EXPECT_EQ((Permutation{1, 0}), rows.getPermutationBuffer());
    }
  }
}

TEST(SparseArrowDictionary, StoredEmptyTextSurvivesBothDictionaryBuilders) {
  auto qr = QR::get();
  qr->runDDLStatement(
      "CREATE TABLE arrow_nn_empty (id INT, s TEXT NOT NULL ENCODING DICT(32));");
  ScopeGuard cleanup = [qr] { qr->runDDLStatement("DROP TABLE arrow_nn_empty;"); };
  qr->runSQL("INSERT INTO arrow_nn_empty VALUES (1,'b'),(2,''),(3,'a'),(4,'');",
             ExecutorDeviceType::CPU);
  const auto rows =
      qr->runSQL("SELECT s FROM arrow_nn_empty ORDER BY id;", ExecutorDeviceType::CPU);
  for (const bool bulk : {false, true}) {
    ArrowResultSetConverter converter(rows,
                                      nullptr,
                                      ExecutorDeviceType::CPU,
                                      0,
                                      {"s"},
                                      -1,
                                      ArrowTransport::WIRE,
                                      bulk ? 0 : std::numeric_limits<size_t>::max(),
                                      1.0);
    const auto batch = converter.convertToArrow();
    ASSERT_TRUE(batch->ValidateFull().ok());
    const auto col = std::dynamic_pointer_cast<arrow::DictionaryArray>(batch->column(0));
    ASSERT_TRUE(col);
    ASSERT_EQ(4, col->length());
    EXPECT_EQ(0, col->null_count());
    const auto dict = std::dynamic_pointer_cast<arrow::StringArray>(col->dictionary());
    ASSERT_TRUE(dict);
    const std::vector<std::string> expected{"b", "", "a", ""};
    for (int i = 0; i < 4; ++i) {
      EXPECT_EQ(expected[i], dict->GetString(col->GetValueIndex(i)));
    }
  }
}

TEST(SparseArrowDictionary, DistinctArrayElements) {
  auto qr = QR::get();
  qr->runDDLStatement("CREATE TABLE sparse_array_ids (a TEXT[] ENCODING DICT(32));");
  ScopeGuard cleanup = [qr, pipeline = g_enable_result_reduction_pipeline] {
    g_enable_result_reduction_pipeline = pipeline;
    qr->runDDLStatement("DROP TABLE sparse_array_ids;");
  };
  for (const auto values : {"{'x', NULL, 'x'}", "{}", "NULL", "{'y', 'x'}"}) {
    qr->runSQL("INSERT INTO sparse_array_ids VALUES (" + std::string(values) + ");",
               ExecutorDeviceType::CPU);
  }
  auto rows = qr->runSQL("SELECT a FROM sparse_array_ids;", ExecutorDeviceType::CPU);
  auto* proxy = rows->getStringDictionaryProxy(rows->getColType(0).getStringDictKey());
  ASSERT_NE(nullptr, proxy);
  for (const bool pipeline : {false, true}) {
    g_enable_result_reduction_pipeline = pipeline;
    const auto [ids, strings] = rows->getUniqueStringsForDictEncodedTargetCol(0);
    ASSERT_EQ(2u, ids.size());
    ASSERT_EQ(2u, strings.size());
    EXPECT_EQ((std::set<std::string>{"x", "y"}),
              (std::set<std::string>{strings.begin(), strings.end()}));
    for (size_t i = 0; i < ids.size(); ++i) {
      EXPECT_EQ(proxy->getIdOfString(strings[i]), ids[i]);
    }
  }
}

TEST(SortedInputCache, IdentityIncludesLogicalOrderAndSlice) {
  const auto key = [](std::list<Analyzer::OrderEntry> entries,
                      std::optional<size_t> limit,
                      size_t offset = 0,
                      SortAlgorithm algorithm = SortAlgorithm::Default) {
    return QueryPlanDagExtractor::applyLimitClauseToCacheKey(
        123, SortInfo(entries, algorithm, limit, offset));
  };
  const Analyzer::OrderEntry asc(1, false, false);
  const Analyzer::OrderEntry secondary(2, false, false);
  const auto top = key({asc}, 1);
  EXPECT_EQ(top, key({asc}, 1, 0, SortAlgorithm::StreamingTopN));
  EXPECT_NE(top, key({{1, true, false}}, 1));
  EXPECT_NE(top, key({{1, false, true}}, 1));
  EXPECT_NE(top, key({secondary}, 1));
  EXPECT_NE(key({asc, secondary}, 1), key({secondary, asc}, 1));
  EXPECT_NE(top, key({asc}, 1, 1));
  EXPECT_NE(top, key({asc}, 2));
  EXPECT_NE(key({}, std::nullopt), key({}, 0));
}

TEST(SortedInputCache, RetainsOppositeTopRowsIndependently) {
  ScopeGuard restore = [recycler = g_enable_data_recycler,
                        results = g_use_query_resultset_cache,
                        chunks = g_use_chunk_metadata_cache,
                        pushdown = g_enable_filter_push_down] {
    g_enable_data_recycler = recycler;
    g_use_query_resultset_cache = results;
    g_use_chunk_metadata_cache = chunks;
    g_enable_filter_push_down = pushdown;
  };
  g_enable_data_recycler = g_use_query_resultset_cache = g_use_chunk_metadata_cache =
      true;
  g_enable_filter_push_down = false;
  auto* qr = QR::get();
  const auto dt = ExecutorDeviceType::CPU;
  qr->runDDLStatement("DROP TABLE IF EXISTS sorted_input_cache;");
  qr->runDDLStatement("CREATE TABLE sorted_input_cache(k INT);");
  ScopeGuard cleanup = [qr] { qr->runDDLStatement("DROP TABLE sorted_input_cache;"); };
  qr->runSQL("INSERT INTO sorted_input_cache VALUES(4),(9),(2),(NULL),(9);", dt);
  std::map<bool, QueryPlanHash> keys;
  for (bool desc : {true, false, true, false}) {
    const auto result = qr->runSQL(
        std::string("SELECT /*+ keep_result */ k FROM sorted_input_cache ORDER BY k ") +
            (desc ? "DESC" : "ASC") + " NULLS LAST LIMIT 1;",
        dt);
    ASSERT_EQ(size_t(1), result->rowCount());
    const auto row = result->getNextRow(false, false);
    ASSERT_EQ(size_t(1), row.size());
    EXPECT_EQ(desc ? 9 : 2, v<int64_t>(row.front()));
    const auto key = result->getQueryPlanHash();
    ASSERT_NE(EMPTY_HASHED_PLAN_DAG_KEY, key);
    auto& recycler = qr->getExecutor()->getResultSetRecyclerHolder();
    ASSERT_TRUE(recycler.hasCachedQueryResultSet(key));
    Fragmenter_Namespace::FragmentInfo fragment;
    fragment.resultSet = result.get();
    fragment.resultSetMutex = std::make_shared<std::mutex>();
    const auto& metadata = fragment.getChunkMetadataMap();
    ASSERT_TRUE(metadata.count(0));
    const auto& col = *metadata.at(0);
    EXPECT_EQ(desc ? 9 : 2, extract_min_stat_int_type(col.chunkStats, col.sqlType));
    EXPECT_EQ(desc ? 9 : 2, extract_max_stat_int_type(col.chunkStats, col.sqlType));
    const auto cached = recycler.getCachedChunkMetadata(key);
    ASSERT_TRUE(cached);
    EXPECT_EQ(metadata.at(0), cached->at(0));
    EXPECT_EQ(keys.emplace(desc, key).first->second, key);
  }
  EXPECT_NE(keys.at(false), keys.at(true));
}

TEST(TemporaryColumnRange, CountMetadataFollowsNativeResultSchema) {
  const auto restore = ScopeGuard([width = g_bigint_count,
                                   recycler = g_enable_data_recycler,
                                   results = g_use_query_resultset_cache,
                                   chunks = g_use_chunk_metadata_cache,
                                   pushdown = g_enable_filter_push_down] {
    g_bigint_count = width;
    g_enable_data_recycler = recycler;
    g_use_query_resultset_cache = results;
    g_use_chunk_metadata_cache = chunks;
    g_enable_filter_push_down = pushdown;
  });
  g_enable_data_recycler = g_use_query_resultset_cache = g_use_chunk_metadata_cache =
      true;
  g_enable_filter_push_down = false;
  auto* qr = QR::get();
  const auto dt = ExecutorDeviceType::CPU;
  qr->runDDLStatement("DROP TABLE IF EXISTS temp_count_range;");
  qr->runDDLStatement("CREATE TABLE temp_count_range(k INT, v INT);");
  ScopeGuard cleanup = [&] { qr->runDDLStatement("DROP TABLE temp_count_range;"); };
  qr->runSQL("INSERT INTO temp_count_range VALUES(1,NULL),(2,7),(3,7),(3,9);", dt);
  QueryPlanHash narrow_key = EMPTY_HASHED_PLAN_DAG_KEY;
  QueryPlanHash sum_key = EMPTY_HASHED_PLAN_DAG_KEY;
  for (const bool wide : {false, true, false}) {
    SCOPED_TRACE(wide);
    g_bigint_count = wide;
    const auto sum = qr->runSQL("SELECT k,SUM(v) FROM temp_count_range GROUP BY k;", dt);
    ASSERT_NE(EMPTY_HASHED_PLAN_DAG_KEY, sum->getQueryPlanHash());
    if (sum_key == EMPTY_HASHED_PLAN_DAG_KEY) {
      sum_key = sum->getQueryPlanHash();
    }
    EXPECT_EQ(sum_key, sum->getQueryPlanHash());
    const auto result =
        qr->runSQL("SELECT k,COUNT(v) FROM temp_count_range GROUP BY k;", dt);
    const auto key = result->getQueryPlanHash();
    ASSERT_NE(EMPTY_HASHED_PLAN_DAG_KEY, key);
    if (narrow_key == EMPTY_HASHED_PLAN_DAG_KEY) {
      narrow_key = key;
    } else {
      EXPECT_EQ(wide, key != narrow_key);
    }
    Fragmenter_Namespace::FragmentInfo fragment;
    fragment.resultSet = result.get();
    fragment.resultSetMutex = std::make_shared<std::mutex>();
    const auto& map = fragment.getChunkMetadataMap();
    ASSERT_TRUE(map.count(1));
    const auto& count = *map.at(1);
    const auto type = wide ? kBIGINT : kINT;
    ASSERT_EQ(type, result->getColType(1).get_type());
    ASSERT_EQ(type, count.sqlType.get_type());
    EXPECT_EQ(0, extract_min_stat_int_type(count.chunkStats, count.sqlType));
    EXPECT_EQ(2, extract_max_stat_int_type(count.chunkStats, count.sqlType));
    auto cached =
        qr->getExecutor()->getResultSetRecyclerHolder().getCachedChunkMetadata(key);
    ASSERT_TRUE(cached);
    EXPECT_EQ(map.at(1), cached->at(1));
  }
}

TEST(TemporaryColumnRange, DefaultBooleanUsesObservedBounds) {
  ScopeGuard restore = [saved = g_enable_result_reduction_pipeline] {
    g_enable_result_reduction_pipeline = saved;
  };
  const auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  const SQLTypeInfo ti(kBOOLEAN, true);
  const Analyzer::ColumnVar column(ti, {0, -1, 0}, 0);
  InputTableInfo table{{0, -1}, {}};
  table.info.setPhysicalNumTuples(1);
  auto& fragment = table.info.fragments.emplace_back();
  fragment.setPhysicalNumTuples(1);
  auto meta = std::make_shared<ChunkMetadata>(ti, 1, 1);
  meta->fillChunkStats(int64_t(1), int64_t(1), false);
  fragment.setChunkMetadata(0, meta);
  for (bool pipeline : {false, true}) {
    g_enable_result_reduction_pipeline = pipeline;
    const auto range = getExpressionRange(&column, {table}, executor.get());
    ASSERT_EQ(ExpressionRangeType::Integer, range.getType());
    EXPECT_EQ(pipeline ? 0 : 1, range.getIntMin());
    EXPECT_EQ(1, range.getIntMax());
    EXPECT_FALSE(range.hasNulls());
  }
}

TEST(TemporaryColumnRange, EmptyInputCanContributeOuterJoinNulls) {
  const auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  const InputTableInfo table{{0, -1}, {}};
  for (const auto type : {kINT, kFLOAT, kDOUBLE}) {
    const Analyzer::ColumnVar column(SQLTypeInfo(type, false), {0, -1, 0}, 0);
    for (const bool null_extended : {false, true}) {
      const auto range =
          getLeafColumnRange(&column, {table}, executor.get(), null_extended);
      EXPECT_EQ(null_extended, range.hasNulls());
      if (type == kINT) {
        ASSERT_EQ(ExpressionRangeType::Integer, range.getType());
        EXPECT_LT(range.getIntMax(), range.getIntMin());
      } else {
        ASSERT_EQ(
            type == kFLOAT ? ExpressionRangeType::Float : ExpressionRangeType::Double,
            range.getType());
        EXPECT_LT(range.getFpMax(), range.getFpMin());
      }
    }
  }
}

TEST(TemporaryColumnRange, UsesProducerTypeAndRequiresCompleteBounds) {
  const SQLTypeInfo int_type(kINT, false);
  const SQLTypeInfo wide_type(kBIGINT, false);
  const auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  using Meta = std::shared_ptr<ChunkMetadata>;
  const auto chunk = [](const SQLTypeInfo& type, int64_t lo, int64_t hi, bool nulls) {
    auto meta = std::make_shared<ChunkMetadata>(type, 0, 0);
    meta->fillChunkStats(lo, hi, nulls);
    return meta;
  };
  const auto range = [&](const SQLTypeInfo& consumer,
                         std::initializer_list<Meta> inputs) {
    const Analyzer::ColumnVar column(consumer, {0, -1, 0}, 0);
    InputTableInfo table{{0, -1}, {}};
    table.info.setPhysicalNumTuples(inputs.size());
    for (const auto& meta : inputs) {
      auto& fragment = table.info.fragments.emplace_back();
      fragment.setPhysicalNumTuples(1);
      if (meta) {
        fragment.setChunkMetadata(0, meta);
      }
    }
    return getLeafColumnRange(&column, {table}, executor.get(), false);
  };
  const auto assert_int =
      [](const ExpressionRange& bounds, int64_t lo, int64_t hi, bool nulls) {
        ASSERT_EQ(ExpressionRangeType::Integer, bounds.getType());
        EXPECT_EQ(lo, bounds.getIntMin());
        EXPECT_EQ(hi, bounds.getIntMax());
        EXPECT_EQ(nulls, bounds.hasNulls());
      };

  const auto narrow = chunk(int_type, -7, 2, false);
  const auto wide = chunk(wide_type, 3, int64_t{1} << 34, false);
  const auto null_only = chunk(int_type, INT32_MAX, INT32_MIN, true);
  assert_int(range(wide_type, {narrow, wide}), -7, int64_t{1} << 34, false);
  assert_int(range(wide_type, {null_only, narrow}), -7, 2, true);
  assert_int(range(wide_type, {null_only}), 0, -1, true);
  EXPECT_EQ(ExpressionRangeType::Invalid, range(int_type, {wide}).getType());
  EXPECT_EQ(ExpressionRangeType::Invalid, range(wide_type, {nullptr, narrow}).getType());
  EXPECT_EQ(ExpressionRangeType::Invalid, range(wide_type, {narrow, nullptr}).getType());
  EXPECT_EQ(ExpressionRangeType::Invalid,
            range(wide_type, {narrow, chunk(int_type, 0, -1, true)}).getType());
  EXPECT_EQ(ExpressionRangeType::Invalid,
            range(wide_type, {chunk(int_type, INT32_MAX, INT32_MIN, false)}).getType());
  const SQLTypeInfo fp(kFLOAT, false);
  const auto fp_meta = std::make_shared<ChunkMetadata>(fp, 0, 1);
  fp_meta->fillChunkStats(1.25f, 3.75f, false);
  const auto fp_range = range(fp, {fp_meta});
  ASSERT_EQ(ExpressionRangeType::Float, fp_range.getType());
  EXPECT_EQ(1.25, fp_range.getFpMin());
  EXPECT_EQ(3.75, fp_range.getFpMax());
  EXPECT_EQ(ExpressionRangeType::Invalid, range(wide_type, {fp_meta}).getType());
}

TEST(TemporaryColumnRange, MixedProjectionHonorsNullabilityAndInterruptPolicy) {
  const auto executor = Executor::getExecutor(1);
  const SQLTypeInfo nullable_key(kINT, false), required_key(kINT, true);
  const std::vector<TargetInfo> targets{
      {false, kMIN, SQLTypeInfo(kTEXT, false), SQLTypeInfo(kNULLT), false, false},
      {false, kMIN, nullable_key, SQLTypeInfo(kNULLT), false, false},
      {false, kMIN, required_key, SQLTypeInfo(kNULLT), false, false}};
  const std::array<int32_t, 3> keys{-7, 9, INT32_MIN};
  const std::string label = "payload";
  QueryMemoryDescriptor desc(QueryDescriptionType::Projection, 0, 0, false, {8});
  desc.setEntryCount(keys.size());
  desc.addColSlotInfo({{8, 8}, {8, 8}});
  desc.addColSlotInfo({{4, 8}});
  desc.addColSlotInfo({{4, 8}});
  auto owner = std::make_shared<RowSetMemoryOwner>(65536, executor->getExecutorId());
  ResultSet rows(targets, ExecutorDeviceType::CPU, desc, owner, 0, 0);
  auto* buffer = rows.allocateStorage({0, 0, 0, 0})->getUnderlyingBuffer();
  for (size_t i = 0; i < keys.size(); ++i) {
    auto* row = buffer + i * desc.getRowSize();
    write_int(row, i, 8);
    write_int(row + desc.getColOffInBytes(0), reinterpret_cast<int64_t>(label.data()), 8);
    write_int(row + desc.getColOffInBytes(1), label.size(), 8);
    write_int(row + desc.getColOffInBytes(2), keys[i], 8);
    write_int(row + desc.getColOffInBytes(3), keys[i], 8);
  }
  ASSERT_EQ(keys.size(), rows.rowCount());
  ASSERT_FALSE(can_synthesize_fragment_bounds(rows));
  std::vector<InputTableInfo> inputs{{{0, -1}, {}}};
  auto& fragment = inputs.front().info.fragments.emplace_back();
  fragment.resultSet = &rows;
  fragment.resultSetMutex = std::make_shared<std::mutex>();
  fragment.setPhysicalNumTuples(keys.size());
  const auto range = [&](int col) {
    const Analyzer::ColumnVar key(rows.getColType(col), {0, -1, col}, 0);
    return getLeafColumnRange(&key, inputs, executor.get(), false);
  };
  // INT32_MIN cannot safely be discarded as a NULL from a NOT NULL key.
  EXPECT_EQ(ExpressionRangeType::Invalid, range(2).getType());

  const std::string session = "mixed-key-range", submitted = "submission";
  ScopeGuard restore = [&,
                        runtime = g_enable_runtime_query_interrupt,
                        nonkernel = g_enable_non_kernel_time_query_interrupt] {
    executor->clearQuerySessionStatus(session, submitted);
    g_enable_runtime_query_interrupt = runtime;
    g_enable_non_kernel_time_query_interrupt = nonkernel;
  };
  g_enable_runtime_query_interrupt = true;
  g_enable_non_kernel_time_query_interrupt = false;
  executor->enrollQuerySession(session,
                               "SELECT",
                               submitted,
                               executor->getExecutorId(),
                               QuerySessionStatus::RUNNING_QUERY_KERNEL);
  executor->interrupt(session, session);
  ASSERT_TRUE(executor->checkNonKernelTimeInterrupted());
  const auto bounds = range(1);
  ASSERT_EQ(ExpressionRangeType::Integer, bounds.getType());
  EXPECT_EQ(-7, bounds.getIntMin());
  EXPECT_EQ(9, bounds.getIntMax());
  EXPECT_TRUE(bounds.hasNulls());
  g_enable_non_kernel_time_query_interrupt = true;
  try {
    range(1);
    FAIL() << "Expected the marked session to interrupt the key scan";
  } catch (const QueryExecutionError& e) {
    EXPECT_TRUE(e.hasErrorCode(ErrorCode::INTERRUPTED));
  }
  EXPECT_FALSE(fragment.hasValidChunkMetadataMap());
}

TEST(ResultSet, RowwiseProjectionBufferSizeUsesFragmentCount) {
  constexpr size_t descriptor_entries = 99;
  QueryMemoryDescriptor desc(
      nullptr, descriptor_entries, QueryDescriptionType::Projection);
  desc.addColSlotInfo({std::make_tuple(int8_t(8), int8_t(8))});
  desc.addColSlotInfo({std::make_tuple(int8_t(8), int8_t(8))});
  ASSERT_FALSE(desc.didOutputColumnar());
  ASSERT_EQ(16U, desc.getRowSize());
  for (const auto device : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    EXPECT_EQ(0U, desc.getBufferSizeBytes(device, 0));
    EXPECT_EQ(48U, desc.getBufferSizeBytes(device, 3));
    EXPECT_EQ(112U, desc.getBufferSizeBytes(device, 7));
    EXPECT_EQ(1584U, desc.getBufferSizeBytes(device));
    EXPECT_THROW(desc.getBufferSizeBytes(device, std::numeric_limits<size_t>::max()),
                 std::overflow_error);
  }
}

TEST(Construct, Allocate) {
  std::vector<TargetInfo> target_infos;
  QueryMemoryDescriptor query_mem_desc;
  auto row_set_mem_owner = std::make_shared<RowSetMemoryOwner>(
      Executor::getArenaBlockSize(), Executor::UNITARY_EXECUTOR_ID);
  ResultSet result_set(
      target_infos, ExecutorDeviceType::CPU, query_mem_desc, row_set_mem_owner, 0, 0);
  result_set.allocateStorage();
}

TEST(ColSlotContext, SingleSlotIndexBeyondInt8) {
  QueryMemoryDescriptor descriptor;
  descriptor.addColSlotInfo({{8, 8}, {8, 8}});
  for (size_t i = 1; i <= 128; ++i) {
    descriptor.addColSlotInfo({{4, 8}});
    EXPECT_EQ(i + 1, descriptor.getSlotIndexForSingleSlotCol(i));
  }
}

TEST(ColumnarResults, DirectGroupCopyUsesReaderWidthsInBothModes) {
  const bool direct = g_enable_direct_columnarization;
  const bool pipeline = g_enable_result_reduction_pipeline;
  ScopeGuard restore = [&] {
    g_enable_direct_columnarization = direct;
    g_enable_result_reduction_pipeline = pipeline;
  };
  g_enable_direct_columnarization = true;
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  for (const bool enabled : {false, true}) {
    g_enable_result_reduction_pipeline = enabled;
    for (const auto kind : {QueryDescriptionType::GroupByPerfectHash,
                            QueryDescriptionType::GroupByBaselineHash}) {
      const auto check = [&](const SQLTypes type,
                             const int8_t slot_width,
                             const int8_t key_width,
                             const bool mapped_key,
                             const bool sample,
                             const bool expected) {
        SCOPED_TRACE(::testing::Message()
                     << "pipeline=" << enabled << " kind=" << static_cast<int>(kind)
                     << " type=" << type << " slot=" << int(slot_width)
                     << " key=" << int(key_width) << " mapped=" << mapped_key
                     << " sample=" << sample);
        QueryMemoryDescriptor desc(kind, 0, 1, false, {key_width});
        desc.setGroupColCompactWidth(key_width);
        const SQLTypeInfo ti{type, false};
        desc.addColSlotInfo({{static_cast<int8_t>(ti.get_size()), slot_width}});
        desc.setAllTargetGroupbyIndices({mapped_key ? 0 : -1});
        auto targets = generate_custom_agg_target_infos(
            {}, {sample ? kSAMPLE : kMIN}, {type}, {type});
        targets.front().is_agg = !mapped_key;
        ResultSet rows(targets, ExecutorDeviceType::CPU, desc, owner, 0, 0);
        const auto [logical, logical_count] = rows.getSupportedSingleSlotTargetBitmap();
        ASSERT_EQ(std::vector<bool>{!sample}, logical);
        EXPECT_EQ(static_cast<size_t>(!sample), logical_count);
        const auto [selected, count] = rows.getDirectGroupByCopyTargetBitmap(
            rows.getSlotIndicesForTargetIndices(), {ti});
        EXPECT_EQ(std::vector<bool>{expected}, selected);
        EXPECT_EQ(static_cast<size_t>(expected), count);
      };
      // Descriptor selection only: do not allocate or read these synthetic layouts.
      for (const int8_t width : {0, 1, 2, 3, 4, 8, 16}) {
        check(kINT,
              width,
              8,
              false,
              false,
              width == 1 || width == 2 || width == 4 || width == 8);
        check(kFLOAT, width, 8, false, false, width == 4 || width == 8);
      }
      check(kFLOAT, 8, 8, false, true, false);  // SAMPLE goes through the iterator.
      check(kINT, 0, 4, true, false, true);
      check(kFLOAT, 0, 8, true, false, true);
      if (kind == QueryDescriptionType::GroupByBaselineHash) {
        check(kFLOAT, 4, 4, true, false, false);
        check(kINT, 0, 2, true, false, false);
        check(kINT, 3, 8, true, false, true);  // Mapped key does not read that slot.
      }
    }
  }
}

TEST(ColumnarResults, DirectGroupCopyRequiresMatchingAppendedOrientations) {
  const bool direct = g_enable_direct_columnarization;
  ScopeGuard restore = [&] { g_enable_direct_columnarization = direct; };
  g_enable_direct_columnarization = true;
  const SQLTypeInfo type(kBIGINT);
  const std::vector<TargetInfo> targets{
      {true, kCOUNT, type, SQLTypeInfo(kNULLT), true, false}};
  for (const bool first_columnar : {false, true}) {
    for (const bool second_columnar : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "first_columnar=" << first_columnar
                                        << " second_columnar=" << second_columnar);
      const auto make_rows = [&](const bool columnar, std::array<int64_t, 4>& data) {
        auto desc = perfect_hash_one_col_desc(targets, 8, 0, 1, {8});
        desc.setHasKeylessHash(false);
        desc.setOutputColumnar(columnar);
        data = columnar ? std::array<int64_t, 4>{0, 1, 2, 3}
                        : std::array<int64_t, 4>{0, 2, 1, 3};
        auto rows = std::make_unique<ResultSet>(
            targets, ExecutorDeviceType::CPU, desc, nullptr, 0, 0);
        rows->allocateStorage(reinterpret_cast<int8_t*>(data.data()), {0});
        return rows;
      };
      std::array<int64_t, 4> a, b;
      auto first = make_rows(first_columnar, a);
      auto second = make_rows(second_columnar, b);
      const auto selected = [&](const ResultSet& rows) {
        return rows.getDirectGroupByCopyTargetBitmap(
            rows.getSlotIndicesForTargetIndices(), {type});
      };
      const auto expected = [](const bool allow) {
        return std::make_tuple(std::vector<bool>{allow}, size_t{allow});
      };
      ASSERT_EQ(expected(true), selected(*first));
      ASSERT_EQ(expected(true), selected(*second));
      first->append(*second);
      ASSERT_EQ(size_t(4), first->entryCount());
      EXPECT_EQ(expected(first_columnar == second_columnar), selected(*first));
    }
  }
}

TEST(ColumnarResults, SegmentedCopyAtParallelThreshold) {
  ScopeGuard restore = [pipeline = g_enable_result_reduction_pipeline,
                        direct = g_enable_direct_columnarization] {
    g_enable_result_reduction_pipeline = pipeline;
    g_enable_direct_columnarization = direct;
  };
  g_enable_direct_columnarization = true;
  constexpr size_t threshold = 8 * 1024 * 1024 / sizeof(int64_t);
  const TargetInfo target{
      false, kMIN, SQLTypeInfo(kBIGINT), SQLTypeInfo(kNULLT), false, false, false};
  for (const auto count : {threshold - 1, threshold}) {
    std::vector<int64_t> expected(count);
    std::iota(expected.begin(), expected.end(), -static_cast<int64_t>(count / 2));
    for (const bool pipeline : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "entries=" << count << " pipeline=" << pipeline);
      g_enable_result_reduction_pipeline = pipeline;
      const auto make_segment = [&](std::vector<int64_t>& buffer,
                                    const size_t start,
                                    const size_t entries) {
        QueryMemoryDescriptor desc(QueryDescriptionType::Projection, 0, 0, false, {8});
        desc.setOutputColumnar(true);
        desc.setEntryCount(entries);
        desc.addColSlotInfo({{8, 8}});
        buffer.resize(std::max<size_t>(
            1, desc.getBufferSizeBytes(ExecutorDeviceType::CPU) / sizeof(int64_t)));
        auto rows = std::make_unique<ResultSet>(std::vector<TargetInfo>{target},
                                                ExecutorDeviceType::CPU,
                                                desc,
                                                nullptr,
                                                0,
                                                0);
        auto* data = reinterpret_cast<int8_t*>(buffer.data());
        rows->allocateStorage(data, {0});
        if (entries) {
          std::iota(buffer.begin(), buffer.begin() + entries, int64_t{0});
          std::memcpy(data + desc.getColOffInBytes(0),
                      expected.data() + start,
                      entries * sizeof(int64_t));
        }
        return rows;
      };
      std::vector<int64_t> first, empty, last;
      auto head = make_segment(first, 0, count / 3);
      auto middle = make_segment(empty, count / 3, 0);
      auto tail = make_segment(last, count / 3, count - count / 3);
      head->append(*middle);
      head->append(*tail);
      std::vector<int64_t> output(count, INT64_MAX);
      auto* dest = reinterpret_cast<int8_t*>(output.data());
      const auto bytes = count * sizeof(int64_t);
      EXPECT_THROW(head->copyColumnIntoBuffer(0, dest, bytes - 1), std::length_error);
      EXPECT_TRUE(std::all_of(
          output.begin(), output.end(), [](int64_t v) { return v == INT64_MAX; }));
      head->copyColumnIntoBuffer(0, dest, bytes);
      EXPECT_EQ(expected, output);
    }
  }
}

TEST(StorageMetadata, BoundedLayoutAndRangeLookup) {
  ColSlotContext slots;
  slots.addColumn({{1, 1}});
  slots.addColumn({{8, 8}});
  EXPECT_EQ(0u, slots.getColOnlyOffInBytes(0));
  EXPECT_EQ(8u, slots.getColOnlyOffInBytes(1));
  EXPECT_THROW(slots.getColOnlyOffInBytes(2), std::out_of_range);
  EXPECT_EQ(32u, slots.getTotalBytesOfColumnarBuffers(3));
  EXPECT_THROW(slots.getTotalBytesOfColumnarBuffers(std::numeric_limits<size_t>::max()),
               std::overflow_error);

  QueryMemoryDescriptor desc(QueryDescriptionType::Projection, 0, 0, false, {8});
  desc.addColSlotInfo({{1, 1}});
  desc.addColSlotInfo({{8, 8}});
  desc.setOutputColumnar(true);
  for (auto device : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    EXPECT_EQ(56u, desc.getBufferSizeBytes(device, 3));
    // Both data columns and the index fit separately, not their combined footprint.
    EXPECT_THROW(desc.getBufferSizeBytes(device, std::numeric_limits<size_t>::max() / 16),
                 std::overflow_error);
  }

  AggregatedColRange ranges;
  const PhysicalInput present{1, 2, 3};
  ranges.setColRange(present, ExpressionRange::makeIntRange(-7, 9, 0, false));
  auto range = ranges.getOptionalColRange(present);
  ASSERT_TRUE(range);
  EXPECT_EQ(-7, range->getIntMin());
  EXPECT_EQ(9, range->getIntMax());
  EXPECT_FALSE(ranges.getOptionalColRange({1, 2, 4}));
  // No physical range is registered for this temporary input.
  EXPECT_EQ(ExpressionRangeType::Invalid,
            QR::get()->getExecutor()->getColRange({1, -1, 0}).getType());
}

TEST(StorageMetadata, SupportedWireTypesAndEncodingsRoundTrip) {
  for (const SQLTypes type : {kINT, kDATE, kDOUBLE, kPOINT}) {
    EXPECT_EQ(type, thrift_to_type(type_to_thrift(SQLTypeInfo(type))));
  }
  const SQLTypeInfo fixed{kINT, 0, 0, false, kENCODING_FIXED, 16, kNULLT};
  EXPECT_EQ(kENCODING_FIXED, thrift_to_encoding(encoding_to_thrift(fixed)));
}

TEST(StorageMetadata, TemporaryColumnPhysicalTypeUsesIndexedMetadata) {
  const SQLTypeInfo wide(kBIGINT, false);
  const SQLTypeInfo integer(kINT, false);
  const SQLTypeInfo encoded{kINT, 0, 0, false, kENCODING_FIXED, 16, kNULLT};
  const std::vector<TargetInfo> targets{
      {false, kMIN, wide, SQLTypeInfo(kNULLT), false, false},
      {false, kMIN, integer, SQLTypeInfo(kNULLT), false, false}};
  ResultSet rows(
      targets, ExecutorDeviceType::CPU, QueryMemoryDescriptor(), nullptr, 0, 0);
  EXPECT_EQ(integer, rows.getPhysicalColType(1));

  rows.setTargetMetaInfo({{"a", wide}, {"b", integer, encoded}});
  EXPECT_EQ(wide, rows.getPhysicalColType(0));
  EXPECT_EQ(integer, rows.getColType(1));
  EXPECT_EQ(kENCODING_FIXED, rows.getPhysicalColType(1).get_compression());
  EXPECT_EQ(16, rows.getPhysicalColType(1).get_comp_param());
}

TEST(StorageMetadata, GeoWireSubtypeIsCheckedForSchemaAndPhysicalTypes) {
  TTypeInfo wire;
  wire.type = TDatumType::POINT;
  wire.encoding = TEncodingType::NONE;
  wire.scale = 4326;
  for (const auto subtype : {kGEOMETRY, kGEOGRAPHY}) {
    wire.precision = subtype;
    EXPECT_EQ(subtype == kGEOMETRY ? "GEOMETRY(POINT, 4326)" : "GEOGRAPHY(POINT, 4326)",
              thrift_to_name(wire));
    const auto physical = type_info_from_thrift(wire);
    EXPECT_EQ(kPOINT, physical.get_type());
    EXPECT_EQ(subtype, physical.get_subtype());
    EXPECT_EQ(4326, physical.get_output_srid());
  }

  // An in-range SQL enum is not necessarily a valid geospatial subtype.
  for (const int32_t invalid : {static_cast<int32_t>(kINT), -1}) {
    wire.precision = invalid;
    EXPECT_THROW(thrift_to_name(wire), std::invalid_argument);
    EXPECT_THROW(type_info_from_thrift(wire), std::invalid_argument);
  }
}

TEST(StorageMetadata, UnsupportedSqlTypeThrowsOnWireConversion) {
  EXPECT_THROW(type_to_thrift(SQLTypeInfo{}), std::invalid_argument);
}

TEST(ColSlotContext, EqualityRequiresMatchingVectorShapes) {
  ColSlotContext empty;
  ColSlotContext one_slot;
  one_slot.addColumn({std::make_tuple(int8_t{8}, int8_t{8})});

  EXPECT_NE(empty, one_slot);
  EXPECT_NE(one_slot, empty);
}

TEST(CountDistinctLayout, WirePreservesBucketAndDefaultsAbsentField) {
  const auto round_trip = [](const TCountDistinctDescriptor& sent) {
    auto buffer = std::make_shared<apache::thrift::transport::TMemoryBuffer>();
    apache::thrift::protocol::TBinaryProtocol protocol(buffer);
    sent.write(&protocol);
    TCountDistinctDescriptor received;
    received.read(&protocol);
    return received;
  };
  CountDistinctDescriptor bitmap{
      CountDistinctImplType::Bitmap, -12, 7, 64, false, ExecutorDeviceType::GPU, 64};
  for (int64_t bucket : {7, 0}) {
    bitmap.bucket_size = bucket;
    const auto received =
        round_trip(ThriftSerializers::count_distinct_descriptor_to_thrift(bitmap));
    ASSERT_TRUE(received.__isset.bucket_size);
    EXPECT_EQ(bitmap, ThriftSerializers::count_distinct_descriptor_from_thrift(received));
  }
  bitmap.bucket_size = 7;
  auto legacy = ThriftSerializers::count_distinct_descriptor_to_thrift(bitmap);
  legacy.__isset.bucket_size = false;  // Old writers only sent fields 1 through 6.
  const auto received = round_trip(legacy);
  ASSERT_FALSE(received.__isset.bucket_size);
  bitmap.bucket_size = 0;
  EXPECT_EQ(bitmap, ThriftSerializers::count_distinct_descriptor_from_thrift(received));
}

TEST(CountDistinctLayout, BitmapAdmissionUsesCheckedBytesAndExclusiveBudget) {
  const auto saved = g_enable_result_reduction_pipeline;
  ScopeGuard restore = [&] { g_enable_result_reduction_pipeline = saved; };
  QueryMemoryDescriptor empty(QueryDescriptionType::NonGroupedAggregate, 0, 0, false, {});
  auto wire = QueryMemoryDescriptor::toThrift(empty);
  const CountDistinctDescriptor bitmap{
      CountDistinctImplType::Bitmap, 0, 1, 64, false, ExecutorDeviceType::CPU, 1};
  auto sent = ThriftSerializers::count_distinct_descriptor_to_thrift(bitmap);
  wire.count_distinct_descriptors = {sent, sent};
  QueryMemoryDescriptor desc(wire);
  const auto expect_oom = [&](const std::optional<size_t> budget,
                              const size_t requested_bytes) {
    try {
      QueryMemoryInitializer::checkedCountDistinctBitmapBytes(desc, budget);
      ADD_FAILURE() << "Expected bitmap admission to reject the metadata";
    } catch (const OutOfHostMemory& error) {
      EXPECT_EQ("Not enough CPU memory available to allocate " +
                    std::to_string(requested_bytes),
                error.what());
    }
  };
  for (const bool pipeline : {false, true}) {
    g_enable_result_reduction_pipeline = pipeline;
    desc.setEntryCount(3);
    EXPECT_EQ(48u, QueryMemoryInitializer::checkedCountDistinctBitmapBytes(desc, 49));
    expect_oom(48, 48);
    desc.setEntryCount(0);
    EXPECT_EQ(0u, QueryMemoryInitializer::checkedCountDistinctBitmapBytes(desc, 1));
    constexpr size_t signed_ceiling = std::numeric_limits<int64_t>::max();
    const size_t overflow_diagnostic =
        pipeline ? std::numeric_limits<size_t>::max() : signed_ceiling / 8;
    // Two eight-byte bitmaps per entry: the product fits size_t but not int64_t.
    desc.setEntryCount(signed_ceiling / 16 + 1);
    if (pipeline) {
      EXPECT_EQ(
          signed_ceiling + 1,
          QueryMemoryInitializer::checkedCountDistinctBitmapBytes(desc, std::nullopt));
    } else {
      expect_oom(std::nullopt, overflow_diagnostic);
    }
    desc.setEntryCount(std::numeric_limits<size_t>::max());
    expect_oom(std::nullopt, overflow_diagnostic);
  }
}

TEST(CountDistinctLayout, CompareBucketAndSubBitmapShape) {
  const auto query_descriptor = [](const CountDistinctDescriptor& bitmap) {
    QueryMemoryDescriptor desc(
        QueryDescriptionType::NonGroupedAggregate, 0, 0, false, {});
    auto wire = QueryMemoryDescriptor::toThrift(desc);
    wire.count_distinct_descriptors = {
        ThriftSerializers::count_distinct_descriptor_to_thrift(bitmap)};
    return QueryMemoryDescriptor(wire);
  };
  const CountDistinctDescriptor cpu{
      CountDistinctImplType::Bitmap, 0, 1, 64, false, ExecutorDeviceType::CPU, 1};
  auto gpu = cpu;
  gpu.device_type = ExecutorDeviceType::GPU;
  EXPECT_NE(cpu, gpu);
  EXPECT_EQ(query_descriptor(cpu), query_descriptor(gpu));
  auto changed = gpu;
  changed.bucket_size = 2;
  EXPECT_FALSE(query_descriptor(gpu) == query_descriptor(changed));
  changed = gpu;
  changed.sub_bitmap_count = 64;
  EXPECT_FALSE(query_descriptor(gpu) == query_descriptor(changed));
  EXPECT_FALSE(query_descriptor(cpu) == query_descriptor(changed));
  EXPECT_EQ(size_t{8}, gpu.bitmapPaddedSizeBytes());
  EXPECT_EQ(size_t{512}, changed.bitmapPaddedSizeBytes());
}

TEST(ColumnarProjectionLayout, AlternateCountSizesAReshapedDescriptor) {
  QueryMemoryDescriptor original(QueryDescriptionType::Projection, 0, 0, false, {8});
  original.addColSlotInfo({{4, 4}});
  original.addColSlotInfo({{8, 8}});
  original.setEntryCount(64);
  original.setOutputColumnar(true);
  auto fragment = original;
  fragment.setEntryCount(3);
  // Three row ids, three INTs padded to 16 bytes, then three BIGINTs.
  EXPECT_EQ(size_t{24}, fragment.getPrependedGroupBufferSizeInBytes());
  EXPECT_EQ(size_t{40}, fragment.getColOffInBytes(1));
  for (const auto dt : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    EXPECT_EQ(size_t{64}, fragment.getBufferSizeBytes(dt));
    EXPECT_EQ(fragment.getBufferSizeBytes(dt), original.getBufferSizeBytes(dt, 3));
    EXPECT_EQ(size_t{1280}, original.getBufferSizeBytes(dt));
  }
  EXPECT_EQ(size_t{768}, original.getColOffInBytes(1));
}

TEST(ColumnarResults, RejectsMergedColumnSizeOverflow) {
  auto row_set_mem_owner = std::make_shared<RowSetMemoryOwner>(
      Executor::getArenaBlockSize(), Executor::UNITARY_EXECUTOR_ID);
  EXPECT_THROW(
      ColumnarResults::mergeColumnBuffers(row_set_mem_owner,
                                          {nullptr, nullptr},
                                          {std::numeric_limits<size_t>::max(), size_t(1)},
                                          SQLTypeInfo{kBIGINT},
                                          0),
      std::overflow_error);
}

namespace {

void check_sparse_columnar_groups(const bool parallel,
                                  const size_t offset,
                                  const size_t limit) {
  const auto direct = g_enable_direct_columnarization;
  ScopeGuard restore = [&] { g_enable_direct_columnarization = direct; };
  g_enable_direct_columnarization = false;
  constexpr size_t slots = 16384;
  const SQLTypeInfo type(kBIGINT);
  const TargetInfo count{true, kCOUNT, type, SQLTypeInfo(kNULLT), true, false};
  const std::vector<TargetInfo> targets{count, count};
  const std::array<size_t, 4> bins{7, 101, 9001, slots - 1};
  auto input = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  for (bool keyless : {false, true}) {
    for (bool columnar : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "keyless=" << keyless << ", columnar=" << columnar);
      auto desc = perfect_hash_one_col_desc(targets, 8, 0, slots - 1, {8});
      desc.setHasKeylessHash(keyless);
      desc.setTargetIdxForKey(1);
      desc.setOutputColumnar(columnar);
      ResultSet rows(targets, ExecutorDeviceType::CPU, desc, input, 0, 0);
      auto storage = rows.allocateStorage({0, 0});
      auto data = reinterpret_cast<int64_t*>(storage->getUnderlyingBuffer());
      const size_t fields = keyless ? 2 : 3;
      const auto field = [&](size_t bin, size_t col) -> int64_t& {
        return data[columnar ? col * slots + bin : bin * fields + col];
      };
      // Neither target projects the key. Keyed tables use the separate key;
      // keyless tables use the second COUNT, not the first target's value.
      std::fill_n(data, slots * fields, int64_t(0));
      if (!keyless) {
        for (size_t i = 0; i < slots; ++i) {
          field(i, 0) = EMPTY_KEY_64;
        }
      }
      for (size_t i = 0; i < bins.size(); ++i) {
        if (!keyless) {
          field(bins[i], 0) = bins[i];
        }
        field(bins[i], fields - 2) = i;
        field(bins[i], fields - 1) = !keyless && i == 0 ? 0 : i + 10;
      }
      rows.dropFirstN(offset);
      rows.keepFirstN(limit);
      const size_t begin = std::min(offset, bins.size());
      const size_t n = std::min(bins.size() - begin, limit ? limit : bins.size());
      ASSERT_EQ(slots, rows.entryCount());
      for (auto order : {ColumnarResults::RowOrderMode::Preserve,
                         ColumnarResults::RowOrderMode::Unordered}) {
        auto output = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                          Executor::UNITARY_EXECUTOR_ID);
        ColumnarResults cols(output,
                             rows,
                             2,
                             {type, type},
                             Executor::UNITARY_EXECUTOR_ID,
                             0,
                             parallel,
                             order);
        ASSERT_FALSE(cols.isDirectColumnarConversionPossible());
        ASSERT_EQ(parallel, cols.isParallelConversion());
        ASSERT_EQ(n, cols.size());
        std::vector<int64_t> first;
        for (size_t i = 0; i < n; ++i) {
          first.push_back(reinterpret_cast<int64_t*>(cols.getColumnBuffers()[0])[i]);
          EXPECT_EQ(!keyless && first.back() == 0 ? 0 : first.back() + 10,
                    reinterpret_cast<int64_t*>(cols.getColumnBuffers()[1])[i]);
        }
        if (order == ColumnarResults::RowOrderMode::Unordered) {
          std::sort(first.begin(), first.end());
        }
        for (size_t i = 0; i < n; ++i) {
          EXPECT_EQ(static_cast<int64_t>(begin + i), first[i]);
        }
      }
    }
  }
}

TEST(ColumnarResults, SparseHiddenGroupKeys) {
  for (bool parallel : {false, true}) {
    check_sparse_columnar_groups(parallel, 0, 0);
  }
}

TEST(ColumnarResults, TruncatedHiddenGroupKeysSerial) {
  check_sparse_columnar_groups(false, 1, 2);
  check_sparse_columnar_groups(false, 5, 0);
}

TEST(ColumnarResults, TruncatedHiddenGroupKeysParallel) {
  check_sparse_columnar_groups(true, 1, 2);
  check_sparse_columnar_groups(true, 5, 0);
}

TEST(ColumnarResults, DenseScalarTableFunctionAliasesMatchingArena) {
  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  const auto make_owner = [] {
    return std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                               Executor::UNITARY_EXECUTOR_ID);
  };
  auto owner = make_owner();
  const SQLTypeInfo ti(kINT, false);
  QueryMemoryDescriptor desc(executor.get(), 3, QueryDescriptionType::TableFunction);
  desc.addColSlotInfo({{4, 4}});
  ResultSet rows({{false, kMIN, ti, SQLTypeInfo(kNULLT), false, false}},
                 ExecutorDeviceType::CPU,
                 desc,
                 owner,
                 0,
                 0);
  const std::array<int32_t, 3> expected{-7, NULL_INT, 11};
  auto* buffer = rows.allocateStorage({0})->getUnderlyingBuffer();
  std::memcpy(buffer, expected.data(), sizeof(expected));
  for (const auto& output_owner : {owner, make_owner()}) {
    ColumnarResults cols(output_owner, rows, 1, {ti}, Executor::UNITARY_EXECUTOR_ID, 0);
    ASSERT_EQ(cols.size(), expected.size());
    EXPECT_EQ(cols.isDirectColumnarConversionPossible(), output_owner == owner);
    const auto* column = cols.getColumnBuffers().at(0);
    EXPECT_EQ(column == buffer, output_owner == owner);
    EXPECT_EQ(0, std::memcmp(column, expected.data(), sizeof(expected)));
  }
}

TEST(ColumnarResults, SelectedColumnAfterSortedLimitOffset) {
  const auto direct = g_enable_direct_columnarization;
  ScopeGuard restore = [&] { g_enable_direct_columnarization = direct; };
  g_enable_direct_columnarization = false;
  const SQLTypeInfo type(kBIGINT);
  const TargetInfo value{false, kMIN, type, SQLTypeInfo(kNULLT), true, false};
  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  QueryMemoryDescriptor desc(executor.get(), 4, QueryDescriptionType::Projection);
  desc.addColSlotInfo({{8, 8}});
  desc.addColSlotInfo({{8, 8}});
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  ResultSet rows({value, value}, ExecutorDeviceType::CPU, desc, owner, 0, 0);
  auto data =
      reinterpret_cast<int64_t*>(rows.allocateStorage({0, 0})->getUnderlyingBuffer());
  const std::array<int64_t, 8> source{2, 20, 4, 40, 1, 10, 3, 30};
  std::copy(source.begin(), source.end(), data);
  rows.sort({{1, false, false}}, 0, ExecutorDeviceType::CPU, executor.get());
  ASSERT_FALSE(rows.isPermutationBufferEmpty());
  rows.dropFirstN(1);
  rows.keepFirstN(2);
  for (bool parallel : {false, true}) {
    ColumnarResults cols(owner,
                         rows,
                         2,
                         {type, type},
                         Executor::UNITARY_EXECUTOR_ID,
                         0,
                         parallel,
                         ColumnarResults::RowOrderMode::Preserve,
                         std::nullopt,
                         {1});
    ASSERT_FALSE(cols.isDirectColumnarConversionPossible());
    ASSERT_EQ(parallel, cols.isParallelConversion());
    ASSERT_EQ(2u, cols.size());
    EXPECT_EQ(nullptr, cols.getColumnBuffers()[0]);
    auto values = reinterpret_cast<int64_t*>(cols.getColumnBuffers()[1]);
    EXPECT_EQ(20, values[0]);
    EXPECT_EQ(30, values[1]);
  }
}

TEST(ColumnarResults, DirectLazyBooleanKeepsNullByte) {
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  const SQLTypeInfo ti(kBOOLEAN, false);
  const std::array<int8_t, 3> source{NULL_BOOLEAN, 1, 0};
  QueryMemoryDescriptor desc(QueryDescriptionType::Projection, 0, 0, false, {8});
  desc.setOutputColumnar(true);
  desc.setEntryCount(source.size());
  desc.addColSlotInfo({{8, 8}});
  ResultSet rows({{false, kMIN, ti, SQLTypeInfo(kNULLT), false, false}},
                 {{true, 0, ti, LazyRowId::Global}},
                 {{source.data()}},
                 ColumnBufferLayouts{},
                 {{0}},
                 {static_cast<int64_t>(source.size())},
                 ExecutorDeviceType::CPU,
                 0,
                 0,
                 desc,
                 owner,
                 0,
                 0);
  auto* buffer = rows.allocateStorage({0})->getUnderlyingBuffer();
  for (size_t i = 0; i < source.size(); ++i) {
    write_int(buffer + i * 8, i, 8);
    write_int(buffer + desc.getColOffInBytes(0) + i * 8, i, 8);
  }
  ASSERT_FALSE(rows.hasDeferredLazyFetchChunks());
  ASSERT_FALSE(rows.isZeroCopyColumnarConversionPossible(0));
  for (const bool selected_only : {false, true}) {
    ColumnarResults converted(owner,
                              rows,
                              1,
                              {ti},
                              Executor::UNITARY_EXECUTOR_ID,
                              0,
                              false,
                              ColumnarResults::RowOrderMode::Preserve,
                              selected_only ? std::optional<size_t>{0} : std::nullopt);
    ASSERT_TRUE(converted.isDirectColumnarConversionPossible());
    ASSERT_EQ(converted.size(), source.size());
    EXPECT_EQ(0,
              std::memcmp(converted.getColumnBuffers()[0], source.data(), source.size()));
  }
}

QueryMemoryDescriptor make_dense_baseline_append_test_descriptor(
    const size_t entry_count) {
  QueryMemoryDescriptor query_mem_desc(
      QueryDescriptionType::GroupByBaselineHash, 0, 0, false, {8});
  query_mem_desc.addColSlotInfo({std::make_tuple(int8_t(8), int8_t(8))});
  query_mem_desc.setAllTargetGroupbyIndices({0});
  query_mem_desc.setEntryCount(entry_count);
  return query_mem_desc;
}

std::vector<TargetInfo> make_dense_baseline_append_test_targets() {
  return generate_custom_agg_target_infos({8}, {}, {}, {});
}

class TestQueryMemoryDescriptor : public QueryMemoryDescriptor {
 public:
  using QueryMemoryDescriptor::QueryMemoryDescriptor;

  void setGroupColWidths(const std::vector<int8_t>& group_col_widths) {
    resetGroupColWidths(group_col_widths);
  }
};

}  // namespace

TEST(Append, DenseBaselineHashPreservesExactRowCount) {
  const auto target_infos = make_dense_baseline_append_test_targets();
  auto row_set_mem_owner = std::make_shared<RowSetMemoryOwner>(
      Executor::getArenaBlockSize(), Executor::UNITARY_EXECUTOR_ID);
  ResultSet target(target_infos,
                   ExecutorDeviceType::CPU,
                   make_dense_baseline_append_test_descriptor(2),
                   row_set_mem_owner,
                   0,
                   0);
  ResultSet source(target_infos,
                   ExecutorDeviceType::CPU,
                   make_dense_baseline_append_test_descriptor(3),
                   row_set_mem_owner,
                   0,
                   0);
  target.allocateStorage({0});
  source.allocateStorage({0});
  target.markBaselineHashDenseForReduction(2);
  source.markBaselineHashDenseForReduction(3);

  target.append(source);

  EXPECT_TRUE(target.isBaselineHashDenseForReduction());
  EXPECT_EQ(target.entryCount(), size_t(5));
  EXPECT_EQ(target.rowCount(), size_t(5));
}

TEST(Append, BaselineHashDensityRequiresDenseSource) {
  const auto target_infos = make_dense_baseline_append_test_targets();
  auto row_set_mem_owner = std::make_shared<RowSetMemoryOwner>(
      Executor::getArenaBlockSize(), Executor::UNITARY_EXECUTOR_ID);
  ResultSet target(target_infos,
                   ExecutorDeviceType::CPU,
                   make_dense_baseline_append_test_descriptor(2),
                   row_set_mem_owner,
                   0,
                   0);
  ResultSet sparse_source(target_infos,
                          ExecutorDeviceType::CPU,
                          make_dense_baseline_append_test_descriptor(3),
                          row_set_mem_owner,
                          0,
                          0);
  target.allocateStorage({0});
  sparse_source.allocateStorage({0});
  target.markBaselineHashDenseForReduction(2);

  target.append(sparse_source);

  EXPECT_FALSE(target.isBaselineHashDenseForReduction());
  EXPECT_EQ(target.entryCount(), size_t(5));
}

TEST(Sort, WatchdogUsesLiveRowsWhenCapacityExceedsLimit) {
  ScopeGuard restore = [watchdog = g_enable_watchdog,
                        parallel_min = g_parallel_top_min,
                        parallel_max = g_parallel_top_max,
                        baseline_max = g_watchdog_baseline_sort_max] {
    g_enable_watchdog = watchdog;
    g_parallel_top_min = parallel_min;
    g_parallel_top_max = parallel_max;
    g_watchdog_baseline_sort_max = baseline_max;
  };
  constexpr size_t row_limit = 5;
  g_parallel_top_max = row_limit;
  g_watchdog_baseline_sort_max = row_limit;
  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  ASSERT_TRUE(executor);
  const auto target_infos =
      generate_custom_agg_target_infos({8}, {kSUM}, {kBIGINT}, {kBIGINT});
  // Multiple keys select the permutation sorter, where these watchdogs apply.
  const std::list<Analyzer::OrderEntry> order_entries{{1, true, false},
                                                      {2, false, false}};

  for (const bool watchdog : {false, true}) {
    g_enable_watchdog = watchdog;
    // Exercise full sort, serial Top-N, and parallel Top-N independently.
    for (const int sort_mode : {0, 1, 2}) {
      const size_t top_n = sort_mode == 0 ? 0 : 3;
      g_parallel_top_min = sort_mode == 2 ? 0 : 100;
      for (const bool appended : {false, true}) {
        for (const auto& shape : {std::pair<size_t, size_t>{4, 4},
                                  {5, 5},
                                  {6, 6},
                                  {12, 0},
                                  {12, 4},
                                  {12, 5},
                                  {12, 6}}) {
          const auto capacity = shape.first;
          const auto live_rows = shape.second;
          SCOPED_TRACE(::testing::Message()
                       << "watchdog=" << watchdog << " sort_mode=" << sort_mode
                       << " appended=" << appended << " capacity=" << capacity
                       << " live_rows=" << live_rows);
          auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                           Executor::UNITARY_EXECUTOR_ID);
          const auto make_result = [&](size_t entries, size_t rows, size_t offset) {
            QueryMemoryDescriptor descriptor(
                QueryDescriptionType::GroupByPerfectHash, 0, capacity, false, {8});
            descriptor.addColSlotInfo({std::make_tuple(int8_t(8), int8_t(8))});
            descriptor.addColSlotInfo({std::make_tuple(int8_t(8), int8_t(8))});
            descriptor.setAllTargetGroupbyIndices({0, -1});
            descriptor.setEntryCount(entries);
            auto result = std::make_unique<ResultSet>(
                target_infos, ExecutorDeviceType::CPU, descriptor, owner, 0, 0);
            auto* buffer = result->allocateStorage()->getUnderlyingBuffer();
            for (size_t i = 0; i < entries; ++i) {
              auto* row = buffer + i * descriptor.getRowSize();
              write_key(
                  i < rows ? static_cast<int64_t>(offset + i) : EMPTY_KEY_64, row, 8);
              write_int(row + 8, 0, 8);
              write_int(row + 16, 0, 8);
            }
            return result;
          };
          const size_t first_capacity = appended ? capacity / 2 : capacity;
          const size_t first_rows = appended ? live_rows / 2 : live_rows;
          auto result = make_result(first_capacity, first_rows, 0);
          if (appended) {
            auto second = make_result(
                capacity - first_capacity, live_rows - first_rows, first_rows);
            result->append(*second);
          }
          ASSERT_EQ(result->entryCount(), capacity);
          const auto sort = [&] {
            result->sort(
                order_entries, top_n, ExecutorDeviceType::CPU, executor.get(), true);
          };
          if (watchdog && live_rows > row_limit) {
            EXPECT_THROW(sort(), WatchdogException);
            continue;
          }
          ASSERT_NO_THROW(sort());
          const auto expected_rows = top_n ? std::min(top_n, live_rows) : live_rows;
          ASSERT_EQ(result->rowCount(), expected_rows);
          for (size_t i = 0; i < expected_rows; ++i) {
            const auto row = result->getNextRow(false, false);
            ASSERT_EQ(row.size(), size_t(2));
            EXPECT_EQ(v<int64_t>(row.front()), static_cast<int64_t>(live_rows - i - 1));
            EXPECT_EQ(v<int64_t>(row.back()), int64_t(0));
          }
          EXPECT_TRUE(result->getNextRow(false, false).empty());
        }
      }
    }
  }
}

TEST(RowCount, CachedCountUsesSignedStorageBoundary) {
  QueryMemoryDescriptor desc(QueryDescriptionType::Projection, 0, 0, false, {8});
  ResultSet rows({}, ExecutorDeviceType::CPU, desc, nullptr, 0, 0);
  const auto max = static_cast<size_t>(std::numeric_limits<int64_t>::max());
  rows.setCachedRowCount(max);
  EXPECT_EQ(rows.rowCount(), max);
  EXPECT_THROW(rows.setCachedRowCount(max + size_t{1}), std::overflow_error);
  EXPECT_EQ(rows.rowCount(), max);
}

TEST(RowCount, TargetFreeGroupsUsePhysicalKeys) {
  const ScopeGuard restore = [saved = g_enable_result_reduction_pipeline] {
    g_enable_result_reduction_pipeline = saved;
  };
  std::array<int64_t, 4> bins{EMPTY_KEY_64, 1, EMPTY_KEY_64, 3};
  QueryMemoryDescriptor desc(QueryDescriptionType::GroupByPerfectHash, 0, 3, false, {8});
  desc.setEntryCount(bins.size());
  for (const bool pipeline : {false, true}) {
    g_enable_result_reduction_pipeline = pipeline;
    ResultSet placeholder({}, ExecutorDeviceType::CPU, desc, nullptr, 0, 0);
    EXPECT_EQ(size_t{0}, placeholder.rowCount());
    for (const bool parallel : {false, true}) {
      ResultSet groups({}, ExecutorDeviceType::CPU, desc, nullptr, 0, 0);
      groups.allocateStorage(
          reinterpret_cast<int8_t*>(bins.data()), {}, nullptr, sizeof(bins));
      if (pipeline || parallel) {
        EXPECT_EQ(size_t{2}, groups.rowCount(parallel));
      } else {
        EXPECT_THROW(groups.rowCount(), std::runtime_error);
      }
    }
    std::array<int64_t, 4> empty_bins;
    empty_bins.fill(EMPTY_KEY_64);
    ResultSet empty({}, ExecutorDeviceType::CPU, desc, nullptr, 0, 0);
    empty.allocateStorage(
        reinterpret_cast<int8_t*>(empty_bins.data()), {}, nullptr, sizeof(empty_bins));
    EXPECT_EQ(size_t{0}, empty.rowCount());
  }
}

TEST(Sort, FullFloatAcrossAppendedStorages) {
  const ScopeGuard restore = [saved = g_enable_result_reduction_pipeline] {
    g_enable_result_reduction_pipeline = saved;
  };
  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  const std::vector<TargetInfo> targets{
      {false, kMIN, SQLTypeInfo(kFLOAT, false), SQLTypeInfo(kNULLT), false, false}};
  const std::array<float, 6> values{2.5f, NULL_FLOAT, -1.5f, -1.5f, 8.f, NULL_FLOAT};
  for (bool pipeline : {false, true}) {
    g_enable_result_reduction_pipeline = pipeline;
    for (int8_t width : {4, 8}) {
      const auto make = [&](size_t first) {
        QueryMemoryDescriptor desc(QueryDescriptionType::Projection, 0, 0, false, {8});
        desc.setEntryCount(3);
        desc.addColSlotInfo({{width, width}});
        const bool columnar = width == 4;
        desc.setOutputColumnar(columnar);
        auto rs = std::make_unique<ResultSet>(
            targets, ExecutorDeviceType::CPU, desc, owner, 0, 0);
        auto* buff = rs->allocateStorage({0})->getUnderlyingBuffer();
        for (size_t i = 0; i < 3; ++i) {
          auto* row = buff + i * (columnar ? 8 : desc.getRowSize());
          write_int(row, first + i, 8);
          const auto val = values[first + i];
          auto* slot = columnar ? buff + desc.getColOffInBytes(0) + i * width : row + 8;
          if (width == 4) {
            std::memcpy(slot, &val, sizeof(val));
          } else {
            // Widen the FLOAT value, including FLOAT's sentinel. NULL_DOUBLE
            // is the sentinel of SQL DOUBLE, not of a widened SQL FLOAT.
            const double wide = static_cast<double>(val);
            if (val == NULL_FLOAT) {
              EXPECT_EQ(shared::reinterpret_bits<int64_t>(wide),
                        null_val_bit_pattern(targets.front().sql_type, false));
            }
            std::memcpy(slot, &wide, sizeof(wide));
          }
        }
        return rs;
      };
      for (bool desc : {false, true}) {
        for (bool nulls_first : {false, true}) {
          SCOPED_TRACE(::testing::Message() << pipeline << "/" << int(width) << "/"
                                            << desc << "/" << nulls_first);
          auto rs = make(0);
          auto tail = make(3);
          rs->append(*tail);
          rs->sort({{1, desc, nulls_first}}, 0, ExecutorDeviceType::CPU, executor.get());
          const auto& perm = rs->getPermutationBuffer();
          ASSERT_EQ(perm.size(), values.size());
          EXPECT_EQ(std::set<size_t>(perm.begin(), perm.end()),
                    (std::set<size_t>{0, 1, 2, 3, 4, 5}));
          std::vector<float> expected{-1.5f, -1.5f, 2.5f, 8.f};
          if (desc) {
            std::reverse(expected.begin(), expected.end());
          }
          expected.insert(nulls_first ? expected.begin() : expected.end(), 2, NULL_FLOAT);
          for (size_t i = 0; i < perm.size(); ++i) {
            EXPECT_EQ(values.at(perm[i]), expected[i]);
          }
        }
      }
    }
  }
}

TEST(Sort, ParallelTopMergesSortedRanges) {
  ScopeGuard restore = [parallel_min = g_parallel_top_min,
                        pipeline = g_enable_result_reduction_pipeline,
                        cpu_threads = g_cpu_threads_override] {
    g_parallel_top_min = parallel_min;
    g_enable_result_reduction_pipeline = pipeline;
    g_cpu_threads_override = cpu_threads;
  };
  g_parallel_top_min = 0;
  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  ASSERT_TRUE(executor);
  const auto targets =
      generate_custom_agg_target_infos({8}, {kSUM}, {kBIGINT}, {kBIGINT});
  const auto value_for_key = [](int64_t key) {
    return key % 11 ? (key * 37) % 19 : inline_int_null_value<int64_t>();
  };
  for (const bool columnar : {false, true}) {
    for (const size_t capacity : {size_t{7}, size_t{257}}) {
      for (const auto& [workers, pipeline] :
           {std::pair{1U, false}, {3U, false}, {65U, false}, {3U, true}, {65U, true}}) {
        g_enable_result_reduction_pipeline = pipeline;
        g_cpu_threads_override = workers;
        for (const bool appended : {false, true}) {
          // Sparse inputs include empty worker ranges, not just holes within a range.
          for (const int shape : {0, 1, 2}) {
            const auto populated = [&](size_t key) {
              return shape == 0 || (shape == 1 && key % 17 == 0);
            };
            for (const bool descending : {false, true}) {
              for (const size_t top_n : {size_t{1}, size_t{7}, size_t{64}, size_t{300}}) {
                SCOPED_TRACE(::testing::Message()
                             << "capacity=" << capacity << " workers=" << workers
                             << " appended=" << appended << " shape=" << shape
                             << " descending=" << descending << " top_n=" << top_n
                             << " columnar=" << columnar << " pipeline=" << pipeline);
                auto owner = std::make_shared<RowSetMemoryOwner>(
                    Executor::getArenaBlockSize(), Executor::UNITARY_EXECUTOR_ID);
                const auto make_result = [&](size_t entries, size_t offset) {
                  QueryMemoryDescriptor descriptor(
                      QueryDescriptionType::GroupByPerfectHash, 0, capacity, false, {8});
                  descriptor.addColSlotInfo({std::make_tuple(int8_t{8}, int8_t{8})});
                  descriptor.addColSlotInfo({std::make_tuple(int8_t{8}, int8_t{8})});
                  descriptor.setAllTargetGroupbyIndices({0, -1});
                  descriptor.setEntryCount(entries);
                  descriptor.setOutputColumnar(columnar);
                  auto result = std::make_unique<ResultSet>(
                      targets, ExecutorDeviceType::CPU, descriptor, owner, 0, 0);
                  auto* buffer = result->allocateStorage()->getUnderlyingBuffer();
                  for (size_t i = 0; i < entries; ++i) {
                    const auto key = offset + i;
                    auto* row = buffer + i * (columnar ? 8 : descriptor.getRowSize());
                    write_key(populated(key) ? static_cast<int64_t>(key) : EMPTY_KEY_64,
                              row,
                              8);
                    auto* first = columnar
                                      ? buffer + descriptor.getColOffInBytes(0) + i * 8
                                      : row + 8;
                    auto* second = columnar
                                       ? buffer + descriptor.getColOffInBytes(1) + i * 8
                                       : row + 16;
                    write_int(first, 0, 8);
                    write_int(second, value_for_key(key), 8);
                  }
                  return result;
                };
                const auto first_capacity = appended ? capacity / 2 : capacity;
                auto result = make_result(first_capacity, 0);
                if (appended) {
                  auto second = make_result(capacity - first_capacity, first_capacity);
                  result->append(*second);
                }
                std::vector<int64_t> expected;
                for (size_t key = 0; key < capacity; ++key) {
                  if (populated(key)) {
                    expected.push_back(key);
                  }
                }
                // The NULL sentinel sorts first ascending and last descending.
                std::sort(expected.begin(), expected.end(), [&](int64_t a, int64_t b) {
                  const auto va = value_for_key(a);
                  const auto vb = value_for_key(b);
                  return va == vb ? a < b : (descending ? va > vb : va < vb);
                });
                expected.resize(std::min(top_n, expected.size()));
                result->sort({{2, descending, !descending}, {1, false, false}},
                             top_n,
                             ExecutorDeviceType::CPU,
                             executor.get(),
                             true);
                ASSERT_EQ(result->rowCount(), expected.size());
                for (const auto key : expected) {
                  const auto row = result->getNextRow(false, false);
                  ASSERT_EQ(row.size(), size_t{2});
                  EXPECT_EQ(v<int64_t>(row[0]), key);
                  EXPECT_EQ(v<int64_t>(row[1]), value_for_key(key));
                }
                EXPECT_TRUE(result->getNextRow(false, false).empty());
              }
            }
          }
        }
      }
    }
  }
}

TEST(Append, PlainProjectionAndNestedSourceKeepAllRows) {
  ScopeGuard restore = [saved = g_enable_result_reduction_pipeline,
                        lazy = g_enable_deferred_lazy_fetch] {
    g_enable_result_reduction_pipeline = saved;
    g_enable_deferred_lazy_fetch = lazy;
  };
  g_enable_deferred_lazy_fetch = false;
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  for (bool pipeline : {false, true}) {
    g_enable_result_reduction_pipeline = pipeline;
    for (bool columnar : {false, true}) {
      auto make = [&](int64_t value) {
        QueryMemoryDescriptor desc(QueryDescriptionType::Projection, 0, 0, false, {8});
        desc.setEntryCount(1);
        desc.addColSlotInfo({{8, 8}});
        desc.setOutputColumnar(columnar);
        const std::vector<TargetInfo> targets{
            {false, kMIN, SQLTypeInfo(kBIGINT), SQLTypeInfo(kNULLT), false, false}};
        auto rs = std::make_unique<ResultSet>(
            targets, ExecutorDeviceType::CPU, desc, owner, 0, 0);
        auto* buffer = rs->allocateStorage({0})->getUnderlyingBuffer();
        write_int(buffer, 0, 8);
        write_int(buffer + 8, value, 8);
        return rs;
      };
      auto first = make(19);
      auto middle = make(-7);
      auto tail = make(3);
      ASSERT_EQ(size_t{1}, first->rowCount());
      middle->append(*tail);
      first->append(*middle);
      ASSERT_EQ(size_t{3}, first->entryCount());
      ASSERT_EQ(size_t{3}, first->rowCount());
      for (int64_t value : {19, -7, 3}) {
        const auto row = first->getNextRow(false, false);
        ASSERT_EQ(size_t{1}, row.size());
        EXPECT_EQ(value, v<int64_t>(row.front()));
      }
    }
  }
}

TEST(Append, RetainsNestedHostArenasUntilResultRelease) {
  const auto executor = QR::get()->getExecutor();
  ASSERT_TRUE(executor);
  const auto make = [&](int64_t value) {
    auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                     Executor::UNITARY_EXECUTOR_ID);
    TestQueryMemoryDescriptor desc(executor.get(), 1, QueryDescriptionType::Projection);
    desc.setGroupColWidths({8});
    desc.setOutputColumnar(false);
    desc.addColSlotInfo({{8, 8}});
    const SQLTypeInfo ti(kBIGINT);
    const std::vector<TargetInfo> targets{
        {false, kMIN, ti, SQLTypeInfo(kNULLT), false, false}};
    auto* source = owner->allocate(sizeof(value), 0);
    std::memcpy(source, &value, sizeof(value));
    auto rows = std::make_unique<ResultSet>(
        targets,
        std::vector<ColumnLazyFetchInfo>{{true, 0, ti, LazyRowId::StorageLocal}},
        std::vector<std::vector<const int8_t*>>{{source}},
        ColumnBufferLayouts{},
        std::vector<std::vector<int64_t>>{{0}},
        std::vector<int64_t>{1},
        ExecutorDeviceType::CPU,
        0,
        0,
        desc,
        owner,
        0,
        0);
    auto* buffer = rows->allocateStorage({0})->getUnderlyingBuffer();
    write_int(buffer, 0, 8);
    write_int(buffer + 8, 0, 8);
    return rows;
  };
  auto result = make(19);
  std::weak_ptr<RowSetMemoryOwner> middle_owner, tail_owner;
  {
    auto middle = make(-7);
    middle_owner = middle->getRowSetMemOwner();
    {
      auto tail = make(3);
      tail_owner = tail->getRowSetMemOwner();
      middle->append(*tail);
    }
    ASSERT_FALSE(tail_owner.expired());
    result->append(*middle);
  }
  ASSERT_FALSE(middle_owner.expired());
  ASSERT_FALSE(tail_owner.expired());
  auto inserted = result->copyForCacheInsertion();
  ASSERT_TRUE(inserted);
  result.reset();
  ASSERT_FALSE(middle_owner.expired());
  ASSERT_FALSE(tail_owner.expired());
  auto retrieved = inserted->copyForCacheRetrieval();
  ASSERT_TRUE(retrieved);
  inserted.reset();
  ASSERT_FALSE(middle_owner.expired());
  ASSERT_FALSE(tail_owner.expired());
  for (int64_t value : {19, -7, 3}) {
    const auto row = retrieved->getNextRow(false, false);
    ASSERT_EQ(size_t{1}, row.size());
    EXPECT_EQ(value, v<int64_t>(row.front()));
  }
  retrieved.reset();
  EXPECT_TRUE(middle_owner.expired());
  EXPECT_TRUE(tail_owner.expired());
}

TEST(LazyFetch, GlobalRowIdsDoNotAliasAppendedStorageLocalRows) {
  ScopeGuard restore = [saved = g_enable_result_reduction_pipeline] {
    g_enable_result_reduction_pipeline = saved;
  };
  const SQLTypeInfo bigint_ti(kBIGINT, false);
  const SQLTypeInfo null_ti(kNULLT, false);
  const std::vector<TargetInfo> target_infos{
      TargetInfo{false, kMIN, bigint_ti, null_ti, true, false}};
  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  ASSERT_TRUE(executor);
  QueryMemoryDescriptor query_mem_desc(
      executor.get(), 1, QueryDescriptionType::Projection);
  query_mem_desc.addColSlotInfo({std::make_tuple(int8_t(8), int8_t(8))});
  auto row_set_mem_owner = std::make_shared<RowSetMemoryOwner>(
      Executor::getArenaBlockSize(), Executor::UNITARY_EXECUTOR_ID);

  const std::array<int64_t, 2> first_storage_values{{100, 101}};
  const std::array<int64_t, 2> second_storage_values{{200, 201}};
  const auto make_result = [&](const std::array<int64_t, 2>& values,
                               const int64_t first_fragment_offset,
                               const LazyRowId row_id) {
    auto result = std::make_unique<ResultSet>(
        target_infos,
        std::vector<ColumnLazyFetchInfo>{{true, 0, bigint_ti, row_id}},
        std::vector<std::vector<const int8_t*>>{
            {reinterpret_cast<const int8_t*>(values.data())}},
        ColumnBufferLayouts{},
        std::vector<std::vector<int64_t>>{{first_fragment_offset}},
        std::vector<int64_t>{static_cast<int64_t>(values.size())},
        ExecutorDeviceType::CPU,
        0,
        -1,
        query_mem_desc,
        row_set_mem_owner,
        0,
        0);
    auto* storage = const_cast<ResultSetStorage*>(result->allocateStorage({0}));
    reinterpret_cast<int64_t*>(storage->getUnderlyingBuffer())[0] = 0;
    return result;
  };

  for (const auto row_id :
       {LazyRowId::Fragment, LazyRowId::Global, LazyRowId::StorageLocal}) {
    g_enable_result_reduction_pipeline = row_id != LazyRowId::Fragment;
    auto first = make_result(first_storage_values, 0, row_id);
    auto second = make_result(second_storage_values, 2, row_id);
    first->append(*second);
    first->moveToBegin();
    // Materialization can happen later; the saved convention belongs to the result.
    g_enable_result_reduction_pipeline = !g_enable_result_reduction_pipeline;

    const auto first_row = first->getNextRow(true, true);
    ASSERT_EQ(first_row.size(), size_t(1));
    EXPECT_EQ(v<int64_t>(first_row.front()), int64_t(100));
    const auto second_row = first->getNextRow(true, true);
    ASSERT_EQ(second_row.size(), size_t(1));
    EXPECT_EQ(v<int64_t>(second_row.front()), row_id == LazyRowId::Global ? 100 : 200);
    EXPECT_TRUE(first->getNextRow(true, true).empty());
  }
}

TEST(LazyFetch, UnevenFragmentStartsIncludeTheFirstRow) {
  const SQLTypeInfo ti(kBIGINT, false);
  const std::vector<TargetInfo> targets{
      {false, kMIN, ti, SQLTypeInfo(kNULLT, false), true, false}};
  const auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  const auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                         Executor::UNITARY_EXECUTOR_ID);
  const std::vector<std::vector<int64_t>> values{{11, 13}, {37}, {61, 67, 71}};
  std::vector<std::vector<const int8_t*>> buffers;
  for (const auto& fragment : values) {
    buffers.push_back({reinterpret_cast<const int8_t*>(fragment.data())});
  }
  const std::vector<int64_t> expected{11, 13, 37, 61, 67, 71};
  TestQueryMemoryDescriptor desc(
      executor.get(), expected.size(), QueryDescriptionType::Projection);
  desc.setGroupColWidths({8});
  desc.addColSlotInfo({{8, 8}});
  for (const auto convention : {LazyRowId::Fragment, LazyRowId::Global}) {
    ResultSet rows(targets,
                   {{true, 0, ti, convention}},
                   buffers,
                   {},
                   {{0}, {2}, {3}},
                   {-1},
                   ExecutorDeviceType::CPU,
                   0,
                   -1,
                   desc,
                   owner,
                   0,
                   0);
    auto* buffer = rows.allocateStorage({0})->getUnderlyingBuffer();
    for (size_t i = 0; i < expected.size(); ++i) {
      auto* row = buffer + i * desc.getRowSize();
      write_int(row, i, 8);
      write_int(row + desc.getColOffInBytes(0), i, 8);
    }
    for (const auto value : expected) {
      const auto row = rows.getNextRow(false, false);
      ASSERT_EQ(1u, row.size());
      EXPECT_EQ(value, v<int64_t>(row[0]));
    }
    EXPECT_TRUE(rows.getNextRow(false, false).empty());
  }
}

TEST(LazyFetch, DeferredPhysicalCoverageAfterTopN) {
  const auto qr = QR::get();
  const auto drop = [&] {
    qr->runDDLStatement("DROP TABLE IF EXISTS lazy_topn_source;");
  };
  drop();
  qr->runDDLStatement("CREATE TABLE lazy_topn_source(x BIGINT) WITH (fragment_size=1);");
  ScopeGuard cleanup = drop;
  qr->runSQL("INSERT INTO lazy_topn_source VALUES (17),(31),(73);",
             ExecutorDeviceType::CPU);
  const auto cat = qr->getCatalog();
  const auto td = cat->getMetadataForTable("lazy_topn_source");
  ASSERT_TRUE(td && td->fragmenter);
  const auto cd = cat->getMetadataForColumn(td->tableId, "x");
  ASSERT_TRUE(cd);
  const auto info = td->fragmenter->getFragmentsForQuery();
  ASSERT_EQ(3u, info.fragments.size());
  auto& dm = cat->getDataMgr();
  DeferredLazyFetchChunks chunks;
  ChunkKey key;
  for (const auto& fragment : info.fragments) {
    ASSERT_EQ(1u, fragment.getNumTuples());
    key = {cat->getCurrentDB().dbId, td->tableId, cd->columnId, fragment.fragmentId};
    chunks.push_back(
        {std::make_shared<DeferredLazyFetchChunk>(*cd, &dm, key, sizeof(int64_t), 1)});
  }
  auto* tail = dm.getChunkBuffer(key, Data_Namespace::CPU_LEVEL, 0, sizeof(int64_t));
  ASSERT_TRUE(tail);
  ScopeGuard unpin = [tail] { tail->unPin(); };

  const auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  const auto& ti = cd->columnType;
  const TargetInfo target{false, kMIN, ti, SQLTypeInfo(kNULLT), false, false};
  TestQueryMemoryDescriptor desc(executor.get(), 3, QueryDescriptionType::Projection);
  desc.setGroupColWidths({8});
  desc.addColSlotInfo({{8, 8}});
  desc.addColSlotInfo({{8, 8}});
  ResultSet rows({target, target},
                 {{false, -1, SQLTypeInfo(kNULLT)}, {true, 0, ti, LazyRowId::Global}},
                 {{nullptr}, {nullptr}, {nullptr}},
                 {},
                 {{0, 0}, {1, 1}, {2, 2}},
                 {1, 1},
                 ExecutorDeviceType::CPU,
                 0,
                 -1,
                 desc,
                 owner,
                 0,
                 0);
  rows.setDeferredLazyFetchChunks(chunks);
  auto* buffer = rows.allocateStorage({0, 0})->getUnderlyingBuffer();
  for (size_t i = 0; i < 3; ++i) {
    auto* row = buffer + i * desc.getRowSize();
    write_int(row, i, 8);
    write_int(row + desc.getColOffInBytes(0), 10 + i, 8);
    write_int(row + desc.getColOffInBytes(1), i, 8);
  }
  rows.sort({{1, true, false}}, 1, ExecutorDeviceType::CPU, executor.get());
  ASSERT_EQ((Permutation{2}), rows.getPermutationBuffer());
  const auto before = tail->getPinCount();
  rows.materializeDeferredLazyFetchColumnsForAllRows({1});
  // Check coverage independently of value decoding: the selected tail chunk
  // must be retained before a reader can rely on the all-rows promise.
  ASSERT_GT(tail->getPinCount(), before);
  const auto row = rows.getRowAtNoTranslations(0);
  ASSERT_EQ(2u, row.size());
  EXPECT_EQ(int64_t{73}, v<int64_t>(row[1]));
}

TEST(LazyFetch, SortedTemporaryJoinAcrossFragments) {
  const auto qr = QR::get();
  ScopeGuard restore = [pipeline = g_enable_result_reduction_pipeline,
                        deferred = g_enable_deferred_lazy_fetch,
                        cache = g_use_query_resultset_cache,
                        retry = g_allow_cpu_retry,
                        step = g_allow_query_step_cpu_retry] {
    g_enable_result_reduction_pipeline = pipeline;
    g_enable_deferred_lazy_fetch = deferred;
    g_use_query_resultset_cache = cache;
    g_allow_cpu_retry = retry;
    g_allow_query_step_cpu_retry = step;
  };
  g_allow_cpu_retry = g_allow_query_step_cpu_retry = g_use_query_resultset_cache = false;
  const auto drop = [&] {
    qr->runDDLStatement("DROP TABLE IF EXISTS r9x_ss;");
    qr->runDDLStatement("DROP TABLE IF EXISTS r9x_ssb;");
  };
  drop();
  ScopeGuard cleanup = drop;
  qr->runDDLStatement(
      "CREATE TABLE r9x_ss (x INT, w INT, z INT) WITH (FRAGMENT_SIZE=2);");
  qr->runDDLStatement("CREATE TABLE r9x_ssb (x INT, v INT);");
  qr->runSQL(
      "INSERT INTO r9x_ss VALUES (1,1001,1),(2,1002,0),(3,1003,1),"
      "(4,1004,1),(5,1005,1),(6,1006,1);",
      ExecutorDeviceType::CPU);
  qr->runSQL(
      "INSERT INTO r9x_ssb VALUES (1,7),(2,8),(3,9),(4,10),(5,11),(6,12),"
      "(7,13),(8,14),(9,15),(10,16);",
      ExecutorDeviceType::CPU);
  using Pairs = std::vector<std::pair<int64_t, int64_t>>;
  for (const auto dt : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    if (skip_tests(dt)) {
      continue;
    }
    for (const bool pipeline : {false, true}) {
      g_enable_result_reduction_pipeline = pipeline;
      for (const bool deferred : {false, true}) {
        g_enable_deferred_lazy_fetch = deferred;
        SCOPED_TRACE(::testing::Message() << "device=" << dt << " pipeline=" << pipeline
                                          << " deferred=" << deferred);
        const auto check = [&](const std::string& order, const Pairs& expected) {
          const auto rows = qr->runSQL(
              "SELECT a.x, b.v FROM (SELECT x, w FROM r9x_ss "
              "WHERE z > 0 ORDER BY " +
                  order + ") a JOIN r9x_ssb b ON a.x = b.x;",
              dt);
          Pairs actual;
          for (size_t i = 0; i < expected.size(); ++i) {
            const auto row = rows->getNextRow(false, false);
            ASSERT_EQ(2u, row.size());
            actual.emplace_back(v<int64_t>(row[0]), v<int64_t>(row[1]));
          }
          EXPECT_TRUE(rows->getNextRow(false, false).empty());
          std::sort(actual.begin(), actual.end());
          EXPECT_EQ(expected, actual);
        };
        check("w LIMIT 4", {{1, 7}, {3, 9}, {4, 10}, {5, 11}});
        check("w DESC LIMIT 2 OFFSET 1", {{4, 10}, {5, 11}});
      }
    }
  }
}

TEST(LazyFetch, UnsortedProjectionAcrossFragments) {
  const auto qr = QR::get();
  ScopeGuard restore = [pipeline = g_enable_result_reduction_pipeline,
                        deferred = g_enable_deferred_lazy_fetch,
                        cache = g_use_query_resultset_cache,
                        retry = g_allow_cpu_retry,
                        step = g_allow_query_step_cpu_retry] {
    g_enable_result_reduction_pipeline = pipeline;
    g_enable_deferred_lazy_fetch = deferred;
    g_use_query_resultset_cache = cache;
    g_allow_cpu_retry = retry;
    g_allow_query_step_cpu_retry = step;
  };
  g_allow_cpu_retry = g_allow_query_step_cpu_retry = g_use_query_resultset_cache = false;
  const auto drop = [&] {
    qr->runDDLStatement("DROP TABLE IF EXISTS lazy_projection_38;");
  };
  drop();
  qr->runDDLStatement(
      "CREATE TABLE lazy_projection_38(x INT, y INT, z INT) WITH (fragment_size=2);");
  ScopeGuard cleanup = drop;
  qr->runSQL(
      "INSERT INTO lazy_projection_38 VALUES "
      "(11,101,1),(13,103,0),(37,107,1),(61,109,1),(67,113,1);",
      ExecutorDeviceType::CPU);
  const auto td = qr->getCatalog()->getMetadataForTable("lazy_projection_38");
  ASSERT_TRUE(td && td->fragmenter);
  const auto table_info = td->fragmenter->getFragmentsForQuery();
  std::vector<size_t> fragment_sizes;
  for (const auto& fragment : table_info.fragments) {
    fragment_sizes.push_back(fragment.getNumTuples());
  }
  ASSERT_EQ((std::vector<size_t>{2, 2, 1}), fragment_sizes);
  const std::vector<std::pair<int64_t, int64_t>> expected{
      {11, 101}, {37, 107}, {61, 109}, {67, 113}};
  for (const auto dt : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    if (skip_tests(dt)) {
      continue;
    }
    for (const bool pipeline : {false, true}) {
      g_enable_result_reduction_pipeline = pipeline;
      for (const bool deferred : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "device=" << dt << " pipeline=" << pipeline
                                          << " deferred=" << deferred);
        g_enable_deferred_lazy_fetch = deferred;
        const auto rows = qr->runSQL("SELECT x,y FROM lazy_projection_38 WHERE z>0;", dt);
        ASSERT_EQ(dt, rows->getDeviceType());
        ASSERT_EQ(2u, rows->getLazyFetchInfo().size());
        ASSERT_EQ(2u, rows->getQueryMemDesc().targetGroupbyIndicesSize());
        for (size_t target = 0; target < 2; ++target) {
          const auto& info = rows->getLazyFetchInfo()[target];
          ASSERT_TRUE(info.is_lazily_fetched);
          EXPECT_EQ(0, rows->getQueryMemDesc().getTargetGroupbyIndex(target));
          EXPECT_EQ(pipeline ? LazyRowId::StorageLocal : LazyRowId::Fragment,
                    info.row_id);
        }
        std::vector<std::pair<int64_t, int64_t>> got;
        for (size_t i = 0; i < expected.size(); ++i) {
          const auto row = rows->getNextRow(false, false);
          ASSERT_EQ(2u, row.size());
          got.emplace_back(v<int64_t>(row[0]), v<int64_t>(row[1]));
        }
        EXPECT_TRUE(rows->getNextRow(false, false).empty());
        std::sort(got.begin(), got.end());
        EXPECT_EQ(expected, got);
      }
    }
  }
}

TEST(Reduce, LoneHostGroupKeepsKnownEmptyCount) {
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  for (const auto type : {QueryDescriptionType::GroupByPerfectHash,
                          QueryDescriptionType::GroupByBaselineHash}) {
    QueryMemoryDescriptor desc(type, 0, 3, false, {8});
    desc.addColSlotInfo({std::make_tuple(int8_t{8}, int8_t{8})});
    desc.setAllTargetGroupbyIndices({0});
    desc.setEntryCount(4);
    ResultSet result(make_dense_baseline_append_test_targets(),
                     ExecutorDeviceType::CPU,
                     desc,
                     owner,
                     0,
                     0);
    auto* buffer = result.allocateStorage({0})->getUnderlyingBuffer();
    for (size_t i = 0; i < desc.getEntryCount(); ++i) {
      write_key(EMPTY_KEY_64, buffer + i * desc.getRowSize(), 8);
    }
    ASSERT_FALSE(result.definitelyHasNoRows());
    ASSERT_EQ(result.rowCount(), 0u);
    result.materializeAndReleaseDeviceFragments();
    // Unlike rowCount(), this does not rescan the group table.
    EXPECT_TRUE(result.definitelyHasNoRows());
  }
}

#ifdef HAVE_CUDA
TEST(GpuGroupByCopyBack, SparseCompactAndDeferredDestinations) {
  if (skip_tests(ExecutorDeviceType::GPU)) {
    GTEST_SKIP() << "Requires one GPU";
  }
  auto& data_mgr = Catalog_Namespace::SysCatalog::instance().getDataMgr();
  auto mgr = data_mgr.getCudaMgr();
  CUcontext caller{};
  ASSERT_EQ(CUDA_SUCCESS, cuCtxGetCurrent(&caller));
  ScopeGuard restore = [caller,
                        pipeline = g_enable_result_reduction_pipeline,
                        budget = g_max_memory_allocation_size] {
    g_enable_result_reduction_pipeline = pipeline;
    g_max_memory_allocation_size = budget;
    EXPECT_EQ(CUDA_SUCCESS, cuCtxSetCurrent(caller));
  };
  mgr->setContext(0);
  const auto stream = mgr->getDeviceTransferStream(0);
  const auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  const auto targets =
      generate_custom_agg_target_infos({}, {kCOUNT}, {kBIGINT}, {kBIGINT});
  const std::vector<int64_t> init{0};
  constexpr size_t row_bytes = 2 * sizeof(int64_t);
  constexpr unsigned threads = 32;
  constexpr size_t shared_entries = 1000000;  // The shared-table count gate.
  struct Case {
    const char* name;
    unsigned blocks;
    size_t entries, host_bytes;
    bool pipeline, deferred, small_budget, expect_compact;
  };
  for (const auto c :
       {Case{"shared normal",
             1,
             shared_entries,
             shared_entries * row_bytes,
             false,
             false,
             false,
             false},
        Case{"shared compact",
             1,
             shared_entries,
             shared_entries * row_bytes,
             true,
             false,
             false,
             true},
        Case{"block normal", 2, 4, 4 * row_bytes, false, false, false, false},
        Case{"union fits exactly", 2, 4, 5 * row_bytes, true, false, false, true},
        Case{"union exceeds first host table",
             2,
             4,
             4 * row_bytes,
             true,
             false,
             false,
             false},
        Case{"retain device union", 2, 4, sizeof(int64_t), true, true, false, true},
        Case{
            "promote deferred sparse", 2, 4, sizeof(int64_t), true, true, true, false}}) {
    SCOPED_TRACE(c.name);
    const size_t stride = c.entries * row_bytes;
    g_enable_result_reduction_pipeline = c.pipeline;
    g_max_memory_allocation_size = c.small_budget ? stride : (size_t(64) << 20);
    ColSlotContext slots;
    slots.addColumn({{8, 8}});
    const QueryMemoryDescriptor desc(
        executor.get(),
        {},
        {},
        false,
        false,
        false,
        0,
        ColRangeInfo{QueryDescriptionType::GroupByBaselineHash, 0, 0, 0, false},
        slots,
        {8},
        8,
        {-1},
        {},
        c.entries,
        {},
        /*nmode_targets=*/0,
        {},
        false,
        false,
        false,
        false,
        false,
        false);
    ASSERT_EQ(row_bytes, desc.getRowSize());
    ASSERT_EQ(c.blocks == 1, desc.blocksShareMemory());

    // Refuse an oversized transfer before calling CUDA, even on a test regression.
    struct CheckedAllocator : CudaAllocator {
      using CudaAllocator::CudaAllocator;
      const void* first{};
      size_t capacity{}, sparse_bytes{};
      void copyFromDevice(void* dst,
                          const void* src,
                          size_t bytes,
                          std::optional<std::string_view> tag) const override {
        if ((dst == first && bytes > capacity) ||
            (tag == "Group-by buffer" && sparse_bytes > capacity)) {
          throw std::length_error("GPU copy requested an undersized test destination");
        }
        CudaAllocator::copyFromDevice(dst, src, bytes, tag);
      }
    } alloc(&data_mgr, 0, stream);
    auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                     Executor::UNITARY_EXECUTOR_ID);
    std::vector<std::unique_ptr<ResultSet>> results;
    std::vector<int64_t*> destinations(c.blocks * threads);
    std::vector<int64_t> input(c.blocks * c.entries * 2, 0);
    std::map<int64_t, int64_t> expected;
    for (unsigned block = 0; block < c.blocks; ++block) {
      auto* table = input.data() + block * c.entries * 2;
      for (size_t i = 0; i < c.entries; ++i) {
        table[2 * i] = EMPTY_KEY_64;
      }
      for (auto key : block ? std::vector<int64_t>{11, 29, 31}
                            : std::vector<int64_t>{11, 17, 17, 23}) {
        auto* count = get_group_value(table, c.entries, &key, 1, 8, 2);
        ASSERT_NE(nullptr, count);
        ++*count;
        ++expected[key];
      }
      auto rs = std::make_unique<ResultSet>(targets,
                                            std::vector<ColumnLazyFetchInfo>{},
                                            std::vector<std::vector<const int8_t*>>{},
                                            ColumnBufferLayouts{},
                                            std::vector<std::vector<int64_t>>{},
                                            std::vector<int64_t>{},
                                            ExecutorDeviceType::GPU,
                                            0,
                                            0,
                                            desc,
                                            owner,
                                            threads,
                                            c.blocks);
      auto* host = owner->allocate(c.host_bytes);
      memset(host, 0, c.host_bytes);
      rs->allocateStorage(host, init, nullptr, c.host_bytes);
      destinations[block * threads] = reinterpret_cast<int64_t*>(host);
      results.push_back(std::move(rs));
    }
    alloc.first = destinations.front();
    alloc.capacity = results.front()->getStorageBufferSizeBytes();
    alloc.sparse_bytes = stride;
    auto* source = alloc.alloc(stride * c.blocks);
    alloc.copyToDevice(source, input.data(), stride * c.blocks, "baseline input");
    const auto checkpoint = alloc.allocationCheckpoint();
    int8_t* compact_device{};
    bool sparse_copy{}, promoted{};
    auto rows = copy_group_by_buffers_from_gpu(
        alloc,
        destinations,
        stride,
        alloc.capacity,
        source,
        desc,
        threads,
        c.blocks,
        0,
        stream,
        false,
        false,
        &targets,
        &init,
        &compact_device,
        c.deferred,
        false,
        &sparse_copy,
        nullptr,
        nullptr,
        nullptr,
        [&](size_t bytes) {
          if (!c.deferred || promoted || bytes != stride) {
            throw std::logic_error("Unexpected sparse host allocation");
          }
          for (unsigned block = 0; block < c.blocks; ++block) {
            destinations[block * threads] = reinterpret_cast<int64_t*>(
                results[block]->replaceDeferredBufferForCopyBack(bytes));
          }
          promoted = true;
          alloc.first = destinations.front();
          return alloc.capacity = results.front()->getStorageBufferSizeBytes();
        });
    EXPECT_EQ(c.small_budget, promoted);
    ASSERT_EQ(c.expect_compact, rows.has_value());
    EXPECT_EQ(!c.expect_compact, sparse_copy);
    ASSERT_EQ(c.expect_compact, compact_device != nullptr);
    if (!c.pipeline) {
      EXPECT_EQ(checkpoint, alloc.allocationCheckpoint());
    }
    if (rows) {
      ASSERT_EQ(expected.size(), *rows);
      std::vector<int64_t> retained(*rows * 2);
      if (c.deferred) {
        EXPECT_EQ(sizeof(int64_t), results.front()->getStorageBufferSizeBytes());
        EXPECT_EQ(0, *destinations.front());
        alloc.copyFromDevice(
            retained.data(), compact_device, *rows * row_bytes, "verify union");
      }
      const auto* output = c.deferred ? retained.data() : destinations.front();
      std::map<int64_t, int64_t> actual;
      for (size_t i = 0; i < *rows; ++i) {
        actual.emplace(output[2 * i], output[2 * i + 1]);
      }
      EXPECT_EQ(expected, actual);
    } else {
      for (unsigned block = 0; block < c.blocks; ++block) {
        ASSERT_GE(results[block]->getStorageBufferSizeBytes(), stride);
        EXPECT_EQ(0,
                  memcmp(results[block]->getStorage()->getUnderlyingBuffer(),
                         input.data() + block * c.entries * 2,
                         stride));
      }
    }
  }
}

TEST(VarlenPayload, AppendedRowsReadFromOwningDevice) {
  auto& data_mgr = Catalog_Namespace::SysCatalog::instance().getDataMgr();
  const auto mgr = data_mgr.getCudaMgr();
  if (!mgr || mgr->getDeviceCount() < 2) {
    GTEST_SKIP() << "Requires two GPUs";
  }
  CUcontext original{};
  ASSERT_EQ(CUDA_SUCCESS, cuCtxGetCurrent(&original));
  ScopeGuard restore = [original,
                        pipeline = g_enable_result_reduction_pipeline,
                        peer = g_enable_temporary_resultset_payload_peer_access] {
    g_enable_result_reduction_pipeline = pipeline;
    g_enable_temporary_resultset_payload_peer_access = peer;
    EXPECT_EQ(CUDA_SUCCESS, cuCtxSetCurrent(original));
  };

  const auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  const auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                         executor->getExecutorId());
  const SQLTypeInfo text_ti(kTEXT, false, kENCODING_NONE);
  const SQLTypeInfo array_ti(kARRAY, kENCODING_NONE, 0, kINT);
  const std::vector<TargetInfo> targets{
      {false, kMIN, text_ti, SQLTypeInfo(kNULLT), true, false},
      {false, kMIN, array_ti, SQLTypeInfo(kNULLT), true, false}};
  TestQueryMemoryDescriptor desc(executor.get(), 1, QueryDescriptionType::Projection);
  desc.setGroupColWidths({8});
  desc.addColSlotInfo({{8, 8}, {8, 8}});
  desc.addColSlotInfo({{8, 8}, {8, 8}});
  std::array<std::unique_ptr<ResultSet>, 2> partials;
  std::weak_ptr<CudaAllocator> appended_allocator;
  std::array<std::string, 2> strings;
  std::array<std::array<int32_t, 11>, 2> arrays;
  for (int device : {0, 1}) {
    mgr->setContext(device);
    const auto stream = mgr->getDeviceTransferStream(device);
    auto allocator = std::make_shared<CudaAllocator>(&data_mgr, device, stream);
    auto* base = allocator->alloc(128);
    auto* str = base + 5;
    auto* arr = base + 52;
    strings[device] = std::string(37, device ? 'b' : 'a');
    for (size_t i = 0; i < arrays[device].size(); ++i) {
      arrays[device][i] = device * 100 + static_cast<int32_t>(i) - 7;
    }
    const auto str_extent = mgr->findAllocationExtent(reinterpret_cast<CUdeviceptr>(str));
    const auto arr_extent = mgr->findAllocationExtent(reinterpret_cast<CUdeviceptr>(arr));
    ASSERT_TRUE(str_extent && arr_extent);
    ASSERT_EQ(str_extent->checkedDevice(strings[device].size()), device);
    ASSERT_EQ(arr_extent->checkedDevice(sizeof(arrays[device])), device);
    allocator->copyToDevice(
        str, strings[device].data(), strings[device].size(), "varlen text");
    allocator->copyToDevice(
        arr, arrays[device].data(), sizeof(arrays[device]), "varlen array");
    ASSERT_EQ(CUDA_SUCCESS, cuStreamSynchronize(stream));
    auto& partial = partials[device];
    partial = std::make_unique<ResultSet>(targets,
                                          std::vector<ColumnLazyFetchInfo>{},
                                          std::vector<std::vector<const int8_t*>>{},
                                          ColumnBufferLayouts{},
                                          std::vector<std::vector<int64_t>>{},
                                          std::vector<int64_t>{},
                                          ExecutorDeviceType::GPU,
                                          device,
                                          -1,
                                          desc,
                                          owner,
                                          0,
                                          0);
    partial->setCudaAllocator(allocator);
    if (device == 1) {
      appended_allocator = allocator;
    }
    auto* row = partial->allocateStorage({0, 0, 0, 0})->getUnderlyingBuffer();
    write_int(row, device, 8);
    write_int(row + desc.getColOffInBytes(0), reinterpret_cast<int64_t>(str), 8);
    write_int(row + desc.getColOffInBytes(1), strings[device].size(), 8);
    write_int(row + desc.getColOffInBytes(2), reinterpret_cast<int64_t>(arr), 8);
    write_int(row + desc.getColOffInBytes(3), arrays[device].size(), 8);
  }

  auto& result = *partials[0];
  result.append(*partials[1]);
  partials[1].reset();
  ASSERT_FALSE(appended_allocator.expired());
  ASSERT_TRUE(result.hasMultipleStorages());
  ASSERT_EQ(0, result.getCudaAllocator()->getDeviceId());
  for (const bool pipeline : {false, true}) {
    for (const bool peer : {false, true}) {
      g_enable_result_reduction_pipeline = pipeline;
      g_enable_temporary_resultset_payload_peer_access = peer;
      result.moveToBegin();
      for (int device : {0, 1}) {
        SCOPED_TRACE(::testing::Message() << "source=" << device << " pipeline="
                                          << pipeline << " peer=" << peer);
        mgr->setContext(0);
        const auto row = result.getNextRow(false, false);
        ASSERT_EQ(2u, row.size());
        EXPECT_EQ(strings[device], boost::get<std::string>(v<NullableString>(row[0])));
        const auto values = boost::get<ArrayTargetValue>(row[1]);
        ASSERT_TRUE(values);
        ASSERT_EQ(arrays[device].size(), values->size());
        for (size_t i = 0; i < values->size(); ++i) {
          EXPECT_EQ(arrays[device][i], boost::get<int64_t>((*values)[i]));
        }
      }
      EXPECT_TRUE(result.getNextRow(false, false).empty());
    }
  }
  partials[0].reset();
  EXPECT_TRUE(appended_allocator.expired());
}

TEST(DeviceColumnarFragments, MetadataUsesOwningContextAndRestoresCaller) {
  auto& data_mgr = Catalog_Namespace::SysCatalog::instance().getDataMgr();
  const auto mgr = data_mgr.getCudaMgr();
  if (!mgr || mgr->getDeviceCount() < 2) {
    GTEST_SKIP() << "Requires two GPUs";
  }
  CUcontext original{};
  ASSERT_EQ(CUDA_SUCCESS, cuCtxGetCurrent(&original));
  ScopeGuard restore = [original] { cuCtxSetCurrent(original); };
  for (int device : {0, 1}) {
    mgr->setContext(device);
    const auto stream = mgr->getDeviceTransferStream(device);
    auto owner = std::make_shared<CudaAllocator>(&data_mgr, device, stream);
    const SQLTypeInfo int_type(kINT, false);
    const SQLTypeInfo fp_type(kDOUBLE, false);
    const std::array<int32_t, 3> ints{
        {-7, 13 + device, inline_int_null_value<int32_t>()}};
    const std::array<double, 3> fps{{2.5 + device, -1.25, inline_fp_null_val(fp_type)}};
    auto* ibuf = owner->alloc(sizeof(ints));
    auto* fbuf = owner->alloc(sizeof(fps));
    owner->copyToDevice(ibuf, ints.data(), sizeof(ints), "integer fragment test");
    owner->copyToDevice(fbuf, fps.data(), sizeof(fps), "floating fragment test");
    auto event = owner->recordReadyEvent();
    ASSERT_EQ(CUDA_SUCCESS, cuStreamSynchronize(stream));
    for (bool with_event : {false, true}) {
      for (bool no_current : {false, true}) {
        const CUcontext caller =
            no_current ? nullptr : mgr->getDeviceContexts().at(1 - device);
        // A fresh worker has no context stack left by test initialization.
        std::thread worker([&] {
          if (caller) {
            ASSERT_EQ(CUDA_SUCCESS, cuCtxSetCurrent(caller));
          }
          CUcontext initial{};
          ASSERT_EQ(CUDA_SUCCESS, cuCtxGetCurrent(&initial));
          ASSERT_EQ(caller, initial);
          for (bool fp : {false, true}) {
            ResultSet::DeviceColumnarBufferFragment fragment{
                fp ? fbuf : ibuf, 3, device, owner, with_event ? event : nullptr};
            DeviceColumnFragmentStats stats;
            ASSERT_TRUE(
                compute_device_fragment_stats(fragment, fp ? fp_type : int_type, stats));
            CUcontext current{};
            ASSERT_EQ(CUDA_SUCCESS, cuCtxGetCurrent(&current));
            EXPECT_EQ(caller, current);
            EXPECT_TRUE(stats.has_nulls);
            ASSERT_TRUE(stats.has_values);
            if (fp) {
              EXPECT_EQ(-1.25, stats.fp_min);
              EXPECT_EQ(2.5 + device, stats.fp_max);
            } else {
              EXPECT_EQ(-7, stats.int_min);
              EXPECT_EQ(13 + device, stats.int_max);
            }
          }
        });
        worker.join();
      }
    }
    mgr->setContext(device);
  }
}

TEST(DeviceRowwiseFragments, PerfectHashBinsAreNotLogicalRows) {
  if (!QR::get()->gpusPresent()) {
    GTEST_SKIP() << "GPU not available";
  }

  const SQLTypeInfo bigint(kBIGINT, false);
  const TargetInfo count{true, kCOUNT, bigint, SQLTypeInfo(kNULLT), true, false};
  const std::array<int64_t, 7> bins{{0, 8, 0, 0, 0, 16, 0}};
  const std::array<int64_t, 2> occupied{{8, 16}};
  auto desc = perfect_hash_one_col_desc({count}, 8, 0, bins.size() - 1, {8});
  desc.setHasKeylessHash(true);
  desc.setTargetIdxForKey(0);
  ASSERT_EQ(desc.getRowSize(), sizeof(int64_t));
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  auto& data_mgr = Catalog_Namespace::SysCatalog::instance().getDataMgr();
  auto allocator = std::make_shared<CudaAllocator>(&data_mgr, 0, nullptr);
  auto* device_bins = allocator->alloc(sizeof(bins));
  allocator->copyToDevice(device_bins, bins.data(), sizeof(bins), "Sparse bins");
  auto* device_column = allocator->alloc(sizeof(occupied));
  allocator->copyToDevice(
      device_column, occupied.data(), sizeof(occupied), "Compact counts");

  for (const auto view : {0, 1, 2}) {
    SCOPED_TRACE(view);
    const bool incomplete = view == 0;
    const bool compact = view == 2;
    ResultSet result(
        {count}, {}, {}, {}, {}, {}, ExecutorDeviceType::GPU, 0, -1, desc, owner, 0, 0);
    result.setCudaAllocator(allocator);
    result.allocateStorage(
        owner->allocate(sizeof(int64_t), 0), {0}, nullptr, sizeof(int64_t));
    if (compact) {
      result.setCachedRowCount(occupied.size());
      result.addDeviceColumnarBufferFragment(0, 0, device_column, occupied.size());
      result.markDeviceColumnarFragmentsCoverLogicalRows();
      result.markDeviceColumnarFragmentsFormDenseCpuRows();
    }
    result.addDeviceRowwiseBufferFragment(
        0, device_bins, incomplete ? bins.size() - 1 : bins.size());
    if (incomplete) {
      EXPECT_FALSE(result.canDeferDeviceColumnarCpuMaterialization());
      continue;
    }
    ASSERT_TRUE(result.canDeferDeviceColumnarCpuMaterialization());
    result.markDeviceColumnarCpuStorageInvalid();
    std::vector<ResultSet::DeviceRowwiseBufferFragment> fragments;
    ASSERT_TRUE(result.getDeviceRowwiseBufferFragments(fragments));
    ASSERT_EQ(fragments.size(), size_t(1));
    EXPECT_EQ(fragments.front().entry_count, bins.size());
    std::vector<ResultSet::DeviceColumnarBufferFragment> columns;
    ASSERT_EQ(result.getDeviceColumnarBufferFragments(0, sizeof(int64_t), columns),
              compact);
    EXPECT_EQ(result.rowCount(), occupied.size());
    EXPECT_EQ(result.entryCount(), bins.size());
    for (int read = 0; read < 2; ++read) {
      result.materializeDeviceColumnarCpuStorageIfNeeded();
      EXPECT_EQ(result.entryCount(), compact ? occupied.size() : bins.size());
      EXPECT_EQ(result.rowCount(), occupied.size());
      result.moveToBegin();
      for (const auto expected : occupied) {
        const auto row = result.getNextRow(false, false);
        ASSERT_EQ(row.size(), size_t(1));
        EXPECT_EQ(v<int64_t>(row.front()), expected);
      }
      EXPECT_TRUE(result.getNextRow(false, false).empty());
    }
  }

  for (const bool gpu_first : {true, false}) {
    SCOPED_TRACE(gpu_first);
    ResultSet gpu(
        {count}, {}, {}, {}, {}, {}, ExecutorDeviceType::GPU, 0, -1, desc, owner, 0, 0);
    gpu.setCudaAllocator(allocator);
    gpu.allocateStorage(owner->allocate(8, 0), {0}, nullptr, 8);
    gpu.setCachedRowCount(occupied.size());
    gpu.addDeviceColumnarBufferFragment(0, 0, device_column, occupied.size());
    gpu.markDeviceColumnarFragmentsCoverLogicalRows();
    gpu.markDeviceColumnarFragmentsFormDenseCpuRows();
    gpu.addDeviceRowwiseBufferFragment(0, device_bins, bins.size());
    gpu.markDeviceColumnarCpuStorageInvalid();

    const std::array<int64_t, 3> host_bins{{0, 3, 0}};
    auto host_desc = perfect_hash_one_col_desc({count}, 8, 0, host_bins.size() - 1, {8});
    host_desc.setHasKeylessHash(true);
    host_desc.setTargetIdxForKey(0);
    ResultSet cpu({count}, ExecutorDeviceType::CPU, host_desc, owner, 0, 0);
    auto host_buffer = cpu.allocateStorage({0})->getUnderlyingBuffer();
    memcpy(host_buffer, host_bins.data(), sizeof(host_bins));

    auto& combined = gpu_first ? gpu : cpu;
    combined.append(gpu_first ? cpu : gpu);
    ASSERT_EQ(combined.entryCount(), occupied.size() + host_bins.size());
    std::vector<ResultSet::DeviceRowwiseBufferFragment> raw;
    EXPECT_FALSE(combined.getDeviceRowwiseBufferFragments(raw));
    ASSERT_EQ(combined.rowCount(), size_t(3));
    const std::array<int64_t, 3> expected = gpu_first
                                                ? std::array<int64_t, 3>{{8, 16, 3}}
                                                : std::array<int64_t, 3>{{3, 8, 16}};
    combined.moveToBegin();
    for (const auto value : expected) {
      const auto row = combined.getNextRow(false, false);
      ASSERT_EQ(row.size(), size_t(1));
      EXPECT_EQ(v<int64_t>(row.front()), value);
    }
    EXPECT_TRUE(combined.getNextRow(false, false).empty());
  }
}

TEST(DeviceRowwiseFragments, HiddenPerfectKeysSurvivePositionalSumMerge) {
  if (!QR::get()->gpusPresent()) {
    GTEST_SKIP() << "GPU not available";
  }
  const SQLTypeInfo bigint(kBIGINT, true);
  const std::vector<TargetInfo> targets{{true, kSUM, bigint, bigint, false, false}};
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  auto& data_mgr = Catalog_Namespace::SysCatalog::instance().getDataMgr();
  auto allocator = std::make_shared<CudaAllocator>(&data_mgr, 0, nullptr);
  constexpr size_t bins = 7;
  for (const bool keyless : {false, true}) {
    SCOPED_TRACE(keyless);
    auto desc = perfect_hash_one_col_desc(targets, 8, 0, bins - 1);
    desc.setHasKeylessHash(keyless);
    desc.setTargetIdxForKey(0);
    const size_t stride = keyless ? 1 : 2;
    ASSERT_EQ(desc.getRowSize(), stride * sizeof(int64_t));
    std::vector<std::unique_ptr<ResultSet>> partials;
    for (const bool left : {true, false}) {
      auto rs = std::unique_ptr<ResultSet>(new ResultSet(targets,
                                                         {},
                                                         {},
                                                         {},
                                                         {},
                                                         {},
                                                         ExecutorDeviceType::GPU,
                                                         0,
                                                         -1,
                                                         desc,
                                                         owner,
                                                         0,
                                                         0));
      rs->setCudaAllocator(allocator);
      rs->allocateStorage(owner->allocate(8, 0), {0}, nullptr, 8);
      const size_t first_bin = left ? 1 : 2;
      const std::array<int64_t, 2> sums{{left ? 8 : 5, left ? 16 : 4}};
      std::vector<int64_t> raw(bins * stride);
      for (size_t bin = 0; bin < bins; ++bin) {
        const bool present = bin == first_bin || bin == 5;
        if (!keyless) {
          raw[bin * stride] = present ? static_cast<int64_t>(bin) : EMPTY_KEY_64;
        }
        if (present) {
          raw[bin * stride + stride - 1] = sums[bin == 5];
        }
      }
      if (!keyless) {
        // Both sources have two logical rows. Neither their values nor their
        // ranks identify the hidden stored key or its position.
        auto* values = allocator->alloc(sizeof(sums));
        allocator->copyToDevice(values, sums.data(), sizeof(sums), "Partial sums");
        rs->setCachedRowCount(sums.size());
        rs->addDeviceColumnarBufferFragment(0, 0, values, sums.size());
        rs->markDeviceColumnarFragmentsCoverLogicalRows();
        EXPECT_FALSE(rs->canDeferDeviceColumnarCpuMaterialization());
      }
      const auto bytes = raw.size() * sizeof(int64_t);
      auto* physical = allocator->alloc(bytes);
      allocator->copyToDevice(physical, raw.data(), bytes, "Physical group bins");
      rs->addDeviceRowwiseBufferFragment(0, physical, bins);
      ASSERT_TRUE(rs->canDeferDeviceColumnarCpuMaterialization());
      rs->markDeviceColumnarCpuStorageInvalid();
      partials.push_back(std::move(rs));
    }
    std::vector<ResultSet*> inputs{partials[0].get(), partials[1].get()};
    ResultSetManager manager;
    auto* merged = manager.reduce(inputs, Executor::UNITARY_EXECUTOR_ID);
    ASSERT_TRUE(merged);
    merged->invalidateCachedRowCount();
    ASSERT_EQ(merged->entryCount(), bins);
    const std::array<int64_t, bins> expected{{0, 8, 5, 0, 0, 20, 0}};
    const auto* raw =
        reinterpret_cast<const int64_t*>(merged->getStorage()->getUnderlyingBuffer());
    for (size_t i = 0; i < bins; ++i) {
      if (!keyless) {
        EXPECT_EQ(raw[i * stride], expected[i] ? static_cast<int64_t>(i) : EMPTY_KEY_64);
      }
      EXPECT_EQ(raw[i * stride + stride - 1], expected[i]);
    }
    for (int read = 0; read < 2; ++read) {
      merged->moveToBegin();
      for (const int value : {8, 5, 20}) {
        const auto row = merged->getNextRow(false, false);
        ASSERT_EQ(row.size(), size_t(1));
        EXPECT_EQ(v<int64_t>(row.front()), value);
      }
      EXPECT_TRUE(merged->getNextRow(false, false).empty());
    }
  }
}

TEST(DeviceColumnarFragments, ExactGroupByCoverageSuppliesRowCountMetadata) {
  if (!QR::get()->gpusPresent()) {
    GTEST_SKIP() << "GPU not available";
  }

  constexpr size_t entry_count = 2;
  const auto target_infos = make_dense_baseline_append_test_targets();
  auto row_set_mem_owner = std::make_shared<RowSetMemoryOwner>(
      Executor::getArenaBlockSize(), Executor::UNITARY_EXECUTOR_ID);
  ResultSet result(target_infos,
                   std::vector<ColumnLazyFetchInfo>{},
                   std::vector<std::vector<const int8_t*>>{},
                   ColumnBufferLayouts{},
                   std::vector<std::vector<int64_t>>{},
                   std::vector<int64_t>{},
                   ExecutorDeviceType::GPU,
                   0,
                   -1,
                   make_dense_baseline_append_test_descriptor(entry_count),
                   row_set_mem_owner,
                   0,
                   0);
  result.allocateStorage({0});
  result.markBaselineHashDenseForReduction(entry_count);

  auto& data_mgr = Catalog_Namespace::SysCatalog::instance().getDataMgr();
  auto gpu_allocator = std::make_shared<CudaAllocator>(&data_mgr, 0, nullptr);
  result.setCudaAllocator(gpu_allocator);
  const std::array<int64_t, entry_count> device_values{{10, 20}};
  auto* device_column = gpu_allocator->alloc(sizeof(device_values));
  gpu_allocator->copyToDevice(device_column,
                              device_values.data(),
                              sizeof(device_values),
                              "Device fragment metadata row-count test");
  result.addDeviceColumnarBufferFragment(0, 0, device_column, entry_count);
  result.markDeviceColumnarFragmentsCoverLogicalRows();
  result.markDeviceColumnarCpuStorageInvalid();

  // The host hash storage is intentionally not materialized. Complete device-fragment
  // coverage is the authoritative row-count invariant for downstream metadata.
  result.invalidateCachedRowCount();
  std::vector<ResultSet::DeviceColumnarFragmentInfo> fragment_info;
  ASSERT_TRUE(result.getDeviceColumnarFragmentInfo(fragment_info));
  ASSERT_EQ(fragment_info.size(), size_t(1));
  EXPECT_EQ(fragment_info.front().entry_count, entry_count);
  EXPECT_EQ(result.rowCount(), entry_count);

  result.materializeAndReleaseDeviceFragments();
  EXPECT_FALSE(result.getDeviceColumnarFragmentInfo(fragment_info));
  ASSERT_EQ(result.rowCount(), entry_count);
  for (const auto value : device_values) {
    const auto row = result.getNextRow(false, false);
    ASSERT_EQ(row.size(), 1u);
    EXPECT_EQ(v<int64_t>(row.front()), value);
  }
  EXPECT_TRUE(result.getNextRow(false, false).empty());
}

TEST(DeviceRowwiseFragments, ProjectionMaterializesExactDensePrefixOnCpuDemand) {
  if (!QR::get()->gpusPresent()) {
    GTEST_SKIP() << "GPU not available";
  }

  constexpr size_t entry_count = 3;
  const SQLTypeInfo bigint_ti(kBIGINT, false);
  const SQLTypeInfo null_ti(kNULLT, false);
  const std::vector<TargetInfo> target_infos{
      TargetInfo{false, kMIN, bigint_ti, null_ti, true, false},
      TargetInfo{false, kMIN, bigint_ti, null_ti, true, false}};
  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  ASSERT_TRUE(executor);
  QueryMemoryDescriptor query_mem_desc(
      executor.get(), entry_count, QueryDescriptionType::Projection);
  query_mem_desc.addColSlotInfo({std::make_tuple(int8_t(8), int8_t(8))});
  query_mem_desc.addColSlotInfo({std::make_tuple(int8_t(8), int8_t(8))});
  ASSERT_FALSE(query_mem_desc.didOutputColumnar());
  ASSERT_EQ(query_mem_desc.getRowSize(), size_t(2 * sizeof(int64_t)));

  auto row_set_mem_owner = std::make_shared<RowSetMemoryOwner>(
      Executor::getArenaBlockSize(), Executor::UNITARY_EXECUTOR_ID);
  ResultSet result(target_infos,
                   std::vector<ColumnLazyFetchInfo>{},
                   std::vector<std::vector<const int8_t*>>{},
                   ColumnBufferLayouts{},
                   std::vector<std::vector<int64_t>>{},
                   std::vector<int64_t>{},
                   ExecutorDeviceType::GPU,
                   0,
                   -1,
                   query_mem_desc,
                   row_set_mem_owner,
                   0,
                   0);
  result.allocateStorage({0, 0});

  auto& data_mgr = Catalog_Namespace::SysCatalog::instance().getDataMgr();
  auto gpu_allocator = std::make_shared<CudaAllocator>(&data_mgr, 0, nullptr);
  result.setCudaAllocator(gpu_allocator);
  const std::array<int64_t, entry_count * 2> device_rows{{10, 100, 20, 200, 30, 300}};
  auto* device_buffer = gpu_allocator->alloc(sizeof(device_rows));
  gpu_allocator->copyToDevice(device_buffer,
                              device_rows.data(),
                              sizeof(device_rows),
                              "Deferred rowwise projection materialization test");
  result.setCachedRowCount(entry_count);
  result.addDeviceRowwiseBufferFragment(0, device_buffer, entry_count);
  ASSERT_TRUE(result.canDeferDeviceColumnarCpuMaterialization());
  result.markDeviceColumnarCpuStorageInvalid();

  result.moveToBegin();
  for (const auto& expected : std::array<std::array<int64_t, 2>, entry_count>{
           {{{10, 100}}, {{20, 200}}, {{30, 300}}}}) {
    const auto row = result.getNextRow(true, true);
    ASSERT_EQ(row.size(), size_t(2));
    EXPECT_EQ(v<int64_t>(row[0]), expected[0]);
    EXPECT_EQ(v<int64_t>(row[1]), expected[1]);
  }
}

TEST(Append, MixedCpuGpuProjectionDoesNotExposePartialDeviceRows) {
  if (!QR::get()->gpusPresent()) {
    GTEST_SKIP() << "GPU not available";
  }

  const SQLTypeInfo bigint_ti(kBIGINT, false);
  const SQLTypeInfo null_ti(kNULLT, false);
  const std::vector<TargetInfo> target_infos{
      TargetInfo{false, kMIN, bigint_ti, null_ti, true, false}};
  constexpr size_t rows_per_result = 2;
  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  ASSERT_TRUE(executor);
  QueryMemoryDescriptor query_mem_desc(
      executor.get(), rows_per_result, QueryDescriptionType::Projection);
  query_mem_desc.addColSlotInfo({std::make_tuple(int8_t(8), int8_t(8))});
  query_mem_desc.setOutputColumnar(true);
  auto row_set_mem_owner = std::make_shared<RowSetMemoryOwner>(
      Executor::getArenaBlockSize(), Executor::UNITARY_EXECUTOR_ID);

  ResultSet gpu_result(target_infos,
                       std::vector<ColumnLazyFetchInfo>{},
                       std::vector<std::vector<const int8_t*>>{},
                       ColumnBufferLayouts{},
                       std::vector<std::vector<int64_t>>{},
                       std::vector<int64_t>{},
                       ExecutorDeviceType::GPU,
                       0,
                       -1,
                       query_mem_desc,
                       row_set_mem_owner,
                       0,
                       0);
  gpu_result.allocateStorage({0});
  auto& data_mgr = Catalog_Namespace::SysCatalog::instance().getDataMgr();
  auto gpu_allocator = std::make_shared<CudaAllocator>(&data_mgr, 0, nullptr);
  gpu_result.setCudaAllocator(gpu_allocator);
  const std::array<int64_t, rows_per_result> gpu_values{{10, 20}};
  auto* gpu_buffer = gpu_allocator->alloc(sizeof(gpu_values));
  gpu_allocator->copyToDevice(
      gpu_buffer, gpu_values.data(), sizeof(gpu_values), "ResultSet append test");
  gpu_result.addDeviceColumnarBufferFragment(0, 0, gpu_buffer, rows_per_result);
  gpu_result.markDeviceColumnarCpuStorageInvalid();

  std::vector<ResultSet::DeviceColumnarFragmentInfo> fragment_info;
  ASSERT_TRUE(gpu_result.getDeviceColumnarFragmentInfo(fragment_info));

  ResultSet cpu_result(
      target_infos, ExecutorDeviceType::CPU, query_mem_desc, row_set_mem_owner, 0, 0);
  auto* cpu_storage = const_cast<ResultSetStorage*>(cpu_result.allocateStorage({0}));
  auto* cpu_buffer = cpu_storage->getUnderlyingBuffer();
  auto* row_indices = reinterpret_cast<int64_t*>(cpu_buffer);
  row_indices[0] = 0;
  row_indices[1] = 1;
  auto* cpu_values =
      reinterpret_cast<int64_t*>(cpu_buffer + query_mem_desc.getColOffInBytes(0));
  cpu_values[0] = 30;
  cpu_values[1] = 40;
  cpu_result.setCachedRowCount(rows_per_result);

  gpu_result.append(cpu_result);
  fragment_info.clear();
  EXPECT_FALSE(gpu_result.getDeviceColumnarFragmentInfo(fragment_info));
  ASSERT_EQ(gpu_result.rowCount(), size_t(4));
  gpu_result.moveToBegin();
  for (const auto expected : {int64_t(10), int64_t(20), int64_t(30), int64_t(40)}) {
    const auto row = gpu_result.getNextRow(true, true);
    ASSERT_EQ(row.size(), size_t(1));
    EXPECT_EQ(v<int64_t>(row.front()), expected);
  }
}

TEST(Append, BaselineBoundaryRowsCompletePartialDeviceRepresentations) {
  if (!QR::get()->gpusPresent()) {
    GTEST_SKIP() << "GPU not available";
  }

  const auto target_infos = make_dense_baseline_append_test_targets();
  auto row_set_mem_owner = std::make_shared<RowSetMemoryOwner>(
      Executor::getArenaBlockSize(), Executor::UNITARY_EXECUTOR_ID);
  ResultSet target(target_infos,
                   std::vector<ColumnLazyFetchInfo>{},
                   std::vector<std::vector<const int8_t*>>{},
                   ColumnBufferLayouts{},
                   std::vector<std::vector<int64_t>>{},
                   std::vector<int64_t>{},
                   ExecutorDeviceType::GPU,
                   0,
                   -1,
                   make_dense_baseline_append_test_descriptor(2),
                   row_set_mem_owner,
                   0,
                   0);
  target.allocateStorage({0});
  target.markBaselineHashDenseForReduction(2);

  auto& data_mgr = Catalog_Namespace::SysCatalog::instance().getDataMgr();
  auto gpu_allocator = std::make_shared<CudaAllocator>(&data_mgr, 0, nullptr);
  target.setCudaAllocator(gpu_allocator);
  const std::array<int64_t, 2> device_values{{10, 20}};
  auto* device_column = gpu_allocator->alloc(sizeof(device_values));
  gpu_allocator->copyToDevice(device_column,
                              device_values.data(),
                              sizeof(device_values),
                              "Baseline boundary append test column");
  target.addDeviceColumnarBufferFragment(0, 0, device_column, device_values.size());
  target.markDeviceColumnarFragmentsCoverLogicalRows();

  const std::array<int64_t, 2> partial_row{{10, 10}};
  auto* device_row = gpu_allocator->alloc(sizeof(partial_row));
  gpu_allocator->copyToDevice(device_row,
                              partial_row.data(),
                              sizeof(partial_row),
                              "Baseline boundary append test row");
  target.addDeviceRowwiseBufferFragment(0, device_row, 1);
  target.markDeviceColumnarCpuStorageInvalid();

  ResultSet boundary(
      target_infos,
      ExecutorDeviceType::CPU,
      [] {
        auto descriptor = make_dense_baseline_append_test_descriptor(1);
        descriptor.setGroupColCompactWidth(sizeof(int32_t));
        return descriptor;
      }(),
      row_set_mem_owner,
      0,
      0);
  auto* boundary_storage = const_cast<ResultSetStorage*>(boundary.allocateStorage({0}));
  auto* boundary_row =
      reinterpret_cast<int32_t*>(boundary_storage->getUnderlyingBuffer());
  boundary_row[0] = 30;
  boundary.markBaselineHashDenseForReduction(1);

  ASSERT_TRUE(
      target.appendDeviceOnlyColumnarFragmentsFromCpuBaselineHashResult(boundary));
  EXPECT_TRUE(target.isBaselineHashDenseForReduction());
  EXPECT_EQ(target.entryCount(), size_t(3));
  EXPECT_EQ(target.rowCount(), size_t(3));

  std::vector<ResultSet::DeviceRowwiseBufferFragment> rowwise_fragments;
  EXPECT_FALSE(target.getDeviceRowwiseBufferFragments(rowwise_fragments));

  std::vector<ResultSet::DeviceColumnarFragmentInfo> fragment_info;
  ASSERT_TRUE(target.getDeviceColumnarFragmentInfo(fragment_info));
  ASSERT_EQ(fragment_info.size(), size_t(2));
  EXPECT_EQ(fragment_info[0].entry_count, size_t(2));
  EXPECT_EQ(fragment_info[1].entry_count, size_t(1));

  std::vector<ResultSet::DeviceColumnarBufferFragment> column_fragments;
  ASSERT_TRUE(
      target.getDeviceColumnarBufferFragments(0, sizeof(int64_t), column_fragments));
  ASSERT_EQ(column_fragments.size(), size_t(2));
  int64_t appended_value{0};
  column_fragments.back().owner->copyFromDevice(
      &appended_value,
      column_fragments.back().buffer,
      sizeof(appended_value),
      "Baseline boundary append test verification");
  EXPECT_EQ(appended_value, int64_t(30));
}

TEST(ResultSetCache, MaterializesGpuBuffersWithoutRetainingQueryAllocator) {
  if (!QR::get()->gpusPresent()) {
    GTEST_SKIP() << "GPU not available";
  }

  constexpr size_t entry_count = 2;
  const auto target_infos = make_dense_baseline_append_test_targets();
  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  ASSERT_TRUE(executor);
  TestQueryMemoryDescriptor query_mem_desc(
      executor.get(), entry_count, QueryDescriptionType::GroupByBaselineHash);
  query_mem_desc.setGroupColWidths({8});
  query_mem_desc.addColSlotInfo({std::make_tuple(int8_t(8), int8_t(8))});
  const auto row_size = query_mem_desc.getRowSize();
  ASSERT_EQ(row_size, size_t(2 * sizeof(int64_t)));
  auto row_set_mem_owner = std::make_shared<RowSetMemoryOwner>(
      Executor::getArenaBlockSize(), Executor::UNITARY_EXECUTOR_ID);
  auto& data_mgr = Catalog_Namespace::SysCatalog::instance().getDataMgr();
  const std::array<int64_t, entry_count * 2> rows{{1, 10, 2, 20}};

  ResultSetPtr cached_result;
  std::weak_ptr<CudaAllocator> query_allocator_lifetime;
  {
    auto query_result =
        std::make_shared<ResultSet>(target_infos,
                                    std::vector<ColumnLazyFetchInfo>{},
                                    std::vector<std::vector<const int8_t*>>{},
                                    ColumnBufferLayouts{},
                                    std::vector<std::vector<int64_t>>{},
                                    std::vector<int64_t>{},
                                    ExecutorDeviceType::GPU,
                                    0,
                                    -1,
                                    query_mem_desc,
                                    row_set_mem_owner,
                                    0,
                                    0);
    query_result->allocateStorage({0});
    query_result->markBaselineHashDenseForReduction(entry_count);

    auto query_allocator = std::make_shared<CudaAllocator>(&data_mgr, 0, nullptr);
    query_allocator_lifetime = query_allocator;
    query_result->setCudaAllocator(query_allocator);
    auto* query_buffer = query_allocator->alloc(sizeof(rows));
    query_allocator->copyToDevice(
        query_buffer, rows.data(), sizeof(rows), "ResultSet cache query buffer");
    query_result->addDeviceRowwiseBufferFragment(0, query_buffer, entry_count);
    query_result->markDeviceColumnarCpuStorageInvalid();

    cached_result = query_result->copyForCacheInsertion();
    ASSERT_TRUE(cached_result);
    std::vector<ResultSet::DeviceRowwiseBufferFragment> cached_fragments;
    EXPECT_FALSE(cached_result->getDeviceRowwiseBufferFragments(cached_fragments));

    std::array<int64_t, entry_count * 2> cached_rows{};
    const auto* cached_storage = cached_result->getStorage();
    ASSERT_TRUE(cached_storage);
    memcpy(
        cached_rows.data(), cached_storage->getUnderlyingBuffer(), sizeof(cached_rows));
    EXPECT_EQ(cached_rows, rows);
  }

  EXPECT_TRUE(query_allocator_lifetime.expired());
  ASSERT_TRUE(cached_result);
  auto recycled_result = cached_result->copyForCacheRetrieval();
  ASSERT_TRUE(recycled_result);
  std::vector<ResultSet::DeviceRowwiseBufferFragment> recycled_fragments;
  EXPECT_FALSE(recycled_result->getDeviceRowwiseBufferFragments(recycled_fragments));
  std::array<int64_t, entry_count * 2> recycled_rows{};
  const auto* recycled_storage = recycled_result->getStorage();
  ASSERT_TRUE(recycled_storage);
  memcpy(recycled_rows.data(),
         recycled_storage->getUnderlyingBuffer(),
         sizeof(recycled_rows));
  EXPECT_EQ(recycled_rows, rows);
}

TEST(ResultSetCache, CachedEagerGpuProjectionOwnsItsArena) {
  auto* qr = QR::get();
  if (!qr->gpusPresent()) {
    GTEST_SKIP() << "Requires a GPU";
  }
  const auto normal_limit = g_max_cacheable_query_resultset_size_bytes;
  ScopeGuard restore = [normal_limit,
                        pipeline = g_enable_result_reduction_pipeline,
                        cache = g_use_query_resultset_cache,
                        recycler = g_enable_data_recycler,
                        automatic = g_allow_auto_resultset_caching,
                        retry = g_allow_cpu_retry,
                        step = g_allow_query_step_cpu_retry] {
    g_max_cacheable_query_resultset_size_bytes = normal_limit;
    g_enable_result_reduction_pipeline = pipeline;
    g_use_query_resultset_cache = cache;
    g_enable_data_recycler = recycler;
    g_allow_auto_resultset_caching = automatic;
    g_allow_cpu_retry = retry;
    g_allow_query_step_cpu_retry = step;
  };
  g_enable_data_recycler = g_use_query_resultset_cache = true;
  g_allow_auto_resultset_caching = g_allow_cpu_retry = g_allow_query_step_cpu_retry =
      false;
  constexpr auto gpu = ExecutorDeviceType::GPU;
  constexpr auto cpu = ExecutorDeviceType::CPU;
  auto& holder = qr->getExecutor()->getResultSetRecyclerHolder();
  const auto recycler = holder.getResultSetRecycler();
  const auto check_rows = [](const ResultSetPtr& result,
                             const std::multiset<int64_t>& expected) {
    std::multiset<int64_t> actual;
    for (auto row = result->getNextRow(false, false); !row.empty();
         row = result->getNextRow(false, false)) {
      ASSERT_EQ(1u, row.size());
      actual.insert(v<int64_t>(row.front()));
    }
    EXPECT_EQ(expected, actual);
  };
  for (const bool pipeline : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "pipeline=" << pipeline);
    g_enable_result_reduction_pipeline = pipeline;
    qr->runDDLStatement("DROP TABLE IF EXISTS eager_gpu_cache;");
    qr->runDDLStatement("CREATE TABLE eager_gpu_cache(k INT NOT NULL);");
    ScopeGuard drop = [qr] { qr->runDDLStatement("DROP TABLE eager_gpu_cache;"); };
    qr->runSQL("INSERT INTO eager_gpu_cache VALUES(4),(9);", cpu);
    const std::string sql = "SELECT /*+ keep_result */ k + 1 FROM eager_gpu_cache;";

    g_max_cacheable_query_resultset_size_bytes = 1;
    const auto refused = qr->runSQL(sql, gpu);
    const auto key = refused->getQueryPlanHash();
    ASSERT_NE(EMPTY_HASHED_PLAN_DAG_KEY, key);
    ASSERT_GT(refused->getBufferSizeBytes(gpu), 1u);
    ASSERT_FALSE(holder.getCachedQueryResultSet(key));
    check_rows(refused, {5, 10});

    g_max_cacheable_query_resultset_size_bytes = normal_limit;
    auto cold = qr->runSQL(sql, gpu);
    ASSERT_EQ(key, cold->getQueryPlanHash());
    ASSERT_EQ(gpu, cold->getDeviceType());
    ASSERT_TRUE(cold->hasDeviceBufferOwnership());
    ASSERT_TRUE(holder.hasCachedQueryResultSet(key));
    // Inspect the resident entry, not getCachedQueryResultSet's retrieval copy.
    ResultSetPtr resident;
    std::set<QueryPlanHash> visited;
    while (!resident) {
      const auto [entry_key, entry, metadata] =
          recycler->getCachedResultSetWithoutCacheKey(
              visited, DataRecyclerUtil::CPU_DEVICE_IDENTIFIER);
      ASSERT_TRUE(entry);
      ASSERT_TRUE(visited.insert(entry_key).second);
      if (entry_key == key) {
        resident = entry;
      }
    }
    EXPECT_FALSE(resident->hasDeviceBufferOwnership());
    EXPECT_NE(cold->getRowSetMemOwner(), resident->getRowSetMemOwner());
    const auto metric = recycler->getCachedItemMetric(
        CacheItemType::QUERY_RESULTSET, DataRecyclerUtil::CPU_DEVICE_IDENTIFIER, key);
    ASSERT_TRUE(metric);
    EXPECT_EQ(cold->getBufferSizeBytes(gpu), metric->getMemSize());
    const auto refs = metric->getRefCount();
    std::weak_ptr<RowSetMemoryOwner> query_arena = cold->getRowSetMemOwner();
    cold.reset();
    EXPECT_TRUE(query_arena.expired());

    auto hit = qr->runSQL(sql, gpu);
    EXPECT_GT(metric->getRefCount(), refs);
    ASSERT_TRUE(hit->isCached());
    EXPECT_FALSE(hit->hasDeviceBufferOwnership());
    EXPECT_NE(hit->getRowSetMemOwner(), resident->getRowSetMemOwner());
    check_rows(hit, {5, 10});
    std::weak_ptr<RowSetMemoryOwner> hit_arena = hit->getRowSetMemOwner();
    hit.reset();
    EXPECT_TRUE(hit_arena.expired());
    EXPECT_TRUE(holder.hasCachedQueryResultSet(key));

    qr->runSQL("INSERT INTO eager_gpu_cache VALUES(17);", cpu);
    ASSERT_FALSE(holder.getCachedQueryResultSet(key));
    check_rows(qr->runSQL(sql, gpu), {5, 10, 18});
  }
}
#endif

TEST(ResultSetCache, RequiresIndependentVarlenPayloadAtAdmission) {
  ScopeGuard restore = [enabled = g_enable_data_recycler,
                        cache = g_use_query_resultset_cache] {
    g_enable_data_recycler = enabled;
    g_use_query_resultset_cache = cache;
  };
  g_enable_data_recycler = g_use_query_resultset_cache = true;
  auto executor = QR::get()->getExecutor();
  const SQLTypeInfo array_ti(kARRAY, 0, 0, false, kENCODING_NONE, 0, kINT);
  const std::vector<TargetInfo> targets{
      {false, kMIN, array_ti, SQLTypeInfo(kNULLT, false), true, false}};
  TestQueryMemoryDescriptor desc(executor.get(), 1, QueryDescriptionType::Projection);
  desc.setGroupColWidths({8});
  desc.addColSlotInfo({{8, 8}, {8, 8}});
  const auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                         executor->getExecutorId());
  // Only the representation matters at admission. The one row contains a null
  // array; no pointer is manufactured or dereferenced, and no kernel is needed.
  for (auto device : {ExecutorDeviceType::GPU, ExecutorDeviceType::CPU}) {
    auto rows = std::make_shared<ResultSet>(targets, device, desc, owner, 0, 0);
    auto storage = rows->allocateStorage({0, 0});
    const auto bytes = rows->getBufferSizeBytes(device);
    std::memset(storage->getUnderlyingBuffer(), 0, bytes);
    ResultSetRecycler cache;
    constexpr QueryPlanHash key = 62;
    const auto id = DataRecyclerUtil::CPU_DEVICE_IDENTIFIER;
    ASSERT_EQ(device == ExecutorDeviceType::GPU, rows->mayHaveDevicePayload());
    cache.putItemToCache(
        key, rows, CacheItemType::QUERY_RESULTSET, id, bytes, 1, ResultSetMetaInfo({}));
    EXPECT_EQ(device == ExecutorDeviceType::CPU, cache.hasItemInCache(key));
  }
}

namespace {

using OneRow = std::vector<TargetValue>;

/* This class allows to emulate and evaluate ResultSet and it's reduce function.
 * It creates two ResultSet equivalents, populates them with randomly generated data,
 * merges them into one, and provides access to the data contained in the merged set.
 * Comparing these data with the ones received from the ResultSet code reduce procedure
 * run on the same pair of the ResultSet equivalents, allows to evaluate the functionality
 * of the ResultSet code.
 */
class ResultSetEmulator {
 public:
  ResultSetEmulator(int8_t* buff1,
                    int8_t* buff2,
                    const std::vector<TargetInfo>& target_infos,
                    const QueryMemoryDescriptor& query_mem_desc,
                    NumberGenerator& gen1,
                    NumberGenerator& gen2,
                    const size_t perc1,
                    const size_t perc2,
                    const size_t flow,
                    const bool silent)
      :

      rs1_buff(buff1)
      , rs2_buff(buff2)
      , rs_target_infos(target_infos)
      , rs_query_mem_desc(query_mem_desc)
      , rs1_gen(gen1)
      , rs2_gen(gen2)
      , rs1_perc(perc1)
      , rs2_perc(perc2)
      , rs_flow(flow)
      , rs_entry_count(query_mem_desc.getEntryCount())
      , rs_silent(silent) {
    rs_entry_count =
        query_mem_desc.getEntryCount();  // it's set to 10 in "small" query_mem_descriptor
    rs1_groups.resize(rs_entry_count);
    std::fill(rs1_groups.begin(), rs1_groups.end(), false);
    rs2_groups.resize(rs_entry_count);
    std::fill(rs2_groups.begin(), rs2_groups.end(), false);
    rs1_values.resize(rs_entry_count);
    std::fill(rs1_values.begin(), rs1_values.end(), 0);
    rs2_values.resize(rs_entry_count);
    std::fill(rs2_values.begin(), rs2_values.end(), 0);
    rseReducedGroups.resize(rs_entry_count);
    std::fill(rseReducedGroups.begin(), rseReducedGroups.end(), false);

    emulateResultSets();
  }
  ~ResultSetEmulator(){};

  std::queue<std::vector<int64_t>> getReferenceTable() const { return rseReducedTable; }
  std::vector<bool> getReferenceGroupMap() const { return rseReducedGroups; }
  bool getReferenceGroupMapElement(size_t idx) {
    CHECK_LE(idx, rseReducedGroups.size() - 1);
    return rseReducedGroups[idx];
  }
  std::vector<int64_t> getReferenceRow(bool keep_row = false) {
    std::vector<int64_t> rse_reduced_row(rseReducedTable.front());
    rseReducedTable.pop();
    if (keep_row) {
      rseReducedTable.push(rse_reduced_row);
    }
    return rse_reduced_row;
  }
  int64_t rse_get_null_val() {
    int64_t null_val = 0;
    for (const auto& target_info : rs_target_infos) {
      null_val = inline_int_null_val(target_info.sql_type);
      break;  // currently all of TargetInfo's columns used in tests have same type, so
              // the they all share same null_val, and that's why the first column is used
              // here.
    }
    return null_val;
  }
  void print_rse_generated_result_sets() const;
  void print_merged_result_sets(const std::vector<OneRow>& result);

 private:
  void emulateResultSets();
  void createResultSet(size_t rs_perc, std::vector<bool>& rs_groups);
  void mergeResultSets();
  int8_t *rs1_buff, *rs2_buff;
  const std::vector<TargetInfo> rs_target_infos;
  const QueryMemoryDescriptor rs_query_mem_desc;
  NumberGenerator &rs1_gen, &rs2_gen;
  size_t rs1_perc, rs2_perc, rs_flow;
  size_t rs_entry_count;
  bool rs_silent;
  std::vector<bool> rs1_groups;  // true if group is in ResultSet #1
  std::vector<bool> rs2_groups;  // true if group is in ResultSet #2
  std::vector<bool>
      rseReducedGroups;  // true if group is in either ResultSet #1 or ResultSet #2
  std::vector<int64_t> rs1_values;  // generated values for ResultSet #1
  std::vector<int64_t> rs2_values;  // generated values for ResultSet #2
  std::queue<std::vector<int64_t>>
      rseReducedTable;  // combined/reduced values of ResultSet #1 and ResultSet #2

  void rse_fill_storage_buffer_perfect_hash_colwise(int8_t* buff,
                                                    NumberGenerator& generator,
                                                    const std::vector<bool>& rs_groups,
                                                    std::vector<int64_t>& rs_values);
  void rse_fill_storage_buffer_perfect_hash_rowwise(int8_t* buff,
                                                    NumberGenerator& generator,
                                                    const std::vector<bool>& rs_groups,
                                                    std::vector<int64_t>& rs_values);
  void rse_fill_storage_buffer_baseline_colwise(int8_t* buff,
                                                NumberGenerator& generator,
                                                const std::vector<bool>& rs_groups,
                                                std::vector<int64_t>& rs_values);
  void rse_fill_storage_buffer_baseline_rowwise(int8_t* buff,
                                                NumberGenerator& generator,
                                                const std::vector<bool>& rs_groups,
                                                std::vector<int64_t>& rs_values);
  void rse_fill_storage_buffer(int8_t* buff,
                               NumberGenerator& generator,
                               const std::vector<bool>& rs_groups,
                               std::vector<int64_t>& rs_values);
  void print_emulator_diag();
  int64_t rseAggregateKMIN(size_t i);
  int64_t rseAggregateKMAX(size_t i);
  int64_t rseAggregateKAVG(size_t i);
  int64_t rseAggregateKSUM(size_t i);
  int64_t rseAggregateKCOUNT(size_t i);
};

/* top level module to create and fill up ResultSets as well as to generate golden values
 */
void ResultSetEmulator::emulateResultSets() {
  /* generate topology of ResultSet #1 */
  if (!rs_silent) {
    printf("\nResultSetEmulator (ResultSet #1): ");
  }

  createResultSet(rs1_perc, rs1_groups);
  if (!rs_silent) {
    printf("\n");
    for (size_t i = 0; i < rs1_groups.size(); i++) {
      if (rs1_groups[i]) {
        printf("1");
      } else {
        printf("0");
      }
    }
  }

  /* generate topology of ResultSet #2 */
  if (!rs_silent) {
    printf("\nResultSetEmulator (ResultSet #2): ");
  }

  createResultSet(rs2_perc, rs2_groups);
  if (!rs_silent) {
    printf("\n");
    for (size_t i = 0; i < rs2_groups.size(); i++) {
      if (rs2_groups[i]) {
        printf("1");
      } else {
        printf("0");
      }
    }
    printf("\n");
  }

  /* populate both ResultSet's buffers with real data */
  // print_emulator_diag();
  rse_fill_storage_buffer(rs1_buff, rs1_gen, rs1_groups, rs1_values);
  // print_emulator_diag();
  rse_fill_storage_buffer(rs2_buff, rs2_gen, rs2_groups, rs2_values);
  // print_emulator_diag();

  /* merge/reduce data contained in both ResultSets and generate golden values */
  mergeResultSets();
}

/* generate ResultSet topology (create rs_groups and rs_groups_idx vectors) */
void ResultSetEmulator::createResultSet(size_t rs_perc, std::vector<bool>& rs_groups) {
  std::vector<int> rs_groups_idx;
  rs_groups_idx.resize(rs_entry_count);
  std::iota(rs_groups_idx.begin(), rs_groups_idx.end(), 0);
  std::random_device rs_rd;
  std::mt19937 rs_rand_gen(rs_rd());
  std::shuffle(rs_groups_idx.begin(), rs_groups_idx.end(), rs_rand_gen);

  for (size_t i = 0; i < (rs_entry_count * rs_perc / 100); i++) {
    if (!rs_silent) {
      printf(" %i", rs_groups_idx[i]);
    }
    rs_groups[rs_groups_idx[i]] = true;
  }
}

/* merge/reduce data contained in both ResultSets and generate golden values */
void ResultSetEmulator::mergeResultSets() {
  std::vector<int64_t> rse_reduced_row;
  rse_reduced_row.resize(rs_target_infos.size());

  for (size_t j = 0; j < rs_entry_count; j++) {  // iterates through rows
    if (rs1_groups[j] || rs2_groups[j]) {
      rseReducedGroups[j] = true;
      for (size_t i = 0; i < rs_target_infos.size(); i++) {  // iterates through columns
        switch (rs_target_infos[i].agg_kind) {
          case kMIN: {
            rse_reduced_row[i] = rseAggregateKMIN(j);
            break;
          }
          case kMAX: {
            rse_reduced_row[i] = rseAggregateKMAX(j);
            break;
          }
          case kAVG: {
            rse_reduced_row[i] = rseAggregateKAVG(j);
            break;
          }
          case kSUM: {
            rse_reduced_row[i] = rseAggregateKSUM(j);
            break;
          }
          case kCOUNT: {
            rse_reduced_row[i] = rseAggregateKCOUNT(j);
            break;
          }
          default:
            CHECK(false);
        }
      }
      rseReducedTable.push(rse_reduced_row);
    }
  }
}

void ResultSetEmulator::rse_fill_storage_buffer_perfect_hash_colwise(
    int8_t* buff,
    NumberGenerator& generator,
    const std::vector<bool>& rs_groups,
    std::vector<int64_t>& rs_values) {
  const auto key_component_count = rs_query_mem_desc.getKeyCount();
  CHECK(rs_query_mem_desc.didOutputColumnar());
  // initialize the key buffer(s)
  auto col_ptr = buff;
  for (size_t key_idx = 0; key_idx < key_component_count; ++key_idx) {
    auto key_entry_ptr = col_ptr;
    const auto key_bytes = rs_query_mem_desc.groupColWidth(key_idx);
    CHECK_EQ(8, key_bytes);
    for (size_t i = 0; i < rs_entry_count; i++) {
      const auto v = generator.getNextValue();
      if (rs_groups[i]) {
        // const auto v = generator.getNextValue();
        write_key(v, key_entry_ptr, key_bytes);
      } else {
        write_key(EMPTY_KEY_64, key_entry_ptr, key_bytes);
      }
      key_entry_ptr += key_bytes;
    }
    col_ptr = advance_to_next_columnar_key_buff(col_ptr, rs_query_mem_desc, key_idx);
    generator.reset();
  }
  // initialize the value buffer(s)
  size_t slot_idx = 0;
  for (const auto& target_info : rs_target_infos) {
    auto col_entry_ptr = col_ptr;
    const auto col_bytes = rs_query_mem_desc.getPaddedSlotWidthBytes(slot_idx);
    for (size_t i = 0; i < rs_entry_count; i++) {
      int8_t* ptr2{nullptr};
      if (target_info.agg_kind == kAVG) {
        ptr2 = col_entry_ptr + rs_query_mem_desc.getEntryCount() * col_bytes;
      }
      const auto v = generator.getNextValue();
      if (rs_groups[i]) {
        // const auto v = generator.getNextValue();
        rs_values[i] = v;
        if (rs_flow == 2 &&             // null_val test-cases
            i >= rs_entry_count - 4) {  // only the last four rows of RS #1 and RS #2
                                        // exersized for null_val test
          rs_values[i] = -1;
          fill_one_entry_one_col(col_entry_ptr,
                                 col_bytes,
                                 ptr2,
                                 rs_query_mem_desc.getPaddedSlotWidthBytes(slot_idx + 1),
                                 v,
                                 target_info,
                                 false,
                                 true);
        } else {
          fill_one_entry_one_col(col_entry_ptr,
                                 col_bytes,
                                 ptr2,
                                 rs_query_mem_desc.getPaddedSlotWidthBytes(slot_idx + 1),
                                 v,
                                 target_info,
                                 false,
                                 false);
        }
      } else {
        if (rs_flow == 2) {               // null_val test-cases
          if (i >= rs_entry_count - 4) {  // only the last four rows of RS #1 and RS #2
                                          // exersized for null_val test
            rs_values[i] = -1;
          }
          fill_one_entry_one_col(col_entry_ptr,
                                 col_bytes,
                                 ptr2,
                                 rs_query_mem_desc.getPaddedSlotWidthBytes(slot_idx + 1),
                                 rs_query_mem_desc.hasKeylessHash() ? 0 : 0xdeadbeef,
                                 target_info,
                                 true,
                                 true);
        } else {
          fill_one_entry_one_col(col_entry_ptr,
                                 col_bytes,
                                 ptr2,
                                 rs_query_mem_desc.getPaddedSlotWidthBytes(slot_idx + 1),
                                 rs_query_mem_desc.hasKeylessHash() ? 0 : 0xdeadbeef,
                                 target_info,
                                 true,
                                 false);
        }
      }
      col_entry_ptr += col_bytes;
    }
    col_ptr = advance_to_next_columnar_target_buff(col_ptr, rs_query_mem_desc, slot_idx);
    if (target_info.is_agg && target_info.agg_kind == kAVG) {
      col_ptr =
          advance_to_next_columnar_target_buff(col_ptr, rs_query_mem_desc, slot_idx + 1);
    }
    slot_idx = advance_slot(slot_idx, target_info, false);
    generator.reset();
  }
}

void ResultSetEmulator::rse_fill_storage_buffer_perfect_hash_rowwise(
    int8_t* buff,
    NumberGenerator& generator,
    const std::vector<bool>& rs_groups,
    std::vector<int64_t>& rs_values) {
  const auto key_component_count = rs_query_mem_desc.getKeyCount();
  CHECK(!rs_query_mem_desc.didOutputColumnar());
  auto key_buff = buff;
  CHECK_EQ(rs_groups.size(), rs_query_mem_desc.getEntryCount());
  for (size_t i = 0; i < rs_groups.size(); i++) {
    const auto v = generator.getNextValue();
    if (rs_groups[i]) {
      // const auto v = generator.getNextValue();
      rs_values[i] = v;
      auto key_buff_i64 = reinterpret_cast<int64_t*>(key_buff);
      for (size_t key_comp_idx = 0; key_comp_idx < key_component_count; ++key_comp_idx) {
        *key_buff_i64++ = v;
      }
      auto entries_buff = reinterpret_cast<int8_t*>(key_buff_i64);
      if (rs_flow == 2) {               // null_vall test-cases
        if (i >= rs_entry_count - 4) {  // only the last four rows of RS #1 and RS #2
                                        // exersized for null_val test
          rs_values[i] = -1;
          key_buff = fill_one_entry_no_collisions(
              entries_buff, rs_query_mem_desc, v, rs_target_infos, false, true);
        } else {
          key_buff = fill_one_entry_no_collisions(
              entries_buff, rs_query_mem_desc, v, rs_target_infos, false, false);
        }
      } else {
        key_buff = fill_one_entry_no_collisions(
            entries_buff, rs_query_mem_desc, v, rs_target_infos, false);
      }
    } else {
      auto key_buff_i64 = reinterpret_cast<int64_t*>(key_buff);
      for (size_t key_comp_idx = 0; key_comp_idx < key_component_count; ++key_comp_idx) {
        *key_buff_i64++ = EMPTY_KEY_64;
      }
      auto entries_buff = reinterpret_cast<int8_t*>(key_buff_i64);
      if (rs_flow == 2) {               // null_val test-cases
        if (i >= rs_entry_count - 4) {  // only the last four rows of RS #1 and RS #2
                                        // exersized for null_val test
          rs_values[i] = -1;
        }
        key_buff = fill_one_entry_no_collisions(
            entries_buff, rs_query_mem_desc, 0xdeadbeef, rs_target_infos, true, true);
      } else {
        key_buff = fill_one_entry_no_collisions(
            entries_buff, rs_query_mem_desc, 0xdeadbeef, rs_target_infos, true);
      }
    }
  }
}

void ResultSetEmulator::rse_fill_storage_buffer_baseline_colwise(
    int8_t* buff,
    NumberGenerator& generator,
    const std::vector<bool>& rs_groups,
    std::vector<int64_t>& rs_values) {
  CHECK(rs_query_mem_desc.didOutputColumnar());
  const auto key_component_count = rs_query_mem_desc.getKeyCount();
  const auto i64_buff = reinterpret_cast<int64_t*>(buff);
  for (size_t i = 0; i < rs_entry_count; i++) {
    for (size_t key_comp_idx = 0; key_comp_idx < key_component_count; ++key_comp_idx) {
      i64_buff[key_offset_colwise(i, key_comp_idx, rs_entry_count)] = EMPTY_KEY_64;
    }
    size_t target_slot = 0;
    int64_t init_val = 0;
    for (const auto& target_info : rs_target_infos) {
      if (target_info.agg_kind == kCOUNT) {
        init_val = 0;
      } else if (!target_info.sql_type.get_notnull() && target_info.skip_null_val &&
                 (rs_flow == 2)) {  // null_val support
        init_val = inline_int_null_val(target_info.sql_type);
      } else {
        init_val = 0xdeadbeef;
      }
      if (target_info.agg_kind != kAVG) {
        i64_buff[slot_offset_colwise(
            i, target_slot, key_component_count, rs_entry_count)] = init_val;
      } else {
        i64_buff[slot_offset_colwise(
            i, target_slot, key_component_count, rs_entry_count)] = 0;
      }
      target_slot++;
    }
  }
  for (size_t i = 0; i < rs_entry_count; i++) {
    const auto v = generator.getNextValue();
    if (rs_groups[i]) {
      bool null_val = false;
      if ((rs_flow == 2) &&
          (i >= rs_entry_count - 4)) {  // null_val test-cases: last four rows
        rs_values[i] = -1;
        null_val = true;
      } else {
        rs_values[i] = v;
      }
      std::vector<int64_t> key(key_component_count, v);
      auto value_slots =
          get_group_value_columnar(i64_buff, rs_entry_count, &key[0], key.size());
      CHECK(value_slots);
      for (const auto& target_info : rs_target_infos) {
        fill_one_entry_one_col(
            value_slots, v, target_info, rs_entry_count, false, null_val);
        value_slots += rs_entry_count;
        if (target_info.agg_kind == kAVG) {
          value_slots += rs_entry_count;
        }
      }
    }
  }
}

void ResultSetEmulator::rse_fill_storage_buffer_baseline_rowwise(
    int8_t* buff,
    NumberGenerator& generator,
    const std::vector<bool>& rs_groups,
    std::vector<int64_t>& rs_values) {
  CHECK(!rs_query_mem_desc.didOutputColumnar());
  CHECK_EQ(rs_groups.size(), rs_query_mem_desc.getEntryCount());
  const auto key_component_count = rs_query_mem_desc.getKeyCount();
  const auto i64_buff = reinterpret_cast<int64_t*>(buff);
  const auto target_slot_count = get_slot_count(rs_target_infos);
  for (size_t i = 0; i < rs_entry_count; i++) {
    const auto first_key_comp_offset =
        key_offset_rowwise(i, key_component_count, target_slot_count);
    for (size_t key_comp_idx = 0; key_comp_idx < key_component_count; ++key_comp_idx) {
      i64_buff[first_key_comp_offset + key_comp_idx] = EMPTY_KEY_64;
    }
    size_t target_slot = 0;
    int64_t init_val = 0;
    for (const auto& target_info : rs_target_infos) {
      if (target_info.agg_kind == kCOUNT) {
        init_val = 0;
      } else if (!target_info.sql_type.get_notnull() && target_info.skip_null_val &&
                 (rs_flow == 2)) {  // null_val support
        init_val = inline_int_null_val(target_info.sql_type);
      } else {
        init_val = 0xdeadbeef;
      }
      i64_buff[slot_offset_rowwise(
          i, target_slot, key_component_count, target_slot_count)] = init_val;
      target_slot++;
      if (target_info.agg_kind == kAVG) {
        i64_buff[slot_offset_rowwise(
            i, target_slot, key_component_count, target_slot_count)] = 0;
        target_slot++;
      }
    }
  }

  for (size_t i = 0; i < rs_entry_count; i++) {
    const auto v = generator.getNextValue();
    if (rs_groups[i]) {
      std::vector<int64_t> key(key_component_count, v);
      auto value_slots = get_group_value(i64_buff,
                                         rs_entry_count,
                                         &key[0],
                                         key.size(),
                                         sizeof(int64_t),
                                         key_component_count + target_slot_count);
      CHECK(value_slots);
      if ((rs_flow == 2) &&
          (i >= rs_entry_count - 4)) {  // null_val test-cases: last four rows
        rs_values[i] = -1;
        fill_one_entry_baseline(value_slots, v, rs_target_infos, false, true);
      } else {
        rs_values[i] = v;
        fill_one_entry_baseline(value_slots, v, rs_target_infos, false, false);
      }
    }
  }
}

void ResultSetEmulator::rse_fill_storage_buffer(int8_t* buff,
                                                NumberGenerator& generator,
                                                const std::vector<bool>& rs_groups,
                                                std::vector<int64_t>& rs_values) {
  switch (rs_query_mem_desc.getQueryDescriptionType()) {
    case QueryDescriptionType::GroupByPerfectHash: {
      if (rs_query_mem_desc.didOutputColumnar()) {
        rse_fill_storage_buffer_perfect_hash_colwise(
            buff, generator, rs_groups, rs_values);
      } else {
        rse_fill_storage_buffer_perfect_hash_rowwise(
            buff, generator, rs_groups, rs_values);
      }
      break;
    }
    case QueryDescriptionType::GroupByBaselineHash: {
      if (rs_query_mem_desc.didOutputColumnar()) {
        rse_fill_storage_buffer_baseline_colwise(buff, generator, rs_groups, rs_values);
      } else {
        rse_fill_storage_buffer_baseline_rowwise(buff, generator, rs_groups, rs_values);
      }
      break;
    }
    default:
      CHECK(false);
  }
  CHECK(buff);
}

#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#else
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif

void ResultSetEmulator::print_emulator_diag() {
  if (!rs_silent) {
    for (size_t j = 0; j < rs_entry_count; j++) {
      int g1 = 0, g2 = 0;
      if (rs1_groups[j]) {
        g1 = 1;
      }
      if (rs2_groups[j]) {
        g2 = 1;
      }
      printf("\nGroup #%i (%i,%i): Buf1=%lld Buf2=%lld",
             (int)j,
             g1,
             g2,
             static_cast<long long>(rs1_values[j]),
             static_cast<long long>(rs2_values[j]));
    }
  }
}

#ifdef __clang__
#pragma clang diagnostic pop
#else
#pragma GCC diagnostic pop
#endif

void ResultSetEmulator::print_rse_generated_result_sets() const {
  printf("\nResultSet #1 Final Groups: ");
  for (size_t i = 0; i < rs1_groups.size(); i++) {
    if (rs1_groups[i]) {
      printf("1");
    } else {
      printf("0");
    }
  }

  printf("\nResultSet #2 Final Groups: ");
  for (size_t i = 0; i < rs2_groups.size(); i++) {
    if (rs2_groups[i]) {
      printf("1");
    } else {
      printf("0");
    }
  }
  printf("\n");
}

void ResultSetEmulator::print_merged_result_sets(const std::vector<OneRow>& result) {
  printf("\n ****** KMIN_DATA_FROM_RS_MERGE_CODE ****** %i", (int)result.size());
  size_t j = 0;
  for (const auto& row : result) {
    const auto ival_0 = v<int64_t>(row[0]);  // kMIN
    const auto ival_1 = v<int64_t>(row[1]);  // kMAX
    const auto ival_2 = v<int64_t>(row[2]);  // kSUM
    const auto ival_3 = v<int64_t>(row[3]);  // kCOUNT
    const auto ival_4 = v<double>(row[4]);   // kAVG
    printf("\n Group #%i KMIN/KMAX/KSUM/KCOUNT from RS_MergeCode: %lld %lld %lld %lld %f",
           (int)j,
           static_cast<long long>(ival_0),
           static_cast<long long>(ival_1),
           static_cast<long long>(ival_2),
           static_cast<long long>(ival_3),
           ival_4);
    j++;
  }

  size_t active_group_count = 0;
  for (size_t j = 0; j < rseReducedGroups.size(); j++) {
    if (rseReducedGroups[j]) {
      active_group_count++;
    }
  }
  printf("\n\n ****** KMIN_DATA_FROM_MERGE_BUFFER_CODE ****** Total: %i, Active: %i",
         (int)rs_entry_count,
         (int)active_group_count);
  size_t num_groups = getReferenceTable().size();
  for (size_t i = 0; i < num_groups; i++) {
    std::vector<int64_t> ref_row = getReferenceRow(true);
    int64_t ref_val_0 = ref_row[0];  // kMIN
    int64_t ref_val_1 = ref_row[1];  // kMAX
    int64_t ref_val_2 = ref_row[2];  // kSUM
    int64_t ref_val_3 = ref_row[3];  // kCOUNT
    int64_t ref_val_4 = ref_row[4];  // kAVG
    printf(
        "\n Group #%i KMIN/KMAX/KSUM/KCOUNT from ReducedBuffer: %lld %lld %lld %lld %f",
        static_cast<int>(i),
        static_cast<long long>(ref_val_0),
        static_cast<long long>(ref_val_1),
        static_cast<long long>(ref_val_2),
        static_cast<long long>(ref_val_3),
        static_cast<double>(ref_val_4));
  }
  printf("\n");
}

int64_t ResultSetEmulator::rseAggregateKMIN(size_t i) {
  int64_t result = rse_get_null_val();

  if (rs1_groups[i] && rs2_groups[i]) {
    if ((rs1_values[i] == -1) && (rs2_values[i] == -1)) {
      return result;
    } else {
      if ((rs1_values[i] != -1) && (rs2_values[i] != -1)) {
        result = std::min(rs1_values[i], rs2_values[i]);
      } else {
        result = std::max(rs1_values[i], rs2_values[i]);
      }
    }
  } else {
    if (rs1_groups[i]) {
      if (rs1_values[i] != -1) {
        result = rs1_values[i];
      }
    } else {
      if (rs2_groups[i]) {
        if (rs2_values[i] != -1) {
          result = rs2_values[i];
        }
      }
    }
  }

  return result;
}

int64_t ResultSetEmulator::rseAggregateKMAX(size_t i) {
  int64_t result = rse_get_null_val();

  if (rs1_groups[i] && rs2_groups[i]) {
    if ((rs1_values[i] == -1) && (rs2_values[i] == -1)) {
      return result;
    } else {
      result = std::max(rs1_values[i], rs2_values[i]);
    }
  } else {
    if (rs1_groups[i]) {
      if (rs1_values[i] != -1) {
        result = rs1_values[i];
      }
    } else {
      if (rs2_groups[i]) {
        if (rs2_values[i] != -1) {
          result = rs2_values[i];
        }
      }
    }
  }

  return result;
}

int64_t ResultSetEmulator::rseAggregateKAVG(size_t i) {
  double result = 0;
  int n1 = 1,
      n2 = 1;  // for test purposes count of elements in each group is 1 (see proc
               // "fill_one_entry_no_collisions")

  if (rs1_groups[i] && rs2_groups[i]) {
    if ((rs1_values[i] == -1) && (rs2_values[i] == -1)) {
      return shared::reinterpret_bits<int64_t>(NULL_DOUBLE);
    }
    int n = 0;
    if (rs1_values[i] != -1) {
      result += rs1_values[i] / n1;
      n++;
    }
    if (rs2_values[i] != -1) {
      result += rs2_values[i] / n2;
      n++;
    }
    if (n > 1) {
      result /= n;
    }
  } else {
    result = NULL_DOUBLE;
    if (rs1_groups[i]) {
      if (rs1_values[i] != -1) {
        result = rs1_values[i] / n1;
      }
    } else {
      if (rs2_groups[i]) {
        if (rs2_values[i] != -1) {
          result = rs2_values[i] / n2;
        }
      }
    }
  }

  return shared::reinterpret_bits<int64_t>(result);
}

int64_t ResultSetEmulator::rseAggregateKSUM(size_t i) {
  int64_t result = 0;

  if (rs1_groups[i] && rs2_groups[i]) {
    if ((rs1_values[i] == -1) && (rs2_values[i] == -1)) {
      return rse_get_null_val();
    }
    if (rs1_values[i] != -1) {
      result += rs1_values[i];
    }
    if (rs2_values[i] != -1) {
      result += rs2_values[i];
    }
  } else {
    result = rse_get_null_val();
    if (rs1_groups[i]) {
      if (rs1_values[i] != -1) {
        result = rs1_values[i];
      }
    } else {
      if (rs2_groups[i]) {
        if (rs2_values[i] != -1) {
          result = rs2_values[i];
        }
      }
    }
  }

  return result;
}

int64_t ResultSetEmulator::rseAggregateKCOUNT(size_t i) {
  int64_t result = 0;

  if (rs1_groups[i] && rs2_groups[i]) {
    if ((rs1_values[i] == -1) && (rs2_values[i] == -1)) {
      return 0;
    }
    if (rs1_values[i] != -1) {
      result += rs1_values[i];
    }
    if (rs2_values[i] != -1) {
      result += rs2_values[i];
    }
  } else {
    if (rs1_groups[i]) {
      if (rs1_values[i] != -1) {
        result = rs1_values[i];
      }
    } else {
      if (rs2_groups[i]) {
        if (rs2_values[i] != -1) {
          result = rs2_values[i];
        }
      }
    }
  }

  return result;
}

constexpr double EPS = 0.01;

bool approx_eq(const double v, const double target, const double eps = EPS) {
  return target - eps < v && v < target + eps;
}

DictRef invalid_dict_ref{DictRef::InvalidDictRef()};
std::shared_ptr<StringDictionary> g_sd =
    std::make_shared<StringDictionary>(invalid_dict_ref, "", false, true);

void test_iterate(const std::vector<TargetInfo>& target_infos,
                  const QueryMemoryDescriptor& query_mem_desc) {
  SQLTypeInfo double_ti(kDOUBLE, false);
  auto row_set_mem_owner = std::make_shared<RowSetMemoryOwner>(
      Executor::getArenaBlockSize(), Executor::UNITARY_EXECUTOR_ID);
  StringDictionaryProxy* sdp =
      row_set_mem_owner->addStringDict(g_sd, {0, 1}, g_sd->storageEntryCount());
  ResultSet result_set(
      target_infos, ExecutorDeviceType::CPU, query_mem_desc, row_set_mem_owner, 0, 0);
  for (size_t i = 0; i < query_mem_desc.getEntryCount(); ++i) {
    sdp->getOrAddTransient(std::to_string(i));
  }
  const auto storage = result_set.allocateStorage();
  EvenNumberGenerator generator;
  fill_storage_buffer(
      storage->getUnderlyingBuffer(), target_infos, query_mem_desc, generator, 2);
  int64_t ref_val{0};
  while (true) {
    const auto row = result_set.getNextRow(true, false);
    if (row.empty()) {
      break;
    }
    CHECK_EQ(target_infos.size(), row.size());
    for (size_t i = 0; i < target_infos.size(); ++i) {
      const auto& target_info = target_infos[i];
      const auto& ti = target_info.agg_kind == kAVG ? double_ti : target_info.sql_type;
      switch (ti.get_type()) {
        case kTINYINT:
        case kSMALLINT:
        case kINT:
        case kBIGINT: {
          const auto ival = v<int64_t>(row[i]);
          ASSERT_EQ(ref_val, ival);
          break;
        }
        case kDOUBLE: {
          const auto dval = v<double>(row[i]);
          ASSERT_NEAR(ref_val, dval, EPS);
          break;
        }
        case kTEXT: {
          const auto sval = v<NullableString>(row[i]);
          ASSERT_EQ(std::to_string(ref_val), boost::get<std::string>(sval));
          break;
        }
        default:
          CHECK(false);
      }
    }
    ref_val += 2;
  }
}

std::vector<TargetInfo> generate_test_target_infos() {
  std::vector<TargetInfo> target_infos;
  SQLTypeInfo int_ti(kINT, false);
  SQLTypeInfo double_ti(kDOUBLE, false);
  SQLTypeInfo null_ti(kNULLT, false);
  target_infos.push_back(TargetInfo{false, kMIN, int_ti, null_ti, true, false});
  target_infos.push_back(TargetInfo{true, kAVG, int_ti, int_ti, true, false});
  target_infos.push_back(TargetInfo{true, kSUM, int_ti, int_ti, true, false});
  target_infos.push_back(TargetInfo{false, kMIN, double_ti, null_ti, true, false});
  {
    SQLTypeInfo dict_string_ti(kTEXT, false);
    dict_string_ti.set_compression(kENCODING_DICT);
    dict_string_ti.set_comp_param(1);
    dict_string_ti.setStringDictKey({0, 1});
    target_infos.push_back(TargetInfo{false, kMIN, dict_string_ti, null_ti, true, false});
  }
  return target_infos;
}

std::vector<TargetInfo> generate_random_groups_target_infos() {
  std::vector<TargetInfo> target_infos;
  SQLTypeInfo int_ti(kINT, true);
  SQLTypeInfo double_ti(kDOUBLE, true);
  // SQLTypeInfo null_ti(kNULLT, false);
  target_infos.push_back(TargetInfo{true, kMIN, int_ti, int_ti, true, false});
  target_infos.push_back(TargetInfo{true, kMAX, int_ti, int_ti, true, false});
  target_infos.push_back(TargetInfo{true, kSUM, int_ti, int_ti, true, false});
  target_infos.push_back(TargetInfo{true, kCOUNT, int_ti, int_ti, true, false});
  target_infos.push_back(TargetInfo{true, kAVG, int_ti, double_ti, true, false});
  return target_infos;
}

std::vector<TargetInfo> generate_random_groups_nullable_target_infos() {
  std::vector<TargetInfo> target_infos;
  SQLTypeInfo int_ti(kINT, false);
  SQLTypeInfo double_ti(kDOUBLE, false);
  target_infos.push_back(TargetInfo{true, kMIN, int_ti, int_ti, true, false});
  target_infos.push_back(TargetInfo{true, kMAX, int_ti, int_ti, true, false});
  target_infos.push_back(TargetInfo{true, kSUM, int_ti, int_ti, true, false});
  target_infos.push_back(TargetInfo{true, kCOUNT, int_ti, int_ti, true, false});
  target_infos.push_back(TargetInfo{true, kAVG, int_ti, double_ti, true, false});
  return target_infos;
}

std::vector<OneRow> get_rows_sorted_by_col(ResultSet& rs, const size_t col_idx) {
  std::list<Analyzer::OrderEntry> order_entries;
  order_entries.emplace_back(1, false, false);
  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  CHECK(executor);
  const bool need_to_initialize_device_ids_to_use = true;
  rs.sort(order_entries,
          0,
          ExecutorDeviceType::CPU,
          executor.get(),
          need_to_initialize_device_ids_to_use);
  std::vector<OneRow> result;

  while (true) {
    const auto row = rs.getNextRow(false, false);
    if (row.empty()) {
      break;
    }
    result.push_back(row);
  }
  return result;
}

#ifndef HAVE_TSAN
void run_reduction(const std::vector<TargetInfo>& target_infos,
                   const QueryMemoryDescriptor& query_mem_desc,
                   NumberGenerator& generator1,
                   NumberGenerator& generator2,
                   const int step) {
  const ResultSetStorage* storage1{nullptr};
  const ResultSetStorage* storage2{nullptr};
  const auto row_set_mem_owner = std::make_shared<RowSetMemoryOwner>(
      Executor::getArenaBlockSize(), Executor::UNITARY_EXECUTOR_ID);
  row_set_mem_owner->addStringDict(g_sd, {1, 1}, g_sd->storageEntryCount());
  const auto rs1 = std::make_unique<ResultSet>(
      target_infos, ExecutorDeviceType::CPU, query_mem_desc, row_set_mem_owner, 0, 0);
  storage1 = rs1->allocateStorage();
  fill_storage_buffer(
      storage1->getUnderlyingBuffer(), target_infos, query_mem_desc, generator1, step);
  const auto rs2 = std::make_unique<ResultSet>(
      target_infos, ExecutorDeviceType::CPU, query_mem_desc, row_set_mem_owner, 0, 0);
  storage2 = rs2->allocateStorage();
  fill_storage_buffer(
      storage2->getUnderlyingBuffer(), target_infos, query_mem_desc, generator2, step);
  ResultSetManager rs_manager;
  std::vector<ResultSet*> storage_set{rs1.get(), rs2.get()};
  rs_manager.reduce(storage_set, Executor::UNITARY_EXECUTOR_ID);
}
#endif

void test_reduce(const std::vector<TargetInfo>& target_infos,
                 const QueryMemoryDescriptor& query_mem_desc,
                 NumberGenerator& generator1,
                 NumberGenerator& generator2,
                 const int step,
                 const bool sort) {
  const ResultSetStorage* storage1{nullptr};
  const ResultSetStorage* storage2{nullptr};
  const auto row_set_mem_owner = std::make_shared<RowSetMemoryOwner>(
      Executor::getArenaBlockSize(), Executor::UNITARY_EXECUTOR_ID);
  row_set_mem_owner->addStringDict(g_sd, {1, 1}, g_sd->storageEntryCount());
  const auto rs1 = std::make_unique<ResultSet>(
      target_infos, ExecutorDeviceType::CPU, query_mem_desc, row_set_mem_owner, 0, 0);
  storage1 = rs1->allocateStorage();
  fill_storage_buffer(
      storage1->getUnderlyingBuffer(), target_infos, query_mem_desc, generator1, step);
  const auto rs2 = std::make_unique<ResultSet>(
      target_infos, ExecutorDeviceType::CPU, query_mem_desc, row_set_mem_owner, 0, 0);
  storage2 = rs2->allocateStorage();
  fill_storage_buffer(
      storage2->getUnderlyingBuffer(), target_infos, query_mem_desc, generator2, step);
  ResultSetManager rs_manager;
  std::vector<ResultSet*> storage_set{rs1.get(), rs2.get()};
  auto result_rs = rs_manager.reduce(storage_set, Executor::UNITARY_EXECUTOR_ID);

  if (sort) {
    std::list<Analyzer::OrderEntry> order_entries;
    order_entries.emplace_back(1, false, false);
    result_rs->sort(order_entries, 0, ExecutorDeviceType::CPU, nullptr);
  }
  const size_t thread_count = cpu_threads();
  const auto row_count = result_rs->rowCount();
  std::vector<std::future<void>> reduction_threads;
  for (size_t thread_idx = 0; thread_idx < thread_count; ++thread_idx) {
    const auto thread_row_count = (row_count + thread_count - 1) / thread_count;
    const auto start_index = thread_idx * thread_row_count;
    const auto end_index = std::min(start_index + thread_row_count, row_count);
    reduction_threads.emplace_back(std::async(
        std::launch::async, [start_index, end_index, result_rs, &target_infos, step] {
          SQLTypeInfo double_ti(kDOUBLE, false);

          for (size_t row_idx = start_index; row_idx < end_index; ++row_idx) {
            const auto row = result_rs->getRowAtNoTranslations(row_idx);
            if (row.empty()) {
              continue;
            }
            ASSERT_EQ(target_infos.size(), row.size());

            for (size_t i = 0; i < target_infos.size(); ++i) {
              const auto& target_info = target_infos[i];
              const auto& ti =
                  target_info.agg_kind == kAVG ? double_ti : target_info.sql_type;
              switch (ti.get_type()) {
                case kTINYINT:
                case kSMALLINT:
                case kINT:
                case kBIGINT: {
                  const auto ival = v<int64_t>(row[i]);
                  const int64_t ref =
                      (target_info.agg_kind == kSUM || target_info.agg_kind == kCOUNT)
                          ? step * row_idx
                          : row_idx;
                  ASSERT_EQ(ref, ival);
                  break;
                }
                case kDOUBLE: {
                  const auto dval = v<double>(row[i]);
                  ASSERT_DOUBLE_EQ(static_cast<double>((target_info.agg_kind == kSUM ||
                                                        target_info.agg_kind == kCOUNT)
                                                           ? step * row_idx
                                                           : row_idx),
                                   dval);
                  break;
                }
                case kTEXT:
                  break;
                default:
                  CHECK(false);
              }
            }
          }
        }));
  }
  for (auto& t : reduction_threads) {
    t.get();
  }
}

void test_reduce_random_groups(const std::vector<TargetInfo>& target_infos,
                               const QueryMemoryDescriptor& query_mem_desc,
                               NumberGenerator& generator1,
                               NumberGenerator& generator2,
                               const int prct1,
                               const int prct2,
                               bool silent,
                               const int flow = 0) {
  SQLTypeInfo double_ti(kDOUBLE, false);
  const ResultSetStorage* storage1{nullptr};
  const ResultSetStorage* storage2{nullptr};
  std::unique_ptr<ResultSet> rs1;
  std::unique_ptr<ResultSet> rs2;
  const auto row_set_mem_owner = std::make_shared<RowSetMemoryOwner>(
      Executor::getArenaBlockSize(), Executor::UNITARY_EXECUTOR_ID);
  switch (query_mem_desc.getQueryDescriptionType()) {
    case QueryDescriptionType::GroupByPerfectHash: {
      rs1.reset(new ResultSet(target_infos,
                              ExecutorDeviceType::CPU,
                              query_mem_desc,
                              row_set_mem_owner,
                              0,
                              0));
      storage1 = rs1->allocateStorage();
      rs2.reset(new ResultSet(target_infos,
                              ExecutorDeviceType::CPU,
                              query_mem_desc,
                              row_set_mem_owner,
                              0,
                              0));
      storage2 = rs2->allocateStorage();
      break;
    }
    case QueryDescriptionType::GroupByBaselineHash: {
      rs1.reset(new ResultSet(target_infos,
                              ExecutorDeviceType::CPU,
                              query_mem_desc,
                              row_set_mem_owner,
                              0,
                              0));
      storage1 = rs1->allocateStorage();
      rs2.reset(new ResultSet(target_infos,
                              ExecutorDeviceType::CPU,
                              query_mem_desc,
                              row_set_mem_owner,
                              0,
                              0));
      storage2 = rs2->allocateStorage();
      break;
    }
    default:
      CHECK(false);
  }

  ResultSetEmulator* rse = new ResultSetEmulator(storage1->getUnderlyingBuffer(),
                                                 storage2->getUnderlyingBuffer(),
                                                 target_infos,
                                                 query_mem_desc,
                                                 generator1,
                                                 generator2,
                                                 prct1,
                                                 prct2,
                                                 flow,
                                                 silent);
  if (!silent) {
    rse->print_rse_generated_result_sets();
  }

  ResultSetManager rs_manager;
  std::vector<ResultSet*> storage_set{rs1.get(), rs2.get()};
  auto result_rs = rs_manager.reduce(storage_set, Executor::UNITARY_EXECUTOR_ID);
  std::queue<std::vector<int64_t>> ref_table = rse->getReferenceTable();
  std::vector<bool> ref_group_map = rse->getReferenceGroupMap();
  const auto result = get_rows_sorted_by_col(*result_rs, 0);
  CHECK(!result.empty());

  if (!silent) {
    rse->print_merged_result_sets(result);
  }

  size_t row_idx = 0;
  int64_t ref_val = 0;
  for (const auto& row : result) {
    CHECK_EQ(target_infos.size(), row.size());
    while (true) {
      if (row_idx >= rse->getReferenceGroupMap().size()) {
        LOG(FATAL) << "Number of groups in reduced result set is more than expected";
      }
      if (rse->getReferenceGroupMapElement(row_idx)) {
        break;
      } else {
        row_idx++;
        continue;
      }
    }
    std::vector<int64_t> ref_row = rse->getReferenceRow();
    for (size_t i = 0; i < target_infos.size(); ++i) {
      ref_val = ref_row[i];
      const auto& target_info = target_infos[i];
      const auto& ti = target_info.agg_kind == kAVG ? double_ti : target_info.sql_type;
      std::string p_tag("");
      if (flow == 2) {  // null_val test-cases
        p_tag += "kNULLT_";
      }
      switch (ti.get_type()) {
        case kSMALLINT:
        case kINT:
        case kBIGINT: {
          const auto ival = v<int64_t>(row[i]);
          switch (target_info.agg_kind) {
            case kMIN: {
              if (!silent) {
                p_tag += "KMIN";
                printf("\n%s row_idx = %i, ref_val = %lld, ival = %lld",
                       p_tag.c_str(),
                       static_cast<int>(row_idx),
                       static_cast<long long>(ref_val),
                       static_cast<long long>(ival));
                if (ref_val != ival) {
                  printf("%21s%s%s", "", p_tag.c_str(), " TEST FAILED!\n");
                } else {
                  printf("%21s%s%s", "", p_tag.c_str(), " TEST PASSED!\n");
                }
              } else {
                ASSERT_EQ(ref_val, ival);
              }
              break;
            }
            case kMAX: {
              if (!silent) {
                p_tag += "KMAX";
                printf("\n%s row_idx = %i, ref_val = %lld, ival = %lld",
                       p_tag.c_str(),
                       static_cast<int>(row_idx),
                       static_cast<long long>(ref_val),
                       static_cast<long long>(ival));
                if (ref_val != ival) {
                  printf("%21s%s%s", "", p_tag.c_str(), " TEST FAILED!\n");
                } else {
                  printf("%21s%s%s", "", p_tag.c_str(), " TEST PASSED!\n");
                }
              } else {
                ASSERT_EQ(ref_val, ival);
              }
              break;
            }
            case kAVG: {
              if (!silent) {
                p_tag += "KAVG";
                printf("\n%s row_idx = %i, ref_val = %lld, ival = %lld",
                       p_tag.c_str(),
                       static_cast<int>(row_idx),
                       static_cast<long long>(ref_val),
                       static_cast<long long>(ival));
                if (ref_val != ival) {
                  printf("%21s%s%s", "", p_tag.c_str(), " TEST FAILED1!\n");
                } else {
                  printf("%21s%s%s", "", p_tag.c_str(), " TEST PASSED!\n");
                }
              } else {
                ASSERT_EQ(ref_val, ival);
              }
              break;
            }
            case kSUM:
            case kCOUNT: {
              if (!silent) {
                p_tag += "KSUM";
                printf("\n%s row_idx = %i, ref_val = %lld, ival = %lld",
                       p_tag.c_str(),
                       static_cast<int>(row_idx),
                       static_cast<long long>(ref_val),
                       static_cast<long long>(ival));
                if (ref_val != ival) {
                  printf("%21s%s%s", "", p_tag.c_str(), " TEST FAILED!\n");
                } else {
                  printf("%21s%s%s", "", p_tag.c_str(), " TEST PASSED!\n");
                }
              } else {
                ASSERT_EQ(ref_val, ival);
              }
              break;
            }
            default:
              CHECK(false);
          }
          break;
        }
        case kDOUBLE: {
          const auto dval = v<double>(row[i]);
          switch (target_info.agg_kind) {
            case kMIN: {
              if (!silent) {
                p_tag += "KMIN_D";
                printf("\nKMIN_D row_idx = %i, ref_val = %e, dval = %e",
                       static_cast<int>(row_idx),
                       static_cast<double>(ref_val),
                       dval);
                if (!approx_eq(static_cast<double>(ref_val), dval)) {
                  printf("%5s%s%s", "", p_tag.c_str(), " TEST FAILED!\n");
                } else {
                  printf("%5s%s%s", "", p_tag.c_str(), " TEST PASSED!\n");
                }
              } else {
                ASSERT_NEAR(ref_val, dval, EPS) << p_tag << ' ' << row_idx;
              }
              break;
            }
            case kMAX: {
              if (!silent) {
                p_tag += "KMAX_D";
                printf("\n%s row_idx = %i, ref_val = %e, dval = %e",
                       p_tag.c_str(),
                       static_cast<int>(row_idx),
                       static_cast<double>(ref_val),
                       dval);
                if (!approx_eq(static_cast<double>(ref_val), dval)) {
                  printf("%5s%s%s", "", p_tag.c_str(), " TEST FAILED!\n");
                } else {
                  printf("%5s%s%s", "", p_tag.c_str(), " TEST PASSED!\n");
                }
              } else {
                ASSERT_NEAR(ref_val, dval, EPS) << p_tag << ' ' << row_idx;
              }
              break;
            }
            case kAVG: {
              if (!silent) {
                p_tag += "KAVG_D";
                printf("\n%s row_idx = %i, ref_val = %e, dval = %e",
                       p_tag.c_str(),
                       static_cast<int>(row_idx),
                       shared::reinterpret_bits<double>(ref_val),
                       dval);
                if (!approx_eq(shared::reinterpret_bits<double>(ref_val), dval)) {
                  printf("%5s%s%s", "", p_tag.c_str(), " TEST FAILED!\n");
                } else {
                  printf("%5s%s%s", "", p_tag.c_str(), " TEST PASSED!\n");
                }
              } else {
                ASSERT_NEAR(shared::reinterpret_bits<double>(ref_val), dval, EPS)
                    << p_tag << ' ' << row_idx;
                if (dval == NULL_DOUBLE) {
                  ASSERT_EQ(shared::reinterpret_bits<double>(ref_val), dval)
                      << p_tag << ' ' << row_idx;
                }
              }
              break;
            }
            case kSUM:
            case kCOUNT: {
              if (!silent) {
                p_tag += "KSUM_D";
                printf("\n%s row_idx = %i, ref_val = %e, dval = %e",
                       p_tag.c_str(),
                       (int)row_idx,
                       (double)ref_val,
                       dval);
                if (!approx_eq(static_cast<double>(ref_val), dval)) {
                  printf("%5s%s%s", "", p_tag.c_str(), " TEST FAILED!\n");
                } else {
                  printf("%5s%s%s", "", p_tag.c_str(), " TEST PASSED!\n");
                }
              } else {
                ASSERT_NEAR(ref_val, dval, EPS) << p_tag << ' ' << row_idx;
              }
              break;
            }
            default:
              CHECK(false);
          }
          break;
        }
        default:
          CHECK(false);
      }
    }
    row_idx++;
  }

  delete rse;
}
}  // namespace

TEST(Reduce, BaselineKernelDestinationRequiresSpaceForTheUnion) {
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  const std::vector<TargetInfo> targets{
      TargetInfo{true, kCOUNT, SQLTypeInfo(kBIGINT), SQLTypeInfo(kNULLT), true, false}};
  const auto pipeline = g_enable_result_reduction_pipeline;
  const auto partitioned = g_enable_partitioned_baseline_gpu_reduction;
  ScopeGuard restore = [&] {
    g_enable_result_reduction_pipeline = pipeline;
    g_enable_partitioned_baseline_gpu_reduction = partitioned;
  };
  struct Case {
    const char* name;
    size_t first_capacity, second_capacity;
    size_t rows_per_source;
    bool pipeline, partitioned, reuse;
    size_t final_capacity;
    std::vector<size_t> colliding_right_keys{};
  };
  const Case cases[]{
      {"Reuse", 1024, 1024, 2, false, false, true, 1024},
      {"Grow", 8, 8, 6, false, false, false, 24},
      {"LargerSource", 8, 32, 2, false, false, false, 32},
      {"Pipeline", 8, 8, 2, true, false, false, 32},
      {"Partitioned", 8, 8, 2, false, true, false, 32},
      {"Identical", 8, 8, 6, false, false, true, 8, {0, 1, 2, 3, 4, 5}},
      {"OneNew", 8, 8, 6, false, false, true, 8, {0, 1, 2, 3, 4, 6}},
      {"NoSpare", 8, 8, 6, false, false, false, 24, {0, 1, 2, 3, 6, 7}},
      {"Reordered", 8, 8, 6, false, false, false, 24, {5, 4, 3, 2, 1, 0}},
      {"Different", 8, 8, 6, false, false, false, 24, {6, 7, 8, 9, 10, 11}},
      {"TwoSpare", 16, 16, 9, false, false, true, 16, {0, 1, 2, 3, 9, 10, 11, 12, 13}},
      {"NearFull", 16, 16, 9, false, false, false, 36, {0, 1, 2, 9, 10, 11, 12, 13, 14}}};
  // Every key has the same first component and home bin. Insertion order alone
  // can change the slot of a shared key; neither a hash nor a prefix proves equality.
  using Key = std::array<int64_t, 2>;
  std::vector<Key> collisions;
  for (int64_t suffix = 1; suffix <= 1024 && collisions.size() < 15; ++suffix) {
    const Key pair{42, suffix};
    if (key_hash(pair.data(), 2, 8) % 16 == 0) {
      collisions.push_back(pair);
    }
  }
  ASSERT_EQ(15u, collisions.size());
  for (auto columnar : {false, true}) {
    for (const auto& c : cases) {
      SCOPED_TRACE(::testing::Message() << c.name << " columnar=" << columnar);
      g_enable_result_reduction_pipeline = c.pipeline;
      g_enable_partitioned_baseline_gpu_reduction = c.partitioned;
      auto desc = baseline_hash_two_col_desc(targets, 8);
      desc.setOutputColumnar(columnar);
      auto make_result = [&](const size_t capacity) {
        desc.setEntryCount(capacity);
        auto result = std::make_unique<ResultSet>(
            targets, ExecutorDeviceType::CPU, desc, owner, 0, 0);
        result->allocateStorage({0});
        result->initializeStorage();
        return result;
      };
      auto a = make_result(c.first_capacity);
      auto b = make_result(c.second_capacity);
      std::map<Key, int64_t> expected;
      auto insert = [&](ResultSet& result, const Key& keys, int64_t count) {
        auto data =
            reinterpret_cast<int64_t*>(result.getStorage()->getUnderlyingBuffer());
        const auto capacity = result.entryCount();
        auto slot = columnar ? get_group_value_columnar(data, capacity, keys.data(), 2)
                             : get_group_value(data, capacity, keys.data(), 2, 8, 3);
        ASSERT_NE(nullptr, slot);
        *slot = count;
        expected[keys] += count;
      };
      const auto rows_per_source = c.rows_per_source;
      for (size_t i = 0; i < rows_per_source; ++i) {
        if (c.colliding_right_keys.empty()) {
          const auto x = static_cast<int64_t>(i + 1);
          const auto y = static_cast<int64_t>(i + rows_per_source);
          insert(*a, {x, -x}, 10);
          insert(*b, {y, -y}, 20);
        } else {
          insert(*a, collisions[i], 10);
          insert(*b, collisions[c.colliding_right_keys.at(i)], 20);
        }
      }
      ASSERT_EQ(rows_per_source, a->rowCount());
      std::vector<ResultSet*> inputs{a.get(), b.get()};
      ResultSetManager manager;
      auto result =
          manager.reduce(inputs,
                         Executor::UNITARY_EXECUTOR_ID,
                         ResultSetManager::BaselineDestination::ReuseKernelTableIfItFits);
      ASSERT_EQ(c.reuse, result == a.get());
      ASSERT_EQ(c.final_capacity, result->entryCount());
      InputTableInfo temporary{{0, -1}, {}};
      auto& fragment = temporary.info.fragments.emplace_back();
      fragment.resultSet = result;
      fragment.resultSetMutex = std::make_shared<std::mutex>();
      ASSERT_GT(temporary.info.getNumTuplesUpperBound(), expected.size());
      ASSERT_TRUE(materialized_baseline_fits_row_limit(temporary, expected.size()));
      ASSERT_FALSE(materialized_baseline_fits_row_limit(temporary, expected.size() - 1));
      EXPECT_EQ(c.final_capacity, temporary.info.getNumTuplesUpperBound());
      ASSERT_EQ(expected.size(), result->rowCount());
      const auto n = result->entryCount();
      auto data = reinterpret_cast<int64_t*>(result->getStorage()->getUnderlyingBuffer());
      for (size_t i = 0; i < n; ++i) {
        const auto key = data[columnar ? i : 3 * i];
        if (key == EMPTY_KEY_64) {
          continue;
        }
        const Key pair{key, data[columnar ? i + n : 3 * i + 1]};
        ASSERT_EQ(size_t{1}, expected.count(pair));
        EXPECT_EQ(expected.at(pair), data[columnar ? i + 2 * n : 3 * i + 2]);
        expected.erase(pair);
      }
      EXPECT_TRUE(expected.empty());
      const auto allocated =
          manager.getOwnResultSet()
              ? result->getQueryMemDesc().getBufferSizeBytes(ExecutorDeviceType::CPU)
              : 0;
      RecordProperty(
          std::string(columnar ? "Columnar" : "Rowwise") + c.name + "NewBufferBytes",
          std::to_string(allocated));
    }
  }
}

TEST(Reduce, BaselineOverlapRequiresMatchingKeyAndSlotStrides) {
  QueryMemoryDescriptor desc(
      QueryDescriptionType::GroupByBaselineHash, 0, 0, false, {8, 4});
  desc.setGroupColCompactWidth(8);
  desc.addColSlotInfo({{4, 4}});
  ASSERT_NE(desc.getRowSize(), get_row_bytes(desc));
  EXPECT_FALSE(result_set_reduction::has_comparable_baseline_keys(desc));
  desc.addColSlotInfo({{4, 4}});
  ASSERT_EQ(desc.getRowSize(), get_row_bytes(desc));
  EXPECT_TRUE(result_set_reduction::has_comparable_baseline_keys(desc));
  desc.setOutputColumnar(true);
  EXPECT_TRUE(result_set_reduction::has_comparable_baseline_keys(desc));
  QueryMemoryDescriptor narrow_first(
      QueryDescriptionType::GroupByBaselineHash, 0, 0, false, {4, 8});
  narrow_first.setOutputColumnar(true);
  ASSERT_EQ(size_t{8}, narrow_first.getEffectiveKeyWidth());
  EXPECT_FALSE(result_set_reduction::has_comparable_baseline_keys(narrow_first));
}

TEST(Reduce, CompactBaselineOverlapKeepsDistinctBitmaps) {
  const auto pipeline = g_enable_result_reduction_pipeline;
  const auto partitioned = g_enable_partitioned_baseline_gpu_reduction;
  ScopeGuard restore = [&] {
    g_enable_result_reduction_pipeline = pipeline;
    g_enable_partitioned_baseline_gpu_reduction = partitioned;
  };
  g_enable_result_reduction_pipeline = g_enable_partitioned_baseline_gpu_reduction =
      false;
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  const std::vector<TargetInfo> targets{
      TargetInfo{true, kCOUNT, SQLTypeInfo(kBIGINT), SQLTypeInfo(kINT), true, true}};
  const CountDistinctDescriptor bitmap{
      CountDistinctImplType::Bitmap, 0, 1, 64, false, ExecutorDeviceType::CPU, 1};
  QueryMemoryDescriptor layout(
      QueryDescriptionType::GroupByBaselineHash, 0, 0, false, {4, 4, 4});
  layout.setGroupColCompactWidth(4);
  layout.setEntryCount(8);
  layout.addColSlotInfo({{8, 8}});
  auto wire = QueryMemoryDescriptor::toThrift(layout);
  wire.count_distinct_descriptors = {
      ThriftSerializers::count_distinct_descriptor_to_thrift(bitmap)};
  const QueryMemoryDescriptor desc(wire);
  ASSERT_EQ(24u, desc.getRowSize());  // 12 key bytes, 4 padding, 8 bitmap handle.
  ASSERT_EQ(sizeof(uint64_t), bitmap.bitmapPaddedSizeBytes());

  ResultSet a(targets, ExecutorDeviceType::CPU, desc, owner, 0, 0);
  ResultSet b(targets, ExecutorDeviceType::CPU, desc, owner, 0, 0);
  std::vector<ResultSet*> inputs{&a, &b};
  std::map<int32_t, uint64_t> expected;
  std::set<int64_t> handles;
  for (auto* input : inputs) {
    input->allocateStorage({0});
    input->initializeStorage();
    auto* data = reinterpret_cast<int64_t*>(input->getStorage()->getUnderlyingBuffer());
    for (int32_t i = 0; i < 6; ++i) {
      // Five common groups; the last groups differ only in the third key.
      const int32_t suffix = i + (input == &b && i == 5);
      alignas(int64_t) const std::array<int32_t, 3> key{17, -3, suffix};
      auto* slot =
          get_group_value(data, 8, reinterpret_cast<const int64_t*>(key.data()), 3, 4, 3);
      ASSERT_NE(nullptr, slot);
      ASSERT_EQ(2, (slot - data) % 3);
      // Equal keys must compare equal even when padding and bitmap handles differ.
      const int32_t padding = input == &a ? 7 : 9;
      std::memcpy(
          reinterpret_cast<int8_t*>(slot) - sizeof(padding), &padding, sizeof(padding));
      auto* bits = owner->slowAllocateCountDistinctBuffer(sizeof(uint64_t));
      const uint64_t mask = (uint64_t{1} << suffix) | (input == &a ? 0x100 : 0x200);
      std::memcpy(bits, &mask, sizeof(mask));
      *slot = reinterpret_cast<int64_t>(bits);
      handles.insert(*slot);
      expected[suffix] |= mask;
    }
  }
  ResultSetManager manager;
  auto* result =
      manager.reduce(inputs,
                     Executor::UNITARY_EXECUTOR_ID,
                     ResultSetManager::BaselineDestination::ReuseKernelTableIfItFits);
  ASSERT_EQ(&a, result);
  ASSERT_EQ(7u, result->rowCount());
  const auto* data = result->getStorage()->getUnderlyingBuffer();
  for (size_t i = 0; i < result->entryCount(); ++i) {
    const auto* row = data + i * desc.getRowSize();
    std::array<int32_t, 3> key;
    std::memcpy(key.data(), row, sizeof(key));
    if (key[0] == EMPTY_KEY_32) {
      continue;
    }
    ASSERT_EQ(17, key[0]);
    ASSERT_EQ(-3, key[1]);
    ASSERT_EQ(1u, expected.count(key[2]));
    int64_t handle;
    std::memcpy(&handle, row + 16, sizeof(handle));
    ASSERT_EQ(1u, handles.count(handle));
    uint64_t actual;
    std::memcpy(&actual, reinterpret_cast<const void*>(handle), sizeof(actual));
    EXPECT_EQ(expected.at(key[2]), actual);
    expected.erase(key[2]);
  }
  EXPECT_TRUE(expected.empty());
}

TEST(Iterate, PerfectHashOneCol) {
  const auto target_infos = generate_test_target_infos();
  const auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 8, 0, 99);
  test_iterate(target_infos, query_mem_desc);
}

TEST(Iterate, PerfectHashOneCol32) {
  const auto target_infos = generate_test_target_infos();
  const auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 4, 0, 99);
  test_iterate(target_infos, query_mem_desc);
}

TEST(Iterate, PerfectHashOneColColumnar) {
  const auto target_infos = generate_test_target_infos();
  auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 8, 0, 99);
  query_mem_desc.setOutputColumnar(true);
  test_iterate(target_infos, query_mem_desc);
}

TEST(Iterate, PerfectHashOneColColumnar32) {
  const auto target_infos = generate_test_target_infos();
  auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 4, 0, 99);
  query_mem_desc.setOutputColumnar(true);
  test_iterate(target_infos, query_mem_desc);
}

TEST(Iterate, PerfectHashOneColColumnar16) {
  std::vector<int8_t> group_column_widths{8};
  const int8_t suggested_agg_width = 2;
  const auto target_infos = generate_custom_agg_target_infos(
      group_column_widths,
      {kMAX, kMIN, kCOUNT, kSUM, kAVG},
      {kSMALLINT, kSMALLINT, kINT, kINT, kDOUBLE},
      {kSMALLINT, kSMALLINT, kSMALLINT, kSMALLINT, kSMALLINT});
  auto query_mem_desc = perfect_hash_one_col_desc(
      target_infos, suggested_agg_width, 0, 99, group_column_widths);
  query_mem_desc.setOutputColumnar(true);
  test_iterate(target_infos, query_mem_desc);
}

TEST(Iterate, PerfectHashOneColColumnar8) {
  std::vector<int8_t> group_column_widths{8};
  const int8_t suggested_agg_width = 1;
  const auto target_infos = generate_custom_agg_target_infos(
      group_column_widths,
      {kMAX, kMIN, kCOUNT, kSUM, kAVG},
      {kTINYINT, kTINYINT, kINT, kINT, kDOUBLE},
      {kTINYINT, kTINYINT, kTINYINT, kTINYINT, kTINYINT});
  auto query_mem_desc = perfect_hash_one_col_desc(
      target_infos, suggested_agg_width, 0, 99, group_column_widths);
  query_mem_desc.setOutputColumnar(true);
  test_iterate(target_infos, query_mem_desc);
}

TEST(WideDecimalPolicy, ScalarReducersRequireScalarLayout) {
  const SQLTypeInfo decimal(kDECIMAL, 16, 2, false);
  TargetInfo narrow{true, kSUM, decimal, decimal, true, false, false};
  auto sum = narrow;
  sum.wide_decimal_layout = WideDecimalLayout::Sum256;
  TargetInfo value{false,
                   kMIN,
                   decimal,
                   SQLTypeInfo(kNULLT),
                   false,
                   false,
                   false,
                   WideDecimalLayout::Value128};
  const ResultSetEntryComparison comparison{0, kGT, {SQLTypeInfo(kINT), false, 2}};
  EXPECT_TRUE(result_set_reduction::prepare_comparison(comparison, narrow));
  EXPECT_TRUE(result_set_reduction::baseline_gpu_reduction_op(narrow));
  for (const auto& composite : {sum, value}) {
    EXPECT_FALSE(result_set_reduction::baseline_gpu_reduction_op(composite));
    EXPECT_FALSE(result_set_reduction::prepare_comparison(comparison, composite));
    for (const bool allow_sum : {false, true}) {
      EXPECT_FALSE(gpu_shared_memory::supports_grouped_target(composite, allow_sum));
      EXPECT_FALSE(gpu_shared_memory::supports_non_grouped_target(composite, allow_sum));
      EXPECT_EQ(allow_sum, gpu_shared_memory::supports_grouped_target(narrow, allow_sum));
      EXPECT_EQ(allow_sum,
                gpu_shared_memory::supports_non_grouped_target(narrow, allow_sum));
    }
  }
}

TEST(SharedMemoryPolicy, LayoutAndTargetEligibility) {
  constexpr int64_t empty = EMPTY_KEY_64;
  EXPECT_FALSE(gpu_shared_memory::can_claim_first_key(empty, 0, false));
  EXPECT_FALSE(gpu_shared_memory::can_claim_first_key(empty - 1, 0, true));
  EXPECT_TRUE(gpu_shared_memory::can_claim_first_key(empty - 1, 0, false));
  EXPECT_TRUE(gpu_shared_memory::can_claim_first_key(empty - 2, 0, true));
  EXPECT_FALSE(gpu_shared_memory::can_claim_first_key(empty - 7, 7, true));
  EXPECT_FALSE(gpu_shared_memory::can_claim_first_key(empty - 6, 7, true));
  EXPECT_TRUE(gpu_shared_memory::can_claim_first_key(empty - 8, 7, true));
  const SQLTypeInfo type{kBIGINT, false};
  const TargetInfo count{true, kCOUNT, type, SQLTypeInfo(kNULLT), true, false};
  const TargetInfo sum{true, kSUM, type, type, true, false};
  auto fp_sum = sum;
  fp_sum.agg_arg_type = SQLTypeInfo(kDOUBLE);
  for (bool allow_sum : {false, true}) {
    EXPECT_TRUE(gpu_shared_memory::supports_non_grouped_target(count, allow_sum));
    EXPECT_EQ(allow_sum, gpu_shared_memory::supports_non_grouped_target(sum, allow_sum));
    EXPECT_FALSE(gpu_shared_memory::supports_non_grouped_target(fp_sum, allow_sum));
  }
  auto desc = perfect_hash_one_col_desc({count}, 8, 0, 2);
  EXPECT_FALSE(g_enable_smem_keyed_group_by);
  for (bool keyless : {false, true}) {
    desc.setHasKeylessHash(keyless);
    const auto budget = desc.getRowSize() * 3;
    EXPECT_EQ(keyless, gpu_shared_memory::supports_grouped_layout(desc, false, budget));
    EXPECT_TRUE(gpu_shared_memory::supports_grouped_layout(desc, true, budget));
    EXPECT_FALSE(gpu_shared_memory::supports_grouped_layout(desc, true, budget - 1));
  }
  desc.setEntryCount(SIZE_MAX);
  EXPECT_FALSE(gpu_shared_memory::supports_grouped_layout(desc, true, SIZE_MAX));
  desc.setOutputColumnar(true);
  EXPECT_FALSE(gpu_shared_memory::supports_grouped_layout(desc, true, SIZE_MAX));
  auto compact_count = count;
  compact_count.sql_type = SQLTypeInfo(kINT);
  auto compact = perfect_hash_one_col_desc({compact_count}, 4, 0, 2);
  compact.setHasKeylessHash(true);
  compact.setTargetIdxForKey(0);
  ASSERT_EQ(4u, compact.getRowWidth());
  ASSERT_EQ(8u, compact.getRowSize());
  EXPECT_FALSE(gpu_shared_memory::supports_grouped_layout(compact, false, 12));
  EXPECT_TRUE(gpu_shared_memory::supports_grouped_layout(compact, false, 24));
  const auto fixed = ResultSet::fixupQueryMemoryDescriptor(compact);
  EXPECT_EQ(fixed.getRowWidth(), fixed.getRowSize());
}

TEST(SharedMemoryPolicy, GroupedKernelCacheKeyIncludesOccupancySlot) {
  const auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  const SQLTypeInfo type{kBIGINT, false};
  const TargetInfo count{true, kCOUNT, type, SQLTypeInfo(kNULLT), true, false};
  const std::vector<TargetInfo> targets{count, count};
  const auto serialize_helpers = [&](const int32_t marker_slot) {
    auto desc = perfect_hash_one_col_desc(targets, 8, 0, 2);
    desc.setHasKeylessHash(true);
    desc.setTargetIdxForKey(marker_slot);
    CgenState cgen(0, false, executor.get());
    cgen.set_module_shallow_copy(executor->get_rt_module());
    std::unique_ptr<llvm::Module> module(cgen.module_);
    module->setTargetTriple("nvptx64-nvidia-cuda");
    module->setDataLayout(
        "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-"
        "f32:32:32-f64:64:64-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64");
    GpuSharedMemCodeBuilder builder(module.get(),
                                    executor->getContext(),
                                    desc,
                                    targets,
                                    {0, 0},
                                    executor->getExecutorId());
    builder.codegen();
    return std::make_pair(builder.toString(), builder.reductionCalleeCacheKey());
  };
  const auto first = serialize_helpers(0);
  const auto second = serialize_helpers(1);
  // The wrappers are identical. Only their generated callees encode the marker.
  EXPECT_EQ(first.first, second.first);
  EXPECT_NE(first.second, second.second);
  EXPECT_EQ(first, serialize_helpers(0));
}

TEST(SharedMemoryPolicy, NonGroupedTemplateRetainsCountWriteback) {
  const auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  const SQLTypeInfo type{kBIGINT, false};
  for (bool allow_sum : {false, true}) {
    std::vector<TargetInfo> targets{
        {true, kCOUNT, type, SQLTypeInfo(kNULLT), true, false},
        {true, kCOUNT_IF, type, SQLTypeInfo(kBOOLEAN), true, false}};
    if (allow_sum) {
      targets.push_back({true, kSUM, type, type, true, false});
    }
    CgenState cgen(0, false, executor.get());
    cgen.set_module_shallow_copy(executor->get_rt_module());
    std::unique_ptr<llvm::Module> module(cgen.module_);
    const auto [func, row] = query_template(module.get(),
                                            targets.size(),
                                            true,
                                            false,
                                            false,
                                            GpuSharedMemoryContext(8 * targets.size()),
                                            allow_sum,
                                            targets);
    ASSERT_NE(nullptr, row);
    EXPECT_EQ(15u, func->arg_size());
    std::vector<std::string> calls;
    for (const auto& inst : llvm::instructions(func)) {
      if (const auto* call = llvm::dyn_cast<llvm::CallInst>(&inst)) {
        if (const auto* callee = call->getCalledFunction()) {
          calls.push_back(callee->getName().str());
        }
      }
    }
    for (auto* name : {"agg_sum_shared", "write_back_non_grouped_agg"}) {
      EXPECT_EQ(2, std::count(calls.begin(), calls.end(), name)) << name;
    }
    for (auto* name :
         {"agg_sum_skip_val_shared", "write_back_non_grouped_agg_sum_skip_val"}) {
      EXPECT_EQ(int(allow_sum), std::count(calls.begin(), calls.end(), name)) << name;
    }
  }
}

TEST(SharedMemoryPolicy, InitAndReductionIRUseTheSamePhysicalLayout) {
  const auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  const SQLTypeInfo type{kBIGINT, false};
  const std::vector<TargetInfo> targets{
      {true, kCOUNT, type, SQLTypeInfo(kNULLT), true, false},
      {true, kSUM, type, type, true, false}};
  const auto null_value = inline_int_null_value<int64_t>();
  for (size_t key_words : {0u, 1u, 2u}) {
    SCOPED_TRACE(key_words);
    const bool keyless = key_words == 0;
    auto desc = key_words == 2 ? perfect_hash_two_col_desc(targets, 8)
                               : perfect_hash_one_col_desc(targets, 8, 0, 2);
    desc.setHasKeylessHash(keyless);
    desc.setTargetIdxForKey(1);
    CgenState cgen(0, false, executor.get());
    cgen.set_module_shallow_copy(executor->get_rt_module());
    std::unique_ptr<llvm::Module> module(cgen.module_);
    module->setTargetTriple("nvptx64-nvidia-cuda");
    module->setDataLayout(
        "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-"
        "f32:32:32-f64:64:64-v16:16:16-v32:32:32-v64:64:64-v128:128:128-n16:32:64");
    GpuSharedMemCodeBuilder builder(module.get(),
                                    executor->getContext(),
                                    desc,
                                    targets,
                                    {0, null_value},
                                    executor->getExecutorId());
    builder.codegen();
    std::vector<int64_t> init_values;
    bool physical_stride = false;
    for (const auto& inst : llvm::instructions(builder.getInitFunction())) {
      if (const auto* store = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
        EXPECT_EQ(3u, store->getPointerAddressSpace());
        const auto* value = llvm::dyn_cast<llvm::ConstantInt>(store->getValueOperand());
        ASSERT_NE(nullptr, value);
        init_values.push_back(value->getSExtValue());
      } else if (inst.getOpcode() == llvm::Instruction::Mul) {
        const auto* stride = llvm::dyn_cast<llvm::ConstantInt>(inst.getOperand(0));
        physical_stride |= stride && stride->getZExtValue() == desc.getRowSize();
      }
    }
    EXPECT_TRUE(physical_stride);
    std::vector<int64_t> expected{0, null_value};
    expected.insert(expected.begin(), key_words, EMPTY_KEY_64);
    EXPECT_EQ(expected, init_values);
    const auto* is_empty = module->getFunction("is_empty_entry");
    ASSERT_NE(nullptr, is_empty);
    std::vector<int64_t> markers;
    for (const auto& inst : llvm::instructions(is_empty)) {
      if (const auto* cmp = llvm::dyn_cast<llvm::ICmpInst>(&inst)) {
        ASSERT_EQ(llvm::CmpInst::ICMP_EQ, cmp->getPredicate());
        const auto* marker = llvm::dyn_cast<llvm::ConstantInt>(cmp->getOperand(1));
        ASSERT_NE(nullptr, marker);
        markers.push_back(marker->getSExtValue());
      }
    }
    EXPECT_EQ(std::vector<int64_t>{keyless ? null_value : int64_t(EMPTY_KEY_64)},
              markers);
    const auto* reduce = module->getFunction("reduce_one_entry");
    ASSERT_NE(nullptr, reduce);
    size_t shared_calls = 0;
    size_t key_stores = 0;
    const llvm::AtomicCmpXchgInst* claim = nullptr;
    const llvm::StoreInst* tail = nullptr;
    for (const auto& inst : llvm::instructions(reduce)) {
      if (const auto* call = llvm::dyn_cast<llvm::CallInst>(&inst)) {
        const auto* callee = call->getCalledFunction();
        ASSERT_NE(nullptr, callee);
        if (callee->getName().startswith("agg_")) {
          EXPECT_TRUE(callee->getName().endswith("_shared"));
          ++shared_calls;
        }
      } else if (const auto* cas = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&inst)) {
        ASSERT_EQ(nullptr, claim);
        claim = cas;
        EXPECT_EQ(1u, cas->getPointerAddressSpace());
        const auto* empty = llvm::dyn_cast<llvm::ConstantInt>(cas->getCompareOperand());
        ASSERT_NE(nullptr, empty);
        EXPECT_EQ(EMPTY_KEY_64, empty->getSExtValue());
      } else if (const auto* store = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
        tail = store;
        ++key_stores;
      }
    }
    EXPECT_EQ(2u, shared_calls);
    EXPECT_EQ(keyless, claim == nullptr);
    EXPECT_EQ(key_words > 1 ? key_words - 1 : 0, key_stores);
    if (tail) {
      ASSERT_NE(nullptr, claim);
      const auto* branch =
          llvm::dyn_cast<llvm::BranchInst>(claim->getParent()->getTerminator());
      ASSERT_TRUE(branch && branch->isConditional());
      const auto* won = llvm::dyn_cast<llvm::ExtractValueInst>(branch->getCondition());
      ASSERT_NE(nullptr, won);
      EXPECT_EQ(claim, won->getAggregateOperand());
      EXPECT_EQ(1u, won->getIndices().front());
      EXPECT_EQ(tail->getParent(), branch->getSuccessor(0));
      EXPECT_NE(tail->getParent(), branch->getSuccessor(1));
    }
  }
}

TEST(Iterate, KeylessMarkerUsesExplicitInitAndCurrentColumnSize) {
  const SQLTypeInfo type{kBIGINT, false};
  const TargetInfo count{true, kCOUNT, type, SQLTypeInfo(kNULLT), true, false};
  const std::vector<TargetInfo> targets{count, count};
  auto descriptor = perfect_hash_one_col_desc(targets, 8, 7, 9);
  descriptor.setHasKeylessHash(true);
  descriptor.setTargetIdxForKey(1);
  descriptor.setOutputColumnar(true);
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  ResultSet result(targets, ExecutorDeviceType::CPU, descriptor, owner, 0, 0);
  auto storage = const_cast<ResultSetStorage*>(result.allocateStorage({0, 99}));
  auto data = reinterpret_cast<int64_t*>(storage->getUnderlyingBuffer());
  std::fill_n(data, 6, 7);
  data[4] = 99;
  EXPECT_FALSE(result.isRowAtEmpty(0));
  EXPECT_TRUE(result.isRowAtEmpty(1));
  storage->updateEntryCount(2);
  data[2] = 99;
  EXPECT_TRUE(result.isRowAtEmpty(0));
  EXPECT_FALSE(result.isRowAtEmpty(1));
}

TEST(Iterate, PerfectHashOneColKeyless) {
  const auto target_infos = generate_test_target_infos();
  auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 8, 0, 99);
  query_mem_desc.setHasKeylessHash(true);
  query_mem_desc.setTargetIdxForKey(2);
  test_iterate(target_infos, query_mem_desc);
}

TEST(Iterate, PerfectHashOneColKeyless32) {
  const auto target_infos = generate_test_target_infos();
  auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 4, 0, 99);
  query_mem_desc.setHasKeylessHash(true);
  query_mem_desc.setTargetIdxForKey(2);
  test_iterate(target_infos, query_mem_desc);
}

TEST(Iterate, PerfectHashOneColColumnarKeyless) {
  const auto target_infos = generate_test_target_infos();
  auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 8, 0, 99);
  query_mem_desc.setOutputColumnar(true);
  query_mem_desc.setHasKeylessHash(true);
  query_mem_desc.setTargetIdxForKey(2);
  test_iterate(target_infos, query_mem_desc);
}

TEST(Iterate, PerfectHashOneColColumnarKeyless32) {
  const auto target_infos = generate_test_target_infos();
  auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 4, 0, 99);
  query_mem_desc.setOutputColumnar(true);
  query_mem_desc.setHasKeylessHash(true);
  query_mem_desc.setTargetIdxForKey(2);
  test_iterate(target_infos, query_mem_desc);
}

TEST(Iterate, PerfectHashOneColColumnarKeyless16) {
  std::vector<int8_t> group_column_widths{8};
  const int8_t suggested_agg_width = 2;
  const auto target_infos = generate_custom_agg_target_infos(
      group_column_widths,
      {kAVG, kSUM, kMIN, kCOUNT, kMAX},
      {kDOUBLE, kINT, kSMALLINT, kINT, kSMALLINT},
      {kSMALLINT, kSMALLINT, kSMALLINT, kSMALLINT, kSMALLINT});
  auto query_mem_desc =
      perfect_hash_one_col_desc(target_infos, suggested_agg_width, 0, 99);
  query_mem_desc.setOutputColumnar(true);
  query_mem_desc.setHasKeylessHash(true);
  query_mem_desc.setTargetIdxForKey(2);
  test_iterate(target_infos, query_mem_desc);
}

TEST(Iterate, PerfectHashOneColColumnarKeyless8) {
  std::vector<int8_t> group_column_widths{8};
  const int8_t suggested_agg_width = 1;
  const auto target_infos = generate_custom_agg_target_infos(
      group_column_widths,
      {kAVG, kSUM, kMIN, kCOUNT, kMAX},
      {kDOUBLE, kINT, kTINYINT, kINT, kTINYINT},
      {kTINYINT, kTINYINT, kTINYINT, kTINYINT, kTINYINT});
  auto query_mem_desc =
      perfect_hash_one_col_desc(target_infos, suggested_agg_width, 0, 99);
  query_mem_desc.setOutputColumnar(true);
  query_mem_desc.setHasKeylessHash(true);
  query_mem_desc.setTargetIdxForKey(2);
  test_iterate(target_infos, query_mem_desc);
}

TEST(Iterate, PerfectHashTwoCol) {
  const auto target_infos = generate_test_target_infos();
  const auto query_mem_desc = perfect_hash_two_col_desc(target_infos, 8);
  test_iterate(target_infos, query_mem_desc);
}

TEST(Iterate, PerfectHashTwoCol32) {
  const auto target_infos = generate_test_target_infos();
  const auto query_mem_desc = perfect_hash_two_col_desc(target_infos, 4);
  test_iterate(target_infos, query_mem_desc);
}

TEST(Iterate, PerfectHashTwoColColumnar) {
  const auto target_infos = generate_test_target_infos();
  auto query_mem_desc = perfect_hash_two_col_desc(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  test_iterate(target_infos, query_mem_desc);
}

TEST(Iterate, PerfectHashTwoColColumnar32) {
  const auto target_infos = generate_test_target_infos();
  auto query_mem_desc = perfect_hash_two_col_desc(target_infos, 4);
  query_mem_desc.setOutputColumnar(true);
  test_iterate(target_infos, query_mem_desc);
}

TEST(Iterate, PerfectHashTwoColKeyless) {
  const auto target_infos = generate_test_target_infos();
  auto query_mem_desc = perfect_hash_two_col_desc(target_infos, 8);
  query_mem_desc.setHasKeylessHash(true);
  query_mem_desc.setTargetIdxForKey(2);
  test_iterate(target_infos, query_mem_desc);
}

TEST(Iterate, PerfectHashTwoColKeyless32) {
  const auto target_infos = generate_test_target_infos();
  auto query_mem_desc = perfect_hash_two_col_desc(target_infos, 4);
  query_mem_desc.setHasKeylessHash(true);
  query_mem_desc.setTargetIdxForKey(2);
  test_iterate(target_infos, query_mem_desc);
}

TEST(Iterate, PerfectHashTwoColColumnarKeyless) {
  const auto target_infos = generate_test_target_infos();
  auto query_mem_desc = perfect_hash_two_col_desc(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  query_mem_desc.setHasKeylessHash(true);
  query_mem_desc.setTargetIdxForKey(2);
  test_iterate(target_infos, query_mem_desc);
}

TEST(Iterate, PerfectHashTwoColColumnarKeyless32) {
  const auto target_infos = generate_test_target_infos();
  auto query_mem_desc = perfect_hash_two_col_desc(target_infos, 4);
  query_mem_desc.setOutputColumnar(true);
  query_mem_desc.setHasKeylessHash(true);
  query_mem_desc.setTargetIdxForKey(2);
  test_iterate(target_infos, query_mem_desc);
}

TEST(Iterate, BaselineHash) {
  const auto target_infos = generate_test_target_infos();
  const auto query_mem_desc = baseline_hash_two_col_desc(target_infos, 8);
  test_iterate(target_infos, query_mem_desc);
}

TEST(Iterate, BaselineHashColumnar) {
  const auto target_infos = generate_test_target_infos();
  auto query_mem_desc = baseline_hash_two_col_desc(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  test_iterate(target_infos, query_mem_desc);
}

static void check_non_grouped_additive_merge(const WideDecimalLayout layout) {
  const auto id = Executor::UNITARY_EXECUTOR_ID;
  auto owner = std::make_shared<RowSetMemoryOwner>(65536, id);
  const bool avg = layout == WideDecimalLayout::Avg256;
  const SQLTypeInfo arg(kDECIMAL, 38, 0, false);
  TargetInfo sum{
      true, avg ? kAVG : kSUM, avg ? SQLTypeInfo(kDOUBLE, false) : arg, arg, true, false};
  sum.wide_decimal_layout = layout;
  sum.wide_decimal_source_scale = 0;
  const std::vector<TargetInfo> targets{
      sum, {true, kCOUNT, SQLTypeInfo(kBIGINT, false), SQLTypeInfo(kNULLT), true, false}};
  for (const bool columnar : {false, true}) {
    SCOPED_TRACE(columnar);
    QueryMemoryDescriptor desc(
        QueryDescriptionType::NonGroupedAggregate, 0, 0, false, {});
    desc.addColSlotInfo(std::vector<std::tuple<int8_t, int8_t>>(5, {8, 8}));
    desc.addColSlotInfo({{8, 8}});
    desc.setEntryCount(1);
    desc.setOutputColumnar(columnar);
    auto make = [&](const std::vector<int64_t>& entry) {
      auto rs = std::make_unique<ResultSet>(
          targets, ExecutorDeviceType::CPU, desc, owner, 0, 0);
      rs->allocateStorage();
      rs->fillOneEntry(entry);
      return rs;
    };
    auto a = make({1, 0, 0, 0, 1, 2});
    auto b = make({EMPTY_KEY_64, 0, 0, 0, avg ? 2 : 1, 3});
    ResultSetReductionJIT jit(desc, targets, a->getTargetInitVals(), id);
    a->getStorage()->reduce(*b->getStorage(), {}, jit.codegen(), id);
    auto* result =
        reinterpret_cast<const uint64_t*>(a->getStorage()->getUnderlyingBuffer());
    EXPECT_EQ(uint64_t{1} << 63, result[0]);
    EXPECT_EQ(0u, result[1] | result[2] | result[3]);
    EXPECT_EQ(avg ? 3u : 1u, result[4]);
    EXPECT_EQ(5u, result[5]);
  }
}

TEST(Reduce, NonGroupedSumLowWordIsNotAnEmptyKey) {
  check_non_grouped_additive_merge(WideDecimalLayout::Sum256);
}

TEST(Reduce, NonGroupedWideAvgMergesCountsAcrossDispatches) {
  check_non_grouped_additive_merge(WideDecimalLayout::Avg256);
}

TEST(Reduce, NonGroupedWideAvgPreservesDecimalInputType) {
  const SQLTypeInfo factor(kDECIMAL, 15, 2, true);
  const auto a = makeExpr<Analyzer::ColumnVar>(factor, shared::ColumnKey{1, 2, 1}, 0);
  const auto b = makeExpr<Analyzer::ColumnVar>(factor, shared::ColumnKey{1, 2, 2}, 0);
  const auto product = Analyzer::BinOper::make_wide_decimal_product(a, b);
  const auto avg = makeExpr<Analyzer::AggExpr>(
      SQLTypeInfo(kDOUBLE, false), kAVG, product, false, nullptr);
  const std::vector<Analyzer::Expr*> targets{avg.get()};
  QueryMemoryDescriptor desc(QueryDescriptionType::NonGroupedAggregate, 0, 0, false, {});
  desc.addColSlotInfo(std::vector<std::tuple<int8_t, int8_t>>(5, {8, 8}));
  const auto infos = target_exprs_to_infos(targets, desc);
  ASSERT_EQ(1u, infos.size());
  auto info = infos.front();
  ASSERT_EQ(WideDecimalLayout::Avg256, info.wide_decimal_layout);
  EXPECT_EQ(kDOUBLE, info.sql_type.get_type());
  EXPECT_FALSE(info.sql_type.get_notnull());
  EXPECT_EQ(kDECIMAL, info.agg_arg_type.get_type());
  EXPECT_FALSE(info.agg_arg_type.get_notnull());
  EXPECT_EQ(30, info.agg_arg_type.get_dimension());
  EXPECT_EQ(4, info.agg_arg_type.get_scale());
  EXPECT_EQ(4, info.wide_decimal_source_scale);
  EXPECT_EQ(std::vector<int64_t>(5, 0), init_agg_val_vec(targets, {}, desc));
  set_notnull(info, true);
  EXPECT_TRUE(info.agg_arg_type.get_notnull());
  EXPECT_FALSE(info.skip_null_val);
  EXPECT_FALSE(info.sql_type.get_notnull());
  EXPECT_EQ(std::vector<int64_t>(5, 0), init_agg_val_vec({info}, desc));
}

TEST(Reduce, NonGroupedWideMinCountMaxAcrossDispatches) {
  const auto id = Executor::UNITARY_EXECUTOR_ID;
  auto owner = std::make_shared<RowSetMemoryOwner>(65536, id);
  const auto ti = SQLTypeInfo(kDECIMAL, 38, 6, false);
  TargetInfo min{true, kMIN, ti, ti, true, false};
  min.wide_decimal_layout = WideDecimalLayout::Min256;
  min.wide_decimal_source_scale = 6;
  auto max = min;
  max.agg_kind = kMAX;
  max.wide_decimal_layout = WideDecimalLayout::Max256;
  const std::vector<TargetInfo> targets{
      min,
      {true, kCOUNT, SQLTypeInfo(kBIGINT, false), SQLTypeInfo(kNULLT), true, false},
      max};
  constexpr std::array<int64_t, 5> positive{{42, 19, int64_t{1} << 32, 0, 1}};
  constexpr std::array<int64_t, 5> negative{{97, 23, -(int64_t{1} << 32), -1, 1}};
  for (const bool columnar : {false, true}) {
    SCOPED_TRACE(columnar);
    QueryMemoryDescriptor desc(
        QueryDescriptionType::NonGroupedAggregate, 0, 0, false, {});
    const std::vector<std::tuple<int8_t, int8_t>> slots(5, {8, 8});
    desc.addColSlotInfo(slots);
    desc.addColSlotInfo({{8, 8}});
    desc.addColSlotInfo(slots);
    desc.setEntryCount(1);
    desc.setOutputColumnar(columnar);
    auto partial = [&](const std::array<int64_t, 5>& value, int64_t count) {
      auto r = std::make_unique<ResultSet>(
          targets, ExecutorDeviceType::CPU, desc, owner, 0, 0);
      r->allocateStorage();
      std::vector<int64_t> entry(value.begin(), value.end());
      entry.push_back(count);
      entry.insert(entry.end(), value.begin(), value.end());
      r->fillOneEntry(entry);
      return r;
    };
    auto dst = partial({}, 1);
    auto a = partial(positive, 2);
    auto b = partial(negative, 3);
    auto c = partial({}, 4);
    ResultSetReductionJIT jit(desc, targets, dst->getTargetInitVals(), id);
    const auto code = jit.codegen();
    for (const auto* src : {a.get(), b.get(), c.get()}) {
      dst->getStorage()->reduce(*src->getStorage(), {}, code, id);
    }
    const auto* result =
        reinterpret_cast<const int64_t*>(dst->getStorage()->getUnderlyingBuffer());
    for (size_t i = 0; i < 5; ++i) {
      EXPECT_EQ(negative[i], result[i]);
      EXPECT_EQ(positive[i], result[6 + i]);
    }
    EXPECT_EQ(10, result[5]);
  }
}

static void check_wide_group_partials(const SQLAgg kind,
                                      const WideDecimalLayout layout,
                                      const std::array<int64_t, 4>& expected) {
  const auto id = Executor::UNITARY_EXECUTOR_ID;
  auto owner = std::make_shared<RowSetMemoryOwner>(65536, id);
  const SQLTypeInfo arg(kDECIMAL, 38, 6, false);
  TargetInfo wide{
      true, kind, kind == kAVG ? SQLTypeInfo(kDOUBLE, false) : arg, arg, true, false};
  wide.wide_decimal_layout = layout;
  wide.wide_decimal_source_scale = 6;
  const std::vector<TargetInfo> targets{
      wide,
      {true, kCOUNT, SQLTypeInfo(kBIGINT, false), SQLTypeInfo(kNULLT), true, false}};
  for (bool baseline : {false, true}) {
    bool used_interpreter = false, used_native = false;
    for (bool columnar : {false, true}) {
      for (size_t capacity : {8u, 32u}) {
        SCOPED_TRACE(::testing::Message()
                     << baseline << "/" << columnar << "/" << capacity);
        const size_t keys = baseline ? 2 : 1;
        QueryMemoryDescriptor desc(baseline ? QueryDescriptionType::GroupByBaselineHash
                                            : QueryDescriptionType::GroupByPerfectHash,
                                   0,
                                   capacity - 1,
                                   false,
                                   std::vector<int8_t>(keys, 8));
        desc.addColSlotInfo(std::vector<std::tuple<int8_t, int8_t>>(5, {8, 8}));
        desc.addColSlotInfo({{8, 8}});
        desc.setOutputColumnar(columnar);
        desc.setHasKeylessHash(false);
        desc.setEntryCount(capacity);
        auto make = [&](size_t n) {
          auto d = desc;
          d.setEntryCount(n);
          auto r = std::make_unique<ResultSet>(
              targets, ExecutorDeviceType::CPU, d, owner, 0, 0);
          r->allocateStorage();
          r->initializeStorage();
          return r;
        };
        auto a = make(capacity);
        auto b = make(baseline ? capacity / 2 : capacity);
        const auto write = [&](ResultSet& r,
                               int64_t key,
                               const std::array<int64_t, 6>& state) {
          auto* buf = reinterpret_cast<int64_t*>(r.getStorage()->getUnderlyingBuffer());
          const size_t n = r.entryCount();
          int64_t group_keys[] = {key, -key};
          int64_t* dst;
          if (baseline) {
            dst = columnar
                      ? get_group_value_columnar(buf, n, group_keys, keys)
                      : get_group_value(buf, n, group_keys, keys, 8, keys + state.size());
          } else {
            if (columnar) {
              buf[key] = key;
              dst = buf + n + key;
            } else {
              dst = buf + key * (keys + state.size());
              *dst++ = key;
            }
          }
          ASSERT_NE(nullptr, dst);
          for (size_t j = 0; j < state.size(); ++j) {
            dst[j * (columnar ? n : 1)] = state[j];
          }
        };
        // The contributing values are +2^160 and 1-2^160. Also insert an
        // all-NULL group and preserve its neighboring COUNT.
        write(*a, 1, {0, 0, int64_t{1} << 32, 0, kind == kAVG ? 2 : 1, 3});
        write(*b, 1, {1, 0, -(int64_t{1} << 32), -1, kind == kAVG ? 4 : 1, 5});
        write(*b, 2, {0, 0, 0, 0, 0, 7});
        ResultSetReductionJIT jit(desc, targets, a->getTargetInitVals(), id);
        auto code = jit.codegen();
        if (!columnar) {
          ASSERT_TRUE(code.ir_reduce_loop);
          used_interpreter |= !code.func_ptr;
          used_native |= code.func_ptr != nullptr;
        }
        a->getStorage()->reduce(*b->getStorage(), {}, code, id);
        const auto* data =
            reinterpret_cast<const int64_t*>(a->getStorage()->getUnderlyingBuffer());
        size_t occupied = 0;
        for (size_t i = 0; i < capacity; ++i) {
          const auto key = data[columnar ? i : i * (keys + 6)];
          if (key == EMPTY_KEY_64) {
            continue;
          }
          ++occupied;
          ASSERT_TRUE(key == 1 || key == 2);
          const auto* p = data + (columnar ? keys * capacity + i : i * (keys + 6) + keys);
          const auto stride = columnar ? capacity : 1;
          for (size_t j = 0; j < 4; ++j) {
            EXPECT_EQ(key == 1 ? expected[j] : 0, p[j * stride]);
          }
          EXPECT_EQ(key == 1 ? (kind == kAVG ? 6 : 1) : 0, p[4 * stride]);
          EXPECT_EQ(key == 1 ? 8 : 7, p[5 * stride]);
        }
        EXPECT_EQ(2u, occupied);
      }
    }
    EXPECT_TRUE(used_interpreter);
    EXPECT_TRUE(used_native);
  }
}

TEST(Reduce, WideDecimalPartialsPreserveNeighborAndNullGroups) {
  check_wide_group_partials(kSUM, WideDecimalLayout::Sum256, {1, 0, 0, 0});
}

TEST(Reduce, WideDecimalAvgMergesWeightsAndPreservesNullGroups) {
  check_wide_group_partials(kAVG, WideDecimalLayout::Avg256, {1, 0, 0, 0});
}

TEST(Reduce, WideDecimalExtremaPreserveNeighborAndNullGroups) {
  check_wide_group_partials(
      kMIN, WideDecimalLayout::Min256, {1, 0, -(int64_t{1} << 32), -1});
  check_wide_group_partials(kMAX, WideDecimalLayout::Max256, {0, 0, int64_t{1} << 32, 0});
}

TEST(Reduce, PerfectHashOneCol) {
  const auto target_infos = generate_test_target_infos();
  const auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 8, 0, 99);
  EvenNumberGenerator generator1;
  EvenNumberGenerator generator2;
  test_reduce(target_infos, query_mem_desc, generator1, generator2, 2, false);
}

TEST(Reduce, PerfectHashOneCol32) {
  const auto target_infos = generate_test_target_infos();
  const auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 4, 0, 99);
  EvenNumberGenerator generator1;
  EvenNumberGenerator generator2;
  test_reduce(target_infos, query_mem_desc, generator1, generator2, 2, false);
}

TEST(Reduce, PerfectHashOneColColumnar) {
  const auto target_infos = generate_test_target_infos();
  auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 8, 0, 99);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator generator1;
  EvenNumberGenerator generator2;
  test_reduce(target_infos, query_mem_desc, generator1, generator2, 2, false);
}

TEST(Reduce, PerfectHashOneColColumnar32) {
  const auto target_infos = generate_test_target_infos();
  auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 4, 0, 99);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator generator1;
  EvenNumberGenerator generator2;
  test_reduce(target_infos, query_mem_desc, generator1, generator2, 2, false);
}

TEST(Reduce, PerfectHashOneColColumnar16) {
  std::vector<int8_t> group_column_widths{8};
  const int8_t suggested_agg_width = 2;
  const auto target_infos = generate_custom_agg_target_infos(
      group_column_widths,
      {kMAX, kMIN, kCOUNT, kSUM, kAVG},
      {kSMALLINT, kSMALLINT, kINT, kBIGINT, kDOUBLE},
      {kSMALLINT, kSMALLINT, kSMALLINT, kSMALLINT, kSMALLINT});
  auto query_mem_desc = perfect_hash_one_col_desc(
      target_infos, suggested_agg_width, 0, 99, group_column_widths);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator generator1;
  EvenNumberGenerator generator2;
  test_reduce(target_infos, query_mem_desc, generator1, generator2, 2, false);
}

TEST(Reduce, PerfectHashOneColColumnar8) {
  std::vector<int8_t> group_column_widths{8};
  const int8_t suggested_agg_width = 1;
  const auto target_infos = generate_custom_agg_target_infos(
      group_column_widths,
      {kMAX, kMIN, kCOUNT, kSUM, kAVG},
      {kTINYINT, kTINYINT, kINT, kBIGINT, kDOUBLE},
      {kTINYINT, kTINYINT, kTINYINT, kTINYINT, kTINYINT});
  auto query_mem_desc = perfect_hash_one_col_desc(
      target_infos, suggested_agg_width, 0, 99, group_column_widths);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator generator1;
  EvenNumberGenerator generator2;
  test_reduce(target_infos, query_mem_desc, generator1, generator2, 2, false);
}

TEST(Reduce, PerfectHashOneColKeyless) {
  const auto target_infos = generate_test_target_infos();
  auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 8, 0, 99);
  query_mem_desc.setHasKeylessHash(true);
  query_mem_desc.setTargetIdxForKey(2);
  EvenNumberGenerator generator1;
  EvenNumberGenerator generator2;
  test_reduce(target_infos, query_mem_desc, generator1, generator2, 2, false);
}

TEST(Reduce, PerfectHashOneColKeyless32) {
  const auto target_infos = generate_test_target_infos();
  auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 4, 0, 99);
  query_mem_desc.setHasKeylessHash(true);
  query_mem_desc.setTargetIdxForKey(2);
  EvenNumberGenerator generator1;
  EvenNumberGenerator generator2;
  test_reduce(target_infos, query_mem_desc, generator1, generator2, 2, false);
}

TEST(Reduce, PerfectHashOneColColumnarKeyless) {
  const auto target_infos = generate_test_target_infos();
  auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 8, 0, 99);
  query_mem_desc.setOutputColumnar(true);
  query_mem_desc.setHasKeylessHash(true);
  query_mem_desc.setTargetIdxForKey(2);
  EvenNumberGenerator generator1;
  EvenNumberGenerator generator2;
  test_reduce(target_infos, query_mem_desc, generator1, generator2, 2, false);
}

TEST(Reduce, PerfectHashOneColColumnarKeyless32) {
  const auto target_infos = generate_test_target_infos();
  auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 4, 0, 99);
  query_mem_desc.setOutputColumnar(true);
  query_mem_desc.setHasKeylessHash(true);
  query_mem_desc.setTargetIdxForKey(2);
  EvenNumberGenerator generator1;
  EvenNumberGenerator generator2;
  test_reduce(target_infos, query_mem_desc, generator1, generator2, 2, false);
}

TEST(Reduce, PerfectHashOneColColumnarKeyless16) {
  std::vector<int8_t> group_column_widths{8};
  const int8_t suggested_agg_width = 2;
  const auto target_infos = generate_custom_agg_target_infos(
      group_column_widths,
      {kAVG, kSUM, kMIN, kCOUNT, kMAX},
      {kDOUBLE, kINT, kSMALLINT, kINT, kSMALLINT},
      {kSMALLINT, kSMALLINT, kSMALLINT, kSMALLINT, kSMALLINT});
  auto query_mem_desc =
      perfect_hash_one_col_desc(target_infos, suggested_agg_width, 0, 99);
  query_mem_desc.setOutputColumnar(true);
  query_mem_desc.setHasKeylessHash(true);
  query_mem_desc.setTargetIdxForKey(2);
  EvenNumberGenerator generator1;
  EvenNumberGenerator generator2;
  test_reduce(target_infos, query_mem_desc, generator1, generator2, 2, false);
}

TEST(Reduce, PerfectHashOneColColumnarKeyless8) {
  std::vector<int8_t> group_column_widths{8};
  const int8_t suggested_agg_width = 1;
  const auto target_infos = generate_custom_agg_target_infos(
      group_column_widths,
      {kAVG, kSUM, kMIN, kCOUNT, kMAX},
      {kDOUBLE, kINT, kTINYINT, kINT, kTINYINT},
      {kTINYINT, kTINYINT, kTINYINT, kTINYINT, kTINYINT});
  auto query_mem_desc =
      perfect_hash_one_col_desc(target_infos, suggested_agg_width, 0, 99);
  query_mem_desc.setOutputColumnar(true);
  query_mem_desc.setHasKeylessHash(true);
  query_mem_desc.setTargetIdxForKey(2);
  EvenNumberGenerator generator1;
  EvenNumberGenerator generator2;
  test_reduce(target_infos, query_mem_desc, generator1, generator2, 2, false);
}

TEST(Reduce, PerfectHashTwoCol) {
  const auto target_infos = generate_test_target_infos();
  const auto query_mem_desc = perfect_hash_two_col_desc(target_infos, 8);
  EvenNumberGenerator generator1;
  EvenNumberGenerator generator2;
  test_reduce(target_infos, query_mem_desc, generator1, generator2, 2, false);
}

TEST(Reduce, PerfectHashTwoCol32) {
  const auto target_infos = generate_test_target_infos();
  const auto query_mem_desc = perfect_hash_two_col_desc(target_infos, 4);
  EvenNumberGenerator generator1;
  EvenNumberGenerator generator2;
  test_reduce(target_infos, query_mem_desc, generator1, generator2, 2, false);
}

TEST(Reduce, PerfectHashTwoColColumnar) {
  const auto target_infos = generate_test_target_infos();
  auto query_mem_desc = perfect_hash_two_col_desc(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator generator1;
  EvenNumberGenerator generator2;
  test_reduce(target_infos, query_mem_desc, generator1, generator2, 2, false);
}

TEST(Reduce, PerfectHashTwoColColumnar32) {
  const auto target_infos = generate_test_target_infos();
  auto query_mem_desc = perfect_hash_two_col_desc(target_infos, 4);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator generator1;
  EvenNumberGenerator generator2;
  test_reduce(target_infos, query_mem_desc, generator1, generator2, 2, false);
}

TEST(Reduce, PerfectHashTwoColKeyless) {
  const auto target_infos = generate_test_target_infos();
  auto query_mem_desc = perfect_hash_two_col_desc(target_infos, 8);
  query_mem_desc.setHasKeylessHash(true);
  query_mem_desc.setTargetIdxForKey(2);
  EvenNumberGenerator generator1;
  EvenNumberGenerator generator2;
  test_reduce(target_infos, query_mem_desc, generator1, generator2, 2, false);
}

TEST(Reduce, PerfectHashTwoColKeyless32) {
  const auto target_infos = generate_test_target_infos();
  auto query_mem_desc = perfect_hash_two_col_desc(target_infos, 4);
  query_mem_desc.setHasKeylessHash(true);
  query_mem_desc.setTargetIdxForKey(2);
  EvenNumberGenerator generator1;
  EvenNumberGenerator generator2;
  test_reduce(target_infos, query_mem_desc, generator1, generator2, 2, false);
}

TEST(Reduce, PerfectHashTwoColColumnarKeyless) {
  const auto target_infos = generate_test_target_infos();
  auto query_mem_desc = perfect_hash_two_col_desc(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  query_mem_desc.setHasKeylessHash(true);
  query_mem_desc.setTargetIdxForKey(2);
  EvenNumberGenerator generator1;
  EvenNumberGenerator generator2;
  test_reduce(target_infos, query_mem_desc, generator1, generator2, 2, false);
}

TEST(Reduce, PerfectHashTwoColColumnarKeyless32) {
  const auto target_infos = generate_test_target_infos();
  auto query_mem_desc = perfect_hash_two_col_desc(target_infos, 4);
  query_mem_desc.setOutputColumnar(true);
  query_mem_desc.setHasKeylessHash(true);
  query_mem_desc.setTargetIdxForKey(2);
  EvenNumberGenerator generator1;
  EvenNumberGenerator generator2;
  test_reduce(target_infos, query_mem_desc, generator1, generator2, 2, false);
}

TEST(Reduce, BaselineHash) {
  const auto target_infos = generate_test_target_infos();
  const auto query_mem_desc = baseline_hash_two_col_desc(target_infos, 8);
  EvenNumberGenerator generator1;
  ReverseOddOrEvenNumberGenerator generator2(2 * query_mem_desc.getEntryCount() - 1);
  test_reduce(target_infos, query_mem_desc, generator1, generator2, 1, true);
}

TEST(Reduce, BaselineHashColumnar) {
  const auto target_infos = generate_test_target_infos();
  auto query_mem_desc = baseline_hash_two_col_desc(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator generator1;
  ReverseOddOrEvenNumberGenerator generator2(2 * query_mem_desc.getEntryCount() - 1);
  test_reduce(target_infos, query_mem_desc, generator1, generator2, 1, true);
}

#ifndef HAVE_TSAN
// The large buffers tests allocate too much memory to instrument under TSAN.
// On hosts without enough free CPU buffer pool to fit the multi-GB
// allocations these tests intentionally trigger, treat OutOfMemory as a
// skip rather than a hard failure — the host can't exercise the 32-bit
// overflow code path, but that's not a defect of the code under test.
// CpuMgrArenaAllocator catches BufferMgr's OutOfMemory and re-throws as
// OutOfHostMemory (std::bad_alloc-derived, see Shared/checked_alloc.h).
// Catch both so we cover whichever propagates out of the reduction path.
#define SKIP_IF_OOM(stmt)                                         \
  try {                                                           \
    stmt;                                                         \
  } catch (const OutOfHostMemory& e) {                            \
    GTEST_SKIP() << "Insufficient CPU memory: " << e.what();      \
  } catch (const OutOfMemory& e) {                                \
    GTEST_SKIP() << "Insufficient CPU buffer pool: " << e.what(); \
  }

TEST(ReduceLargeBuffers, PerfectHashOne_Overflow32) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 8, 0, 222208903, {8});
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  SKIP_IF_OOM(test_reduce(target_infos, query_mem_desc, gen1, gen2, 2, false));
}

TEST(ReduceLargeBuffers, PerfectHashColumnarOne_Overflow32) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 8, 0, 222208903, {8});
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  SKIP_IF_OOM(test_reduce(target_infos, query_mem_desc, gen1, gen2, 2, false));
}

TEST(ReduceLargeBuffers, BaselineHash_Overflow32) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  auto query_mem_desc = baseline_hash_two_col_desc_overflow32(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  SKIP_IF_OOM(run_reduction(target_infos, query_mem_desc, gen1, gen2, 2));
}

TEST(ReduceLargeBuffers, BaselineHashColumnar_Overflow32) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  auto query_mem_desc = baseline_hash_two_col_desc_overflow32(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  SKIP_IF_OOM(run_reduction(target_infos, query_mem_desc, gen1, gen2, 2));
}
#undef SKIP_IF_OOM
#endif

TEST(MoreReduce, MissingValues) {
  std::vector<TargetInfo> target_infos;
  SQLTypeInfo bigint_ti(kBIGINT, false);
  SQLTypeInfo null_ti(kNULLT, false);
  target_infos.push_back(TargetInfo{false, kMIN, bigint_ti, null_ti, true, false});
  target_infos.push_back(TargetInfo{true, kCOUNT, bigint_ti, null_ti, true, false});
  auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 8, 7, 9);
  query_mem_desc.setHasKeylessHash(false);
  const auto row_set_mem_owner = std::make_shared<RowSetMemoryOwner>(
      Executor::getArenaBlockSize(), Executor::UNITARY_EXECUTOR_ID);
  const auto rs1 = std::make_unique<ResultSet>(
      target_infos, ExecutorDeviceType::CPU, query_mem_desc, row_set_mem_owner, 0, 0);
  const auto storage1 = rs1->allocateStorage();
  const auto rs2 = std::make_unique<ResultSet>(
      target_infos, ExecutorDeviceType::CPU, query_mem_desc, row_set_mem_owner, 0, 0);
  const auto storage2 = rs2->allocateStorage();
  {
    auto buff1 = reinterpret_cast<int64_t*>(storage1->getUnderlyingBuffer());
    buff1[0 * 3] = 7;
    buff1[1 * 3] = EMPTY_KEY_64;
    buff1[2 * 3] = EMPTY_KEY_64;
    buff1[0 * 3 + 1] = 7;
    buff1[1 * 3 + 1] = 0;
    buff1[2 * 3 + 1] = 0;
    buff1[0 * 3 + 2] = 15;
    buff1[1 * 3 + 2] = 0;
    buff1[2 * 3 + 2] = 0;
  }
  {
    auto buff2 = reinterpret_cast<int64_t*>(storage2->getUnderlyingBuffer());
    buff2[0 * 3] = EMPTY_KEY_64;
    buff2[1 * 3] = EMPTY_KEY_64;
    buff2[2 * 3] = 9;
    buff2[0 * 3 + 1] = 0;
    buff2[1 * 3 + 1] = 0;
    buff2[2 * 3 + 1] = 9;
    buff2[0 * 3 + 2] = 0;
    buff2[1 * 3 + 2] = 0;
    buff2[2 * 3 + 2] = 5;
  }
  ResultSetReductionJIT reduction_jit(rs1->getQueryMemDesc(),
                                      rs1->getTargetInfos(),
                                      rs1->getTargetInitVals(),
                                      Executor::UNITARY_EXECUTOR_ID);
  const auto reduction_code = reduction_jit.codegen();
  storage1->reduce(*storage2, {}, reduction_code, Executor::UNITARY_EXECUTOR_ID);
  {
    const auto row = rs1->getNextRow(false, false);
    CHECK_EQ(size_t(2), row.size());
    ASSERT_EQ(7, v<int64_t>(row[0]));
    ASSERT_EQ(15, v<int64_t>(row[1]));
  }
  {
    const auto row = rs1->getNextRow(false, false);
    CHECK_EQ(size_t(2), row.size());
    ASSERT_EQ(9, v<int64_t>(row[0]));
    ASSERT_EQ(5, v<int64_t>(row[1]));
  }
  {
    const auto row = rs1->getNextRow(false, false);
    ASSERT_EQ(size_t(0), row.size());
  }
}

TEST(MoreReduce, MissingValuesKeyless) {
  std::vector<TargetInfo> target_infos;
  SQLTypeInfo bigint_ti(kBIGINT, false);
  SQLTypeInfo null_ti(kNULLT, false);
  target_infos.push_back(TargetInfo{false, kMIN, bigint_ti, null_ti, true, false});
  target_infos.push_back(TargetInfo{true, kCOUNT, bigint_ti, null_ti, true, false});
  auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 8, 7, 9);
  query_mem_desc.setHasKeylessHash(true);
  const auto row_set_mem_owner = std::make_shared<RowSetMemoryOwner>(
      Executor::getArenaBlockSize(), Executor::UNITARY_EXECUTOR_ID);
  const auto rs1 = std::make_unique<ResultSet>(
      target_infos, ExecutorDeviceType::CPU, query_mem_desc, row_set_mem_owner, 0, 0);
  const auto storage1 = rs1->allocateStorage();
  const auto rs2 = std::make_unique<ResultSet>(
      target_infos, ExecutorDeviceType::CPU, query_mem_desc, row_set_mem_owner, 0, 0);
  const auto storage2 = rs2->allocateStorage();
  {
    auto buff1 = reinterpret_cast<int64_t*>(storage1->getUnderlyingBuffer());
    buff1[0 * 2] = 7;
    buff1[1 * 2] = 0;
    buff1[2 * 2] = 0;
    buff1[0 * 2 + 1] = 15;
    buff1[1 * 2 + 1] = 0;
    buff1[2 * 2 + 1] = 0;
  }
  {
    auto buff2 = reinterpret_cast<int64_t*>(storage2->getUnderlyingBuffer());
    buff2[0 * 2] = 0;
    buff2[1 * 2] = 0;
    buff2[2 * 2] = 9;
    buff2[0 * 2 + 1] = 0;
    buff2[1 * 2 + 1] = 0;
    buff2[2 * 2 + 1] = 5;
  }
  ResultSetReductionJIT reduction_jit(rs1->getQueryMemDesc(),
                                      rs1->getTargetInfos(),
                                      rs1->getTargetInitVals(),
                                      Executor::UNITARY_EXECUTOR_ID);
  const auto reduction_code = reduction_jit.codegen();
  storage1->reduce(*storage2, {}, reduction_code, Executor::UNITARY_EXECUTOR_ID);
  {
    const auto row = rs1->getNextRow(false, false);
    CHECK_EQ(size_t(2), row.size());
    ASSERT_EQ(7, v<int64_t>(row[0]));
    ASSERT_EQ(15, v<int64_t>(row[1]));
  }
  {
    const auto row = rs1->getNextRow(false, false);
    CHECK_EQ(size_t(2), row.size());
    ASSERT_EQ(9, v<int64_t>(row[0]));
    ASSERT_EQ(5, v<int64_t>(row[1]));
  }
  {
    const auto row = rs1->getNextRow(false, false);
    ASSERT_EQ(size_t(0), row.size());
  }
}

TEST(MoreReduce, ImplicitInitialValuesFollowModeAndGeometrySlots) {
  ScopeGuard restore = [saved = g_enable_result_reduction_pipeline] {
    g_enable_result_reduction_pipeline = saved;
  };
  const SQLTypeInfo result{kBIGINT, false}, arg{kINT, true};
  const TargetInfo sum{true, kSUM, result, arg, true, false};
  const auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                         Executor::UNITARY_EXECUTOR_ID);
  for (const size_t geo_slots : {1u, 4u}) {
    const SQLTypeInfo geometry{geo_slots == 1 ? kPOINT : kPOLYGON, true};
    const TargetInfo geo{
        false, kMIN, geometry, SQLTypeInfo(kNULLT), false, false, geo_slots == 1};
    QueryMemoryDescriptor desc(QueryDescriptionType::Projection, 0, 0, false, {8});
    desc.setEntryCount(1);
    desc.addColSlotInfo(std::vector<std::tuple<int8_t, int8_t>>(geo_slots, {8, 8}));
    desc.addColSlotInfo({{8, 8}});
    for (const bool pipeline : {false, true}) {
      g_enable_result_reduction_pipeline = pipeline;
      std::vector<int64_t> expected(geo_slots, 0);
      expected.push_back(pipeline ? int64_t{0xdeadbeef} : NULL_BIGINT);
      ResultSet inferred({geo, sum}, ExecutorDeviceType::CPU, desc, owner, 0, 0);
      inferred.allocateStorage();
      EXPECT_EQ(expected, inferred.getTargetInitVals());
      ResultSet supplied({geo, sum}, ExecutorDeviceType::CPU, desc, owner, 0, 0);
      expected.back() = 91;
      supplied.allocateStorage(expected);
      EXPECT_EQ(expected, supplied.getTargetInitVals());
    }
  }
}

TEST(MoreReduce, ColumnarPerfectInitSkipsInterleavedMappedKey) {
  ScopeGuard restore = [saved = g_enable_result_reduction_pipeline] {
    g_enable_result_reduction_pipeline = saved;
  };
  const SQLTypeInfo type{kBIGINT, false}, null_type{kNULLT, false};
  const std::vector<TargetInfo> targets{{true, kCOUNT, type, null_type, true, false},
                                        {false, kMIN, type, null_type, false, false},
                                        {true, kSUM, type, type, true, false}};
  QueryMemoryDescriptor desc(QueryDescriptionType::GroupByPerfectHash, 7, 7, false, {8});
  desc.setEntryCount(1);
  desc.setOutputColumnar(true);
  desc.addColSlotInfo({{8, 8}});
  desc.addColSlotInfo({{0, 0}});
  desc.addColSlotInfo({{8, 8}});
  desc.setAllTargetGroupbyIndices({-1, 0, -1});
  const auto executor = Executor::UNITARY_EXECUTOR_ID;
  auto owner =
      std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(), executor);
  for (const bool pipeline : {false, true}) {
    g_enable_result_reduction_pipeline = pipeline;
    ResultSet lhs(targets, ExecutorDeviceType::CPU, desc, owner, 0, 0);
    ResultSet rhs(targets, ExecutorDeviceType::CPU, desc, owner, 0, 0);
    auto left = lhs.allocateStorage();
    auto right = rhs.allocateStorage();
    ASSERT_EQ((std::vector<int64_t>{0, NULL_BIGINT}), lhs.getTargetInitVals());
    ASSERT_EQ(3 * sizeof(int64_t), desc.getBufferSizeBytes(ExecutorDeviceType::CPU));
    const std::array<int64_t, 3> a{{7, 2, NULL_BIGINT}}, b{{7, 3, 13}};
    std::copy(
        a.begin(), a.end(), reinterpret_cast<int64_t*>(left->getUnderlyingBuffer()));
    std::copy(
        b.begin(), b.end(), reinterpret_cast<int64_t*>(right->getUnderlyingBuffer()));
    left->reduce(*right, {}, ReductionCode{}, executor);
    const auto values = reinterpret_cast<const int64_t*>(left->getUnderlyingBuffer());
    EXPECT_EQ(7, values[0]);
    EXPECT_EQ(5, values[1]);
    EXPECT_EQ(13, values[2]);
  }
}

TEST(MoreReduce, AllNullSerializedSampleHasNoPayloadToRewrite) {
  ScopeGuard restore = [pipeline = g_enable_result_reduction_pipeline] {
    g_enable_result_reduction_pipeline = pipeline;
  };
  const SQLTypeInfo text(kTEXT, false, kENCODING_NONE);
  const std::vector<TargetInfo> targets{{true, kSAMPLE, text, text, true, false}};
  auto desc = perfect_hash_one_col_desc(targets, 8, 7, 7, {8});
  desc.setHasKeylessHash(false);
  ASSERT_EQ(size_t{1}, desc.getEntryCount());
  ASSERT_EQ(3 * sizeof(int64_t), desc.getRowSize());
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  for (const bool pipeline : {false, true}) {
    g_enable_result_reduction_pipeline = pipeline;
    for (const bool is_null : {true, false}) {
      SCOPED_TRACE(::testing::Message()
                   << "pipeline=" << pipeline << " null=" << is_null);
      std::vector<std::string> payloads;
      if (!is_null) {
        payloads.emplace_back("");
      }
      ResultSet rows(targets, ExecutorDeviceType::CPU, desc, owner, 0, 0);
      const auto storage = rows.allocateStorage({0, 0});
      auto* fields = reinterpret_cast<int64_t*>(storage->getUnderlyingBuffer());
      fields[0] = 7;  // Occupied group, irrespective of its aggregate value.
      fields[1] = is_null ? -1 : 0;
      fields[2] = 0;
      storage->rewriteAggregateBufferOffsets(payloads);
      rows.setSeparateVarlenStorageValid(true);
      if (is_null) {
        // With no payloads the rewriter leaves the serialized NULL index in place.
        ASSERT_EQ(int64_t{-1}, fields[1]);
      } else {
        ASSERT_EQ(reinterpret_cast<int64_t>(payloads.front().c_str()), fields[1]);
      }
      const auto row = rows.getNextRow(false, false);
      ASSERT_EQ(size_t{1}, row.size());
      const auto value = v<NullableString>(row.front());
      if (is_null) {
        const auto ptr = boost::get<void*>(&value);
        ASSERT_TRUE(ptr);
        EXPECT_EQ(nullptr, *ptr);
      } else {
        const auto str = boost::get<std::string>(&value);
        ASSERT_TRUE(str);
        EXPECT_TRUE(str->empty());
      }
      EXPECT_TRUE(rows.getNextRow(false, false).empty());
    }
  }
}

TEST(MoreReduce, OffsetRewrite) {
  std::vector<TargetInfo> target_infos;
  SQLTypeInfo bigint_ti(kBIGINT, false);
  SQLTypeInfo real_str_ti(kTEXT, true, kENCODING_NONE);
  SQLTypeInfo null_ti(kNULLT, false);

  target_infos.push_back(TargetInfo{false, kMIN, bigint_ti, null_ti, true, false});
  target_infos.push_back(TargetInfo{true, kSAMPLE, real_str_ti, null_ti, true, false});
  auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 8, 7, 10);
  query_mem_desc.setHasKeylessHash(false);
  const auto row_set_mem_owner = std::make_shared<RowSetMemoryOwner>(
      Executor::getArenaBlockSize(), Executor::UNITARY_EXECUTOR_ID);
  const auto rs1 = std::make_unique<ResultSet>(
      target_infos, ExecutorDeviceType::CPU, query_mem_desc, row_set_mem_owner, 0, 0);
  const auto storage1 = rs1->allocateStorage();
  const auto rs2 = std::make_unique<ResultSet>(
      target_infos, ExecutorDeviceType::CPU, query_mem_desc, row_set_mem_owner, 0, 0);
  const auto storage2 = rs2->allocateStorage();
  std::vector<std::string> serialized_varlen_buffer{"foo", "bar", "hello"};

  {
    auto buff1 = reinterpret_cast<int64_t*>(storage1->getUnderlyingBuffer());
    buff1[0 * 4] = 7;
    buff1[1 * 4] = 8;
    buff1[2 * 4] = 9;
    buff1[0 * 4 + 1] = 7;
    buff1[1 * 4 + 1] = 8;
    buff1[2 * 4 + 1] = 9;
    buff1[0 * 4 + 2] = -1;
    buff1[1 * 4 + 2] = 0;
    buff1[2 * 4 + 2] = 1;
    buff1[3 * 4] = buff1[3 * 4 + 1] = 10;
    buff1[3 * 4 + 2] = buff1[3 * 4 + 3] = 0;
    buff1[0 * 4 + 3] = 0;
    buff1[1 * 4 + 3] = 0;
    buff1[2 * 4 + 3] = 0;
  }
  {
    auto buff2 = reinterpret_cast<int64_t*>(storage2->getUnderlyingBuffer());
    buff2[0 * 4] = 7;
    buff2[1 * 4] = 8;
    buff2[2 * 4] = 9;
    buff2[0 * 4 + 1] = 7;
    buff2[1 * 4 + 1] = 8;
    buff2[2 * 4 + 1] = 9;
    buff2[0 * 4 + 2] = -1;
    buff2[1 * 4 + 2] = 2;
    buff2[2 * 4 + 2] = 1;
    buff2[3 * 4] = buff2[3 * 4 + 1] = 10;
    buff2[3 * 4 + 2] = buff2[3 * 4 + 3] = 0;
    buff2[0 * 4 + 3] = 0;
    buff2[1 * 4 + 3] = 0;
    buff2[2 * 4 + 3] = 0;
  }

  storage1->rewriteAggregateBufferOffsets(serialized_varlen_buffer);
  ResultSetReductionJIT reduction_jit(rs1->getQueryMemDesc(),
                                      rs1->getTargetInfos(),
                                      rs1->getTargetInitVals(),
                                      Executor::UNITARY_EXECUTOR_ID);
  const auto reduction_code = reduction_jit.codegen();
  storage1->reduce(
      *storage2, serialized_varlen_buffer, reduction_code, Executor::UNITARY_EXECUTOR_ID);
  rs1->setSeparateVarlenStorageValid(true);
  {
    const auto row = rs1->getNextRow(false, false);
    CHECK_EQ(size_t(2), row.size());
    ASSERT_EQ(7, v<int64_t>(row[0]));
    const auto nullable_str = v<NullableString>(row[1]);
    const auto null_ptr = boost::get<void*>(&nullable_str);
    ASSERT_TRUE(null_ptr && !*null_ptr);
  }
  {
    const auto row = rs1->getNextRow(false, false);
    CHECK_EQ(size_t(2), row.size());
    ASSERT_EQ(8, v<int64_t>(row[0]));
    ASSERT_EQ("hello", boost::get<std::string>(v<NullableString>(row[1])));
  }
  {
    const auto row = rs1->getNextRow(false, false);
    CHECK_EQ(size_t(2), row.size());
    ASSERT_EQ(9, v<int64_t>(row[0]));
    ASSERT_EQ("bar", boost::get<std::string>(v<NullableString>(row[1])));
  }
  {
    const auto row = rs1->getNextRow(false, false);
    ASSERT_EQ(size_t(2), row.size());
    EXPECT_EQ(10, v<int64_t>(row[0]));
    EXPECT_EQ("foo", boost::get<std::string>(v<NullableString>(row[1])));
  }
  {
    const auto row = rs1->getNextRow(false, false);
    ASSERT_EQ(size_t(0), row.size());
  }
}

namespace {

template <typename T>
std::string arr_to_byte_string(const std::vector<T>& in) {
  auto data_ptr = reinterpret_cast<const char*>(in.data());
  return std::string(data_ptr, data_ptr + in.size() * sizeof(T));
}

}  // namespace

TEST(MoreReduce, OffsetRewriteGeo) {
  std::vector<TargetInfo> target_infos;
  SQLTypeInfo int_ti(kINT, false);
  SQLTypeInfo multipoly_ti(kMULTIPOLYGON, false);
  SQLTypeInfo null_ti(kNULLT, false);

  target_infos.push_back(TargetInfo{true, kSAMPLE, multipoly_ti, null_ti, true, false});
  target_infos.push_back(TargetInfo{true, kSUM, int_ti, int_ti, true, false});

  auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 8, 7, 9);
  query_mem_desc.setHasKeylessHash(false);
  const auto row_set_mem_owner = std::make_shared<RowSetMemoryOwner>(
      Executor::getArenaBlockSize(), Executor::UNITARY_EXECUTOR_ID);
  const auto rs1 = std::make_unique<ResultSet>(
      target_infos, ExecutorDeviceType::CPU, query_mem_desc, row_set_mem_owner, 0, 0);
  const auto storage1 = rs1->allocateStorage();
  const auto rs2 = std::make_unique<ResultSet>(
      target_infos, ExecutorDeviceType::CPU, query_mem_desc, row_set_mem_owner, 0, 0);
  const auto storage2 = rs2->allocateStorage();
  std::vector<std::string> serialized_varlen_buffer{
      arr_to_byte_string(std::vector<double>{1, 1, 2, 2, 3, 3, 4, 4}),
      arr_to_byte_string(std::vector<int32_t>{4}),
      arr_to_byte_string(std::vector<int32_t>{1}),
      arr_to_byte_string(std::vector<double>{1, 1, 2, 2, 3, 3, 4, 4, 5, 5}),
      arr_to_byte_string(std::vector<int32_t>{5}),
      arr_to_byte_string(std::vector<int32_t>{1})};

  {
    auto buff1 = reinterpret_cast<int64_t*>(storage1->getUnderlyingBuffer());
    buff1[0 * 8] = 7;  // key
    buff1[1 * 8] = 8;
    buff1[2 * 8] = 9;
    buff1[0 * 8 + 1] = 0;  // coords
    buff1[1 * 8 + 1] = 3;
    buff1[2 * 8 + 1] = 0;
    buff1[0 * 8 + 3] = 1;  // ring sizes
    buff1[1 * 8 + 3] = 4;
    buff1[2 * 8 + 3] = 1;
    buff1[0 * 8 + 5] = 2;  // poly rings
    buff1[1 * 8 + 5] = 5;
    buff1[2 * 8 + 5] = 2;
    buff1[0 * 8 + 7] = 1;  // int argument to sum
    buff1[1 * 8 + 7] = 2;
    buff1[2 * 8 + 7] = 3;
  }
  {
    auto buff2 = reinterpret_cast<int64_t*>(storage2->getUnderlyingBuffer());
    buff2[0 * 8] = 7;  // key
    buff2[1 * 8] = 8;
    buff2[2 * 8] = 9;
    buff2[0 * 8 + 1] = 0;  // coords
    buff2[1 * 8 + 1] = 3;
    buff2[2 * 8 + 1] = 0;
    buff2[0 * 8 + 3] = 1;  // ring sizes
    buff2[1 * 8 + 3] = 4;
    buff2[2 * 8 + 3] = 1;
    buff2[0 * 8 + 5] = 2;  // poly rings
    buff2[1 * 8 + 5] = 5;
    buff2[2 * 8 + 5] = 2;
    buff2[0 * 8 + 7] = 4;  // int argument to sum
    buff2[1 * 8 + 7] = 5;
    buff2[2 * 8 + 7] = 6;
  }

  storage1->rewriteAggregateBufferOffsets(serialized_varlen_buffer);
  ResultSetReductionJIT reduction_jit(rs1->getQueryMemDesc(),
                                      rs1->getTargetInfos(),
                                      rs1->getTargetInitVals(),
                                      Executor::UNITARY_EXECUTOR_ID);
  const auto reduction_code = reduction_jit.codegen();
  storage1->reduce(
      *storage2, serialized_varlen_buffer, reduction_code, Executor::UNITARY_EXECUTOR_ID);
  rs1->setGeoReturnType(ResultSet::GeoReturnType::WktString);
  rs1->setSeparateVarlenStorageValid(true);
  {
    const auto row = rs1->getNextRow(false, false);
    CHECK_EQ(size_t(2), row.size());
    ASSERT_EQ("MULTIPOLYGON (((1 1,2 2,3 3,4 4,1 1)))",
              boost::get<std::string>(v<NullableString>(row[0])));
    ASSERT_EQ(5, v<int64_t>(row[1]));
  }
  {
    const auto row = rs1->getNextRow(false, false);
    CHECK_EQ(size_t(2), row.size());
    ASSERT_EQ("MULTIPOLYGON (((1 1,2 2,3 3,4 4,5 5,1 1)))",
              boost::get<std::string>(v<NullableString>(row[0])));
    ASSERT_EQ(7, v<int64_t>(row[1]));
  }
  {
    const auto row = rs1->getNextRow(false, false);
    CHECK_EQ(size_t(2), row.size());
    ASSERT_EQ("MULTIPOLYGON (((1 1,2 2,3 3,4 4,1 1)))",
              boost::get<std::string>(v<NullableString>(row[0])));
    ASSERT_EQ(9, v<int64_t>(row[1]));
  }
  {
    const auto row = rs1->getNextRow(false, false);
    ASSERT_EQ(size_t(0), row.size());
  }
}

TEST(MoreReduce, OffsetRewriteGeoKeyless) {
  std::vector<TargetInfo> target_infos;
  SQLTypeInfo int_ti(kINT, false);
  SQLTypeInfo multipoly_ti(kMULTIPOLYGON, false);
  SQLTypeInfo null_ti(kNULLT, false);

  target_infos.push_back(TargetInfo{false, kCOUNT, int_ti, null_ti, true, false});
  target_infos.push_back(TargetInfo{true, kSAMPLE, multipoly_ti, null_ti, true, false});
  target_infos.push_back(TargetInfo{true, kSUM, int_ti, int_ti, true, false});

  auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 8, 7, 9);
  query_mem_desc.setHasKeylessHash(true);
  query_mem_desc.setTargetIdxForKey(0);
  const auto row_set_mem_owner = std::make_shared<RowSetMemoryOwner>(
      Executor::getArenaBlockSize(), Executor::UNITARY_EXECUTOR_ID);
  const auto rs1 = std::make_unique<ResultSet>(
      target_infos, ExecutorDeviceType::CPU, query_mem_desc, row_set_mem_owner, 0, 0);
  const auto storage1 = rs1->allocateStorage();
  const auto rs2 = std::make_unique<ResultSet>(
      target_infos, ExecutorDeviceType::CPU, query_mem_desc, row_set_mem_owner, 0, 0);
  const auto storage2 = rs2->allocateStorage();
  std::vector<std::string> serialized_varlen_buffer{
      arr_to_byte_string(std::vector<double>{1, 1, 2, 2, 3, 3, 4, 4}),
      arr_to_byte_string(std::vector<int32_t>{4}),
      arr_to_byte_string(std::vector<int32_t>{1}),
      arr_to_byte_string(std::vector<double>{1, 1, 2, 2, 3, 3, 4, 4, 5, 5}),
      arr_to_byte_string(std::vector<int32_t>{5}),
      arr_to_byte_string(std::vector<int32_t>{1})};

  {
    auto buff1 = reinterpret_cast<int64_t*>(storage1->getUnderlyingBuffer());
    buff1[0 * 8] = 7;  // key
    buff1[1 * 8] = 8;
    buff1[2 * 8] = 9;
    buff1[0 * 8 + 1] = 0;  // coords
    buff1[1 * 8 + 1] = 3;
    buff1[2 * 8 + 1] = 0;
    buff1[0 * 8 + 3] = 1;  // ring sizes
    buff1[1 * 8 + 3] = 4;
    buff1[2 * 8 + 3] = 1;
    buff1[0 * 8 + 5] = 2;  // poly rings
    buff1[1 * 8 + 5] = 5;
    buff1[2 * 8 + 5] = 2;
    buff1[0 * 8 + 7] = 1;  // int argument to sum
    buff1[1 * 8 + 7] = 2;
    buff1[2 * 8 + 7] = 3;
  }
  {
    auto buff2 = reinterpret_cast<int64_t*>(storage2->getUnderlyingBuffer());
    buff2[0 * 8] = 7;  // key
    buff2[1 * 8] = 8;
    buff2[2 * 8] = 9;
    buff2[0 * 8 + 1] = 0;  // coords
    buff2[1 * 8 + 1] = 3;
    buff2[2 * 8 + 1] = 0;
    buff2[0 * 8 + 3] = 1;  // ring sizes
    buff2[1 * 8 + 3] = 4;
    buff2[2 * 8 + 3] = 1;
    buff2[0 * 8 + 5] = 2;  // poly rings
    buff2[1 * 8 + 5] = 5;
    buff2[2 * 8 + 5] = 2;
    buff2[0 * 8 + 7] = 4;  // int argument to sum
    buff2[1 * 8 + 7] = 5;
    buff2[2 * 8 + 7] = 6;
  }

  storage1->rewriteAggregateBufferOffsets(serialized_varlen_buffer);
  ResultSetReductionJIT reduction_jit(rs1->getQueryMemDesc(),
                                      rs1->getTargetInfos(),
                                      rs1->getTargetInitVals(),
                                      Executor::UNITARY_EXECUTOR_ID);
  const auto reduction_code = reduction_jit.codegen();
  storage1->reduce(
      *storage2, serialized_varlen_buffer, reduction_code, Executor::UNITARY_EXECUTOR_ID);
  rs1->setGeoReturnType(ResultSet::GeoReturnType::WktString);
  rs1->setSeparateVarlenStorageValid(true);
  {
    const auto row = rs1->getNextRow(false, false);
    CHECK_EQ(size_t(3), row.size());
    ASSERT_EQ(7, v<int64_t>(row[0]));
    ASSERT_EQ("MULTIPOLYGON (((1 1,2 2,3 3,4 4,1 1)))",
              boost::get<std::string>(v<NullableString>(row[1])));
    ASSERT_EQ(5, v<int64_t>(row[2]));
  }
  {
    const auto row = rs1->getNextRow(false, false);
    CHECK_EQ(size_t(3), row.size());
    ASSERT_EQ(8, v<int64_t>(row[0]));
    ASSERT_EQ("MULTIPOLYGON (((1 1,2 2,3 3,4 4,5 5,1 1)))",
              boost::get<std::string>(v<NullableString>(row[1])));
    ASSERT_EQ(7, v<int64_t>(row[2]));
  }
  {
    const auto row = rs1->getNextRow(false, false);
    CHECK_EQ(size_t(3), row.size());
    ASSERT_EQ(9, v<int64_t>(row[0]));
    ASSERT_EQ("MULTIPOLYGON (((1 1,2 2,3 3,4 4,1 1)))",
              boost::get<std::string>(v<NullableString>(row[1])));
    ASSERT_EQ(9, v<int64_t>(row[2]));
  }
  {
    const auto row = rs1->getNextRow(false, false);
    ASSERT_EQ(size_t(0), row.size());
  }
}

/* FLOW #1: Perfect_Hash_Row_Based testcases */
TEST(ReduceRandomGroups, PerfectHashOneCol_Small_2525) {
  const auto target_infos = generate_random_groups_target_infos();
  const auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  // const auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 8, 0, 99);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 25, prct2 = 25;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

TEST(ReduceRandomGroups, PerfectHashOneCol_Small_2575) {
  const auto target_infos = generate_random_groups_target_infos();
  const auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  // const auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 8, 0, 99);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 25, prct2 = 75;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

TEST(ReduceRandomGroups, PerfectHashOneCol_Small_5050) {
  const auto target_infos = generate_random_groups_target_infos();
  const auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  // const auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 8, 0, 99);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 50, prct2 = 50;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

TEST(ReduceRandomGroups, PerfectHashOneCol_Small_7525) {
  const auto target_infos = generate_random_groups_target_infos();
  const auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  // const auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 8, 0, 99);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 75, prct2 = 25;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

TEST(ReduceRandomGroups, PerfectHashOneCol_Small_25100) {
  const auto target_infos = generate_random_groups_target_infos();
  const auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  // const auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 8, 0, 99);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 25, prct2 = 100;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

TEST(ReduceRandomGroups, PerfectHashOneCol_Small_10025) {
  const auto target_infos = generate_random_groups_target_infos();
  const auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  // const auto query_mem_desc = perfect_hash_one_col_desc(target_infos, 8, 0, 99);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 100, prct2 = 25;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

TEST(ReduceRandomGroups, PerfectHashOneCol_Small_9505) {
  const auto target_infos = generate_random_groups_target_infos();
  const auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 95, prct2 = 5;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

TEST(ReduceRandomGroups, PerfectHashOneCol_Small_100100) {
  const auto target_infos = generate_random_groups_target_infos();
  const auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 100, prct2 = 100;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

TEST(ReduceRandomGroups, PerfectHashOneCol_Small_2500) {
  const auto target_infos = generate_random_groups_target_infos();
  const auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 25, prct2 = 0;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

TEST(ReduceRandomGroups, PerfectHashOneCol_Small_0075) {
  const auto target_infos = generate_random_groups_target_infos();
  const auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 0, prct2 = 75;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

/* FLOW #2: Non_Perfect_Hash_Row_Based testcases */
TEST(ReduceRandomGroups, BaselineHash_Large_5050) {
  const auto target_infos = generate_random_groups_target_infos();
  const auto query_mem_desc = baseline_hash_two_col_desc_large(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 50, prct2 = 50;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

TEST(ReduceRandomGroups, BaselineHash_Large_7525) {
  const auto target_infos = generate_random_groups_target_infos();
  const auto query_mem_desc = baseline_hash_two_col_desc_large(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 75, prct2 = 25;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

TEST(ReduceRandomGroups, BaselineHash_Large_2575) {
  const auto target_infos = generate_random_groups_target_infos();
  const auto query_mem_desc = baseline_hash_two_col_desc_large(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 25, prct2 = 75;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

TEST(ReduceRandomGroups, BaselineHash_Large_1020) {
  const auto target_infos = generate_random_groups_target_infos();
  const auto query_mem_desc = baseline_hash_two_col_desc_large(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 10, prct2 = 20;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

TEST(ReduceRandomGroups, BaselineHash_Large_100100) {
  const auto target_infos = generate_random_groups_target_infos();
  const auto query_mem_desc = baseline_hash_two_col_desc_large(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 100, prct2 = 100;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

TEST(ReduceRandomGroups, BaselineHash_Large_2500) {
  const auto target_infos = generate_random_groups_target_infos();
  const auto query_mem_desc = baseline_hash_two_col_desc_large(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 25, prct2 = 0;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

TEST(ReduceRandomGroups, BaselineHash_Large_0075) {
  const auto target_infos = generate_random_groups_target_infos();
  const auto query_mem_desc = baseline_hash_two_col_desc_large(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 0, prct2 = 75;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

/*  FLOW #3: Perfect_Hash_Column_Based testcases */
TEST(ReduceRandomGroups, PerfectHashOneColColumnar_Small_5050) {
  const auto target_infos = generate_random_groups_target_infos();
  auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 50, prct2 = 50;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

TEST(ReduceRandomGroups, PerfectHashOneColColumnar_Small_25100) {
  const auto target_infos = generate_random_groups_target_infos();
  auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 25, prct2 = 100;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

TEST(ReduceRandomGroups, PerfectHashOneColColumnar_Small_10025) {
  const auto target_infos = generate_random_groups_target_infos();
  auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 100, prct2 = 25;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

TEST(ReduceRandomGroups, PerfectHashOneColColumnar_Small_100100) {
  const auto target_infos = generate_random_groups_target_infos();
  auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 100, prct2 = 100;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

TEST(ReduceRandomGroups, PerfectHashOneColColumnar_Small_2500) {
  const auto target_infos = generate_random_groups_target_infos();
  auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 25, prct2 = 0;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

TEST(ReduceRandomGroups, PerfectHashOneColColumnar_Small_0075) {
  const auto target_infos = generate_random_groups_target_infos();
  auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 0, prct2 = 75;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

/* FLOW #4: Non_Perfect_Hash_Column_Based testcases */
TEST(ReduceRandomGroups, BaselineHashColumnar_Large_5050) {
  const auto target_infos = generate_random_groups_target_infos();
  auto query_mem_desc = baseline_hash_two_col_desc_large(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 50, prct2 = 50;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

TEST(ReduceRandomGroups, BaselineHashColumnar_Large_25100) {
  const auto target_infos = generate_random_groups_target_infos();
  auto query_mem_desc = baseline_hash_two_col_desc_large(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 25, prct2 = 100;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

TEST(ReduceRandomGroups, BaselineHashColumnar_Large_10025) {
  const auto target_infos = generate_random_groups_target_infos();
  auto query_mem_desc = baseline_hash_two_col_desc_large(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 100, prct2 = 25;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

TEST(ReduceRandomGroups, BaselineHashColumnar_Large_100100) {
  const auto target_infos = generate_random_groups_target_infos();
  auto query_mem_desc = baseline_hash_two_col_desc_large(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 100, prct2 = 100;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

TEST(ReduceRandomGroups, BaselineHashColumnar_Large_2500) {
  const auto target_infos = generate_random_groups_target_infos();
  auto query_mem_desc = baseline_hash_two_col_desc_large(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 25, prct2 = 0;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

TEST(ReduceRandomGroups, BaselineHashColumnar_Large_0075) {
  const auto target_infos = generate_random_groups_target_infos();
  auto query_mem_desc = baseline_hash_two_col_desc_large(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 0, prct2 = 75;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent);
}

/* FLOW #5: Perfect_Hash_Row_Based_NullVal testcases */
TEST(ReduceRandomGroups, PerfectHashOneCol_NullVal_2525) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  const auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 25, prct2 = 25;
  ASSERT_LE(prct1, 100);
  ASSERT_LE(prct2, 100);
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

TEST(ReduceRandomGroups, PerfectHashOneCol_NullVal_2575) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  const auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 25, prct2 = 75;
  ASSERT_LE(prct1, 100);
  ASSERT_LE(prct2, 100);
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

TEST(ReduceRandomGroups, PerfectHashOneCol_NullVal_5050) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  const auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 50, prct2 = 50;
  ASSERT_LE(prct1, 100);
  ASSERT_LE(prct2, 100);
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

TEST(ReduceRandomGroups, PerfectHashOneCol_NullVal_7525) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  const auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 75, prct2 = 25;
  ASSERT_LE(prct1, 100);
  ASSERT_LE(prct2, 100);
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

TEST(ReduceRandomGroups, PerfectHashOneCol_NullVal_25100) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  const auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 25, prct2 = 100;
  ASSERT_LE(prct1, 100);
  ASSERT_LE(prct2, 100);
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

TEST(ReduceRandomGroups, PerfectHashOneCol_NullVal_10025) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  const auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 100, prct2 = 25;
  ASSERT_LE(prct1, 100);
  ASSERT_LE(prct2, 100);
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

TEST(ReduceRandomGroups, PerfectHashOneCol_NullVal_100100) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  const auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 100, prct2 = 100;
  ASSERT_LE(prct1, 100);
  ASSERT_LE(prct2, 100);
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

TEST(ReduceRandomGroups, PerfectHashOneCol_NullVal_2500) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  const auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 25, prct2 = 0;
  ASSERT_LE(prct1, 100);
  ASSERT_LE(prct2, 100);
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

TEST(ReduceRandomGroups, PerfectHashOneCol_NullVal_0075) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  const auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 0, prct2 = 75;
  ASSERT_LE(prct1, 100);
  ASSERT_LE(prct2, 100);
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

/* FLOW #6: Perfect_Hash_Column_Based_NullVal testcases */
TEST(ReduceRandomGroups, PerfectHashOneColColumnar_NullVal_5050) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 50, prct2 = 50;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

TEST(ReduceRandomGroups, PerfectHashOneColColumnar_NullVal_25100) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 25, prct2 = 100;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

TEST(ReduceRandomGroups, PerfectHashOneColColumnar_NullVal_10025) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 100, prct2 = 25;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

TEST(ReduceRandomGroups, PerfectHashOneColColumnar_NullVal_100100) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 100, prct2 = 100;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

TEST(ReduceRandomGroups, PerfectHashOneColColumnar_NullVal_2500) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 25, prct2 = 0;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

TEST(ReduceRandomGroups, PerfectHashOneColColumnar_NullVal_0075) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  auto query_mem_desc = perfect_hash_one_col_desc_small(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 0, prct2 = 75;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

/* FLOW #7: Non_Perfect_Hash_Row_Based_NullVal testcases */
TEST(ReduceRandomGroups, BaselineHash_Large_NullVal_5050) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  const auto query_mem_desc = baseline_hash_two_col_desc_large(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 50, prct2 = 50;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

TEST(ReduceRandomGroups, BaselineHash_Large_NullVal_7525) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  const auto query_mem_desc = baseline_hash_two_col_desc_large(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 75, prct2 = 25;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

TEST(ReduceRandomGroups, BaselineHash_Large_NullVal_2575) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  const auto query_mem_desc = baseline_hash_two_col_desc_large(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 25, prct2 = 75;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

TEST(ReduceRandomGroups, BaselineHash_Large_NullVal_1020) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  const auto query_mem_desc = baseline_hash_two_col_desc_large(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 10, prct2 = 20;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

TEST(ReduceRandomGroups, BaselineHash_Large_NullVal_100100) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  const auto query_mem_desc = baseline_hash_two_col_desc_large(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 100, prct2 = 100;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

TEST(ReduceRandomGroups, BaselineHash_Large_NullVal_2500) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  const auto query_mem_desc = baseline_hash_two_col_desc_large(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 25, prct2 = 0;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

TEST(ReduceRandomGroups, BaselineHash_Large_NullVal_0075) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  const auto query_mem_desc = baseline_hash_two_col_desc_large(target_infos, 8);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 0, prct2 = 75;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

/* FLOW #8: Non_Perfect_Hash_Column_Based_NullVal testcases */
TEST(ReduceRandomGroups, BaselineHashColumnar_Large_NullVal_5050) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  auto query_mem_desc = baseline_hash_two_col_desc_large(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 50, prct2 = 50;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

TEST(ReduceRandomGroups, BaselineHashColumnar_Large_NullVal_25100) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  auto query_mem_desc = baseline_hash_two_col_desc_large(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 25, prct2 = 100;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

TEST(ReduceRandomGroups, BaselineHashColumnar_Large_NullVal_10025) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  auto query_mem_desc = baseline_hash_two_col_desc_large(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 100, prct2 = 25;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

TEST(ReduceRandomGroups, BaselineHashColumnar_Large_NullVal_100100) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  auto query_mem_desc = baseline_hash_two_col_desc_large(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 100, prct2 = 100;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

TEST(ReduceRandomGroups, BaselineHashColumnar_Large_NullVal_2500) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  auto query_mem_desc = baseline_hash_two_col_desc_large(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 25, prct2 = 0;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

TEST(ReduceRandomGroups, BaselineHashColumnar_Large_NullVal_0075) {
  const auto target_infos = generate_random_groups_nullable_target_infos();
  auto query_mem_desc = baseline_hash_two_col_desc_large(target_infos, 8);
  query_mem_desc.setOutputColumnar(true);
  EvenNumberGenerator gen1;
  EvenNumberGenerator gen2;
  const int prct1 = 0, prct2 = 75;
  bool silent = false;  // true/false - don't/do print diagnostic messages
  silent = true;
  test_reduce_random_groups(
      target_infos, query_mem_desc, gen1, gen2, prct1, prct2, silent, 2);
}

TEST(ResultsetConversion, EnforceParallelColumnarConversion) {
  // if we try to columnarize intermediate result which 1) is not truncated and
  // has more than 20000 rows, i.e., rows.entryCount() >= 20000, then
  // we trigger parallel columnarize conversion for SELECT query
  // so, the purpose of this test is to check
  // whether the large columnar conversion is done correctly

  // load 50M rows - single-frag
  QR::get()->runDDLStatement("DROP TABLE IF EXISTS t_large;");
  QR::get()->runDDLStatement(
      "CREATE TABLE t_large (x int not null, y int not null, z int not null) with "
      "(fragment_size = 100000000);");
  std::string import_large_t{
      "COPY t_large FROM "
      "'../../Tests/Import/datafiles/interrupt_table_very_large.parquet' WITH "
      "(header='false', source_type='parquet_file')"};
  QR::get()->runDDLStatement(import_large_t);

  // load 50M rows - two frags (use default frag size)
  QR::get()->runDDLStatement("DROP TABLE IF EXISTS t_large_multi_frag;");
  QR::get()->runDDLStatement(
      "CREATE TABLE t_large_multi_frag (x int not null, y int not null, z int not "
      "null);");
  std::string import_large_t_multi_frag{
      "COPY t_large_multi_frag FROM "
      "'../../Tests/Import/datafiles/interrupt_table_very_large.parquet' WITH "
      "(header='false', source_type='parquet_file')"};
  QR::get()->runDDLStatement(import_large_t_multi_frag);

  QR::get()->runDDLStatement("DROP TABLE IF EXISTS t_small;");
  QR::get()->runDDLStatement(
      "CREATE TABLE t_small (x int not null, y int not null, z int not null);");
  QR::get()->runSQL(
      "INSERT INTO t_small VALUES(1, 1, 1);", ExecutorDeviceType::CPU, false);
  int64_t answer = 9999999;

  for (auto dt : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    SKIP_NO_GPU();

    // single-frag test
    std::shared_ptr<ResultSet> res1 = QR::get()->runSQL(
        "SELECT COUNT(1) FROM (SELECT x FROM t_large WHERE x < 2) t, t_small r where t.x "
        "= r.x",
        dt,
        false);
    EXPECT_EQ(1, (int64_t)res1.get()->rowCount());
    const auto crt_row1 = res1.get()->getNextRow(false, false);
    EXPECT_EQ(answer, v<int64_t>(crt_row1[0]));

    // multi-frag test
    std::shared_ptr<ResultSet> res2 = QR::get()->runSQL(
        "SELECT COUNT(1) FROM (SELECT x FROM t_large_multi_frag WHERE x < 2) t, t_small "
        "r where t.x = r.x",
        dt,
        false);
    EXPECT_EQ(1, (int64_t)res2.get()->rowCount());
    const auto crt_row2 = res2.get()->getNextRow(false, false);
    EXPECT_EQ(answer, v<int64_t>(crt_row1[0]));
  }
}

TEST(Util, ReinterpretBits) {
  uint64_t const u64 = 0x0123456789abcdef;
  uint32_t const u32 = 0x89abcdef;
  uint16_t const u16 = 0xcdef;
  uint8_t const u8 = 0xef;
  // downcast
  EXPECT_EQ(u64, shared::reinterpret_bits<uint64_t>(u64));
  EXPECT_EQ(u32, shared::reinterpret_bits<uint32_t>(u64));
  EXPECT_EQ(u16, shared::reinterpret_bits<uint16_t>(u64));
  EXPECT_EQ(u8, shared::reinterpret_bits<uint8_t>(u64));
  // upcast
  EXPECT_EQ(static_cast<uint64_t>(u8), shared::reinterpret_bits<uint64_t>(u8));
  EXPECT_EQ(static_cast<uint64_t>(u16), shared::reinterpret_bits<uint64_t>(u16));
  EXPECT_EQ(static_cast<uint64_t>(u32), shared::reinterpret_bits<uint64_t>(u32));
  EXPECT_EQ(static_cast<uint64_t>(u64), shared::reinterpret_bits<uint64_t>(u64));
  // floats
  EXPECT_EQ(int64_t(1) << 23, (shared::reinterpret_bits<int64_t, float>(FLT_MIN)));
  EXPECT_EQ(int32_t(1) << 23, (shared::reinterpret_bits<int32_t, float>(FLT_MIN)));
  EXPECT_EQ(int64_t(1) << 52, (shared::reinterpret_bits<int64_t, double>(DBL_MIN)));
  EXPECT_EQ(FLT_MIN, shared::reinterpret_bits<float>(int64_t(1) << 23));
  EXPECT_EQ(FLT_MIN, shared::reinterpret_bits<float>(int32_t(1) << 23));
  EXPECT_EQ(DBL_MIN, shared::reinterpret_bits<double>(int64_t(1) << 52));
}

TEST(Util, PairToDouble) {
  const int64_t null_float = shared::reinterpret_bits<int64_t, float>(NULL_FLOAT);
  const int64_t null_double = shared::reinterpret_bits<int64_t, double>(NULL_DOUBLE);
  EXPECT_EQ(int64_t(1) << 23, null_float);
  EXPECT_EQ(int64_t(1) << 52, null_double);
  // Test all 8 combinations of (kFloat,kDouble)x(bool)x(bool).
  // If the denominator is 0, then the return value should always be NULL_DOUBLE.
  EXPECT_EQ(NULL_DOUBLE, pair_to_double({-4, 0}, SQLTypeInfo(kFLOAT, false), false));
  EXPECT_EQ(NULL_DOUBLE, pair_to_double({-3, 0}, SQLTypeInfo(kFLOAT, false), true));
  EXPECT_EQ(NULL_DOUBLE, pair_to_double({-2, 0}, SQLTypeInfo(kFLOAT, true), false));
  EXPECT_EQ(NULL_DOUBLE, pair_to_double({-1, 0}, SQLTypeInfo(kFLOAT, true), true));
  EXPECT_EQ(NULL_DOUBLE, pair_to_double({0, 0}, SQLTypeInfo(kDOUBLE, false), false));
  EXPECT_EQ(NULL_DOUBLE, pair_to_double({1, 0}, SQLTypeInfo(kDOUBLE, false), true));
  EXPECT_EQ(NULL_DOUBLE, pair_to_double({2, 0}, SQLTypeInfo(kDOUBLE, true), false));
  EXPECT_EQ(NULL_DOUBLE, pair_to_double({3, 0}, SQLTypeInfo(kDOUBLE, true), true));
  // Test all 16 combinations of (null_float,null_double)x(kFloat,kDouble)x(bool)x(bool).
  // All should be non-null.
  EXPECT_EQ(shared::reinterpret_bits<double>(null_float) / 2,
            pair_to_double({null_float, 2}, SQLTypeInfo(kFLOAT, false), false));
  EXPECT_EQ(shared::reinterpret_bits<float>(null_float) / 2,
            pair_to_double({null_float, 2}, SQLTypeInfo(kFLOAT, false), true));
  EXPECT_EQ(shared::reinterpret_bits<double>(null_float) / 2,
            pair_to_double({null_float, 2}, SQLTypeInfo(kFLOAT, true), false));
  EXPECT_EQ(shared::reinterpret_bits<float>(null_float) / 2,
            pair_to_double({null_float, 2}, SQLTypeInfo(kFLOAT, true), true));
  EXPECT_EQ(shared::reinterpret_bits<double>(null_float) / 2,
            pair_to_double({null_float, 2}, SQLTypeInfo(kDOUBLE, false), false));
  EXPECT_EQ(shared::reinterpret_bits<double>(null_float) / 2,
            pair_to_double({null_float, 2}, SQLTypeInfo(kDOUBLE, false), true));
  EXPECT_EQ(shared::reinterpret_bits<double>(null_float) / 2,
            pair_to_double({null_float, 2}, SQLTypeInfo(kDOUBLE, true), false));
  EXPECT_EQ(shared::reinterpret_bits<double>(null_float) / 2,
            pair_to_double({null_float, 2}, SQLTypeInfo(kDOUBLE, true), true));
  EXPECT_EQ(NULL_DOUBLE / 2,
            pair_to_double({null_double, 2}, SQLTypeInfo(kFLOAT, false), false));
  EXPECT_EQ(0.0 / 2, pair_to_double({null_double, 2}, SQLTypeInfo(kFLOAT, false), true));
  EXPECT_EQ(NULL_DOUBLE / 2,
            pair_to_double({null_double, 2}, SQLTypeInfo(kFLOAT, true), false));
  EXPECT_EQ(0.0 / 2, pair_to_double({null_double, 2}, SQLTypeInfo(kFLOAT, true), true));
  EXPECT_EQ(NULL_DOUBLE / 2,
            pair_to_double({null_double, 2}, SQLTypeInfo(kDOUBLE, false), false));
  EXPECT_EQ(NULL_DOUBLE / 2,
            pair_to_double({null_double, 2}, SQLTypeInfo(kDOUBLE, false), true));
  EXPECT_EQ(NULL_DOUBLE / 2,
            pair_to_double({null_double, 2}, SQLTypeInfo(kDOUBLE, true), false));
  EXPECT_EQ(NULL_DOUBLE / 2,
            pair_to_double({null_double, 2}, SQLTypeInfo(kDOUBLE, true), true));
  // Misc
  EXPECT_EQ(0.5,
            pair_to_double({shared::reinterpret_bits<int64_t, float>(1.0), 2},
                           SQLTypeInfo(kFLOAT, false),
                           true));
  EXPECT_EQ(-0.5,
            pair_to_double({shared::reinterpret_bits<int64_t, double>(-1.0), 2},
                           SQLTypeInfo(kDOUBLE, false),
                           true));
  EXPECT_EQ(2.5, pair_to_double({1000, 4}, SQLTypeInfo(kDECIMAL, 19, 2), true));
}

namespace {

void check_physical_sort_sql(const ExecutorDeviceType dt) {
  auto qr = QR::get();
  ScopeGuard restore = [retry = g_allow_cpu_retry,
                        step = g_allow_query_step_cpu_retry,
                        columnar = g_enable_columnar_output,
                        pipeline = g_enable_result_reduction_pipeline] {
    g_allow_cpu_retry = retry;
    g_allow_query_step_cpu_retry = step;
    g_enable_columnar_output = columnar;
    g_enable_result_reduction_pipeline = pipeline;
  };
  g_allow_cpu_retry = g_allow_query_step_cpu_retry = false;
  g_enable_columnar_output = false;
  g_enable_result_reduction_pipeline = false;
  const auto drop = [&] { qr->runDDLStatement("DROP TABLE IF EXISTS physical_sort;"); };
  drop();
  qr->runDDLStatement(
      "CREATE TABLE physical_sort(a INT,b BIGINT,x INT,y INT,"
      "str_none TEXT ENCODING NONE,f FLOAT);");
  ScopeGuard cleanup = drop;
  qr->runSQL(
      "INSERT INTO physical_sort VALUES (1,0,3,8,'red',-2.5),"
      "(1,0,7,10,'red',1.25),(1,9000000000,10,6,'blue',-0.5),"
      "(2,0,2,20,'green',NULL),(2,9000000000,6,4,'gold',3.5),"
      "(3,0,4,12,'pink',-4),(3,9000000000,1,9,'gray',0);",
      ExecutorDeviceType::CPU);

  const auto projection = qr->runSQL(
      "SELECT /*+ columnar_output */ str_none,f FROM physical_sort "
      "ORDER BY f LIMIT 5;",
      dt);
  // The top-sort projection declines columnar output even when requested.
  EXPECT_FALSE(projection->didOutputColumnar());
  EXPECT_EQ(dt, projection->getDeviceType());
  ASSERT_EQ(5u, projection->rowCount());
  const std::vector<std::pair<std::string, float>> floats{
      {"pink", -4}, {"red", -2.5}, {"blue", -0.5}, {"gray", 0}, {"red", 1.25}};
  for (const auto& [label, f] : floats) {
    auto row = projection->getNextRow(true, true);
    ASSERT_EQ(2u, row.size());
    EXPECT_EQ(label, boost::get<std::string>(v<NullableString>(row[0])));
    EXPECT_EQ(f, v<float>(row[1]));
  }

  const auto baseline = qr->runSQL(
      "SELECT AVG(x),SUM(y) AS s FROM physical_sort "
      "GROUP BY a,b ORDER BY s DESC LIMIT 5;",
      dt);
  const auto& desc = baseline->getQueryMemDesc();
  EXPECT_EQ(dt, baseline->getDeviceType());
  ASSERT_EQ(2u, baseline->getTargetInfos().size());
  ASSERT_EQ(kAVG, baseline->getTargetInfos()[0].agg_kind);
  ASSERT_EQ(kSUM, baseline->getTargetInfos()[1].agg_kind);
  ASSERT_EQ(QueryDescriptionType::GroupByBaselineHash, desc.getQueryDescriptionType());
  EXPECT_FALSE(desc.didOutputColumnar());
  EXPECT_FALSE(desc.hasKeylessHash());
  EXPECT_FALSE(desc.sortOnGpu());
  const auto& slots = desc.getColSlotContext();
  ASSERT_EQ(2u, slots.getSlotsForCol(0).size());
  ASSERT_EQ(1u, slots.getSlotsForCol(1).size());
  EXPECT_EQ(2u, desc.getSlotIndexForSingleSlotCol(1));
  ASSERT_EQ(5u, baseline->rowCount());
  const std::vector<std::pair<double, int64_t>> aggregates{
      {2, 20}, {5, 18}, {4, 12}, {1, 9}, {10, 6}};
  for (const auto& [avg, sum] : aggregates) {
    auto row = baseline->getNextRow(true, true);
    ASSERT_EQ(2u, row.size());
    EXPECT_EQ(avg, v<double>(row[0]));
    EXPECT_EQ(sum, v<int64_t>(row[1]));
  }

  const auto sample = qr->runSQL(
      "SELECT SAMPLE(str_none),a,MIN(x) FROM physical_sort "
      "GROUP BY a,b;",
      dt);
  using Group = std::tuple<std::string, int64_t, int64_t>;
  EXPECT_EQ(dt, sample->getDeviceType());
  const std::set<Group> groups{{"red", 1, 3},
                               {"blue", 1, 10},
                               {"green", 2, 2},
                               {"gold", 2, 6},
                               {"pink", 3, 4},
                               {"gray", 3, 1}};
  ASSERT_EQ(groups.size(), sample->rowCount());
  std::set<Group> actual;
  for (size_t i = 0; i < groups.size(); ++i) {
    auto row = sample->getNextRow(true, true);
    ASSERT_EQ(3u, row.size());
    actual.emplace(boost::get<std::string>(v<NullableString>(row[0])),
                   v<int64_t>(row[1]),
                   v<int64_t>(row[2]));
  }
  EXPECT_EQ(groups, actual);
}

}  // namespace

TEST(PhysicalSortSlots, CpuSql) {
  check_physical_sort_sql(ExecutorDeviceType::CPU);
}

TEST(PhysicalSortSlots, GpuSql) {
  if (skip_tests(ExecutorDeviceType::GPU)) {
    GTEST_SKIP() << "Requires a GPU";
  }
  check_physical_sort_sql(ExecutorDeviceType::GPU);
}

TEST(WideDecimalResult, ScalarColumnBuffersUseTheFollowingPhysicalSlot) {
  const auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  const SQLTypeInfo raw(kDECIMAL, 38, 2, false), integer(kBIGINT, true);
  const TargetInfo count{true, kCOUNT, integer, SQLTypeInfo(kNULLT), false, false};
  ScopeGuard restore = [before = g_enable_direct_columnarization] {
    g_enable_direct_columnarization = before;
  };
  g_enable_direct_columnarization = true;
  for (const auto layout : {WideDecimalLayout::Min256,
                            WideDecimalLayout::Max256,
                            WideDecimalLayout::Sum256}) {
    const auto op = layout == WideDecimalLayout::Min256   ? kMIN
                    : layout == WideDecimalLayout::Max256 ? kMAX
                                                          : kSUM;
    TargetInfo extreme{true, op, raw, raw, true, false, false, layout};
    QueryMemoryDescriptor desc(
        QueryDescriptionType::GroupByPerfectHash, 0, 1, false, {8});
    desc.addColSlotInfo({{8, 8}, {8, 8}, {8, 8}, {8, 8}, {8, 8}});
    desc.addColSlotInfo({{8, 8}});
    desc.setEntryCount(2);
    ResultSet rows({extreme, count}, ExecutorDeviceType::CPU, desc, owner, 0, 0);
    auto* buffer = rows.allocateStorage()->getUnderlyingBuffer();
    for (int64_t i = 0; i < 2; ++i) {
      auto* row = buffer + i * desc.getRowSize();
      write_int(row, i, 8);
      const std::array<int64_t, 6> words{i, 1, 0, 0, 1, 17 + 12 * i};
      for (size_t slot = 0; slot < words.size(); ++slot) {
        write_int(row + desc.getColOffInBytes(slot), words[slot], 8);
      }
    }
    EXPECT_EQ((std::vector<bool>{false, true}),
              std::get<0>(rows.getSingleSlotTargetBitmap()));
    EXPECT_EQ((std::vector<size_t>{0, 5}), rows.getSlotIndicesForTargetIndices());
    const auto project = [&] {
      return rows.projectWideDecimal({{0, std::nullopt}, {1, std::nullopt}},
                                     {{"extreme", raw}, {"n", integer}},
                                     executor.get(),
                                     true);
    };
    auto result = project();
    ASSERT_EQ(WideDecimalLayout::Value128,
              result->getTargetInfos().at(0).wide_decimal_layout);
    EXPECT_FALSE(result->isZeroCopyColumnarConversionPossible(0));
    ASSERT_TRUE(result->isZeroCopyColumnarConversionPossible(1));
    EXPECT_EQ((std::vector<size_t>{0, 3}), result->getSlotIndicesForTargetIndices());
    const auto* ordinary = result->getColumnarBuffer(1);
    std::array<int64_t, 2> values;
    std::memcpy(values.data(), ordinary, sizeof(values));
    EXPECT_EQ((std::array<int64_t, 2>{17, 29}), values);
    ColumnarResults selected(owner,
                             *result,
                             2,
                             {raw, integer},
                             Executor::UNITARY_EXECUTOR_ID,
                             0,
                             false,
                             ColumnarResults::RowOrderMode::Unordered,
                             1);
    EXPECT_EQ(ordinary, selected.getColumnBuffers().at(1));
    EXPECT_THROW(ColumnarResults(
                     owner, *result, 2, {raw, integer}, Executor::UNITARY_EXECUTOR_ID, 0),
                 std::invalid_argument);
    auto tail = project();
    result->append(*tail);
    EXPECT_FALSE(result->isZeroCopyColumnarConversionPossible(1));
    std::array<int64_t, 4> copied;
    result->copyColumnIntoBuffer(
        1, reinterpret_cast<int8_t*>(copied.data()), sizeof(copied));
    EXPECT_EQ((std::array<int64_t, 4>{17, 29, 17, 29}), copied);
  }
}

TEST(WideDecimalResult, AverageUsesCountAndMaterializesDouble) {
  const auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  const SQLTypeInfo real(kDOUBLE, false), integer(kBIGINT, true);
  const TargetInfo avg{true,
                       kAVG,
                       real,
                       SQLTypeInfo(kDECIMAL, 38, 1, false),
                       true,
                       false,
                       false,
                       WideDecimalLayout::Avg256,
                       1};
  const TargetInfo id{false, kCOUNT, integer, SQLTypeInfo(kNULLT), false, false};
  // Numerator (4 limbs), count, adjacent target. The fourth numerator is 10*2^128.
  const uint64_t data[][6] = {
      {60, 0, 0, 0, 3, 10},
      {40, 0, 0, 0, 2, 20},
      {UINT64_MAX - 49, UINT64_MAX, UINT64_MAX, UINT64_MAX, 2, 30},
      {0, 0, 10, 0, 4, 40},
      {0, 0, 0, 0, 0, 50},
      {0, 5, 0, 0, UINT64_C(1) << 63, 60}};
  const std::array<double, 6> expected{2.0, 2.0, -2.5, 0x1p126, NULL_DOUBLE, 1.0};
  ScopeGuard restore = [saved = g_enable_direct_columnarization] {
    g_enable_direct_columnarization = saved;
  };
  g_enable_direct_columnarization = true;
  for (const bool columnar : {false, true}) {
    SCOPED_TRACE(columnar);
    QueryMemoryDescriptor desc(QueryDescriptionType::Projection, 0, 0, false, {8});
    desc.addColSlotInfo({{8, 8}, {8, 8}, {8, 8}, {8, 8}, {8, 8}});
    desc.addColSlotInfo({{8, 8}});
    desc.setOutputColumnar(columnar);
    desc.setEntryCount(expected.size());
    const auto rows = std::make_shared<ResultSet>(
        std::vector<TargetInfo>{avg, id}, ExecutorDeviceType::CPU, desc, owner, 0, 0);
    auto* buffer = rows->allocateStorage(std::vector<int64_t>(6))->getUnderlyingBuffer();
    for (size_t i = 0; i < expected.size(); ++i) {
      auto* base = buffer + i * (columnar ? sizeof(uint64_t) : desc.getRowSize());
      write_int(base, i, 8);
      for (size_t j = 0; j < 6; ++j) {
        std::memcpy(base + desc.getColOffInBytes(j), &data[i][j], sizeof(uint64_t));
      }
    }
    for (const bool decimal_to_double : {false, true}) {
      rows->moveToBegin();
      for (size_t i = 0; i < expected.size(); ++i) {
        const auto row = rows->getNextRow(false, decimal_to_double);
        ASSERT_EQ(2u, row.size());
        EXPECT_EQ(expected[i], v<double>(row[0]));
        EXPECT_EQ(static_cast<int64_t>(data[i][5]), v<int64_t>(row[1]));
      }
    }
    rows->moveToBegin();
    ArrowResultSetConverter converter(rows,
                                      nullptr,
                                      ExecutorDeviceType::CPU,
                                      0,
                                      {"avg", "id"},
                                      -1,
                                      ArrowTransport::WIRE);
    const auto batch = converter.convertToArrow();
    ASSERT_TRUE(batch->ValidateFull().ok());
    const auto doubles = std::dynamic_pointer_cast<arrow::DoubleArray>(batch->column(0));
    ASSERT_TRUE(doubles);
    ASSERT_EQ(static_cast<int64_t>(expected.size()), doubles->length());
    EXPECT_EQ(1, doubles->null_count());
    for (size_t i = 0; i < expected.size(); ++i) {
      EXPECT_EQ(i == 4, doubles->IsNull(i));
      if (i != 4) {
        EXPECT_EQ(expected[i], doubles->Value(i));
      }
    }
    rows->moveToBegin();
    ColumnarResults columns(
        owner, *rows, 2, {real, integer}, Executor::UNITARY_EXECUTOR_ID, 0);
    std::array<double, 6> values;
    std::memcpy(values.data(), columns.getColumnBuffers().at(0), sizeof(values));
    EXPECT_EQ(expected, values);
    rows->sort(
        {{1, false, true}, {2, true, false}}, 0, ExecutorDeviceType::CPU, executor.get());
    const auto out = rows->projectWideDecimal({{1, std::nullopt}, {0, std::nullopt}},
                                              {{"id", integer}, {"avg", real}},
                                              executor.get(),
                                              !columnar);
    ASSERT_EQ(2u, out->getQueryMemDesc().getSlotCount());
    ASSERT_EQ(WideDecimalLayout::None, out->getTargetInfos()[1].wide_decimal_layout);
    for (const size_t i : {4, 2, 5, 1, 0, 3}) {
      const auto row = out->getNextRow(false, false);
      ASSERT_EQ(2u, row.size());
      EXPECT_EQ(static_cast<int64_t>(data[i][5]), v<int64_t>(row[0]));
      EXPECT_EQ(expected[i], v<double>(row[1]));
    }
    EXPECT_TRUE(out->getNextRow(false, false).empty());
  }
}

TEST(WideDecimalResult, ProjectAverageWithOrdinaryScalarSiblings) {
  const auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  const SQLTypeInfo real(kDOUBLE), integer(kBIGINT), fp(kFLOAT), stamp(kTIMESTAMP);
  const shared::StringDictKey key{-1, 7};
  auto dictionary = std::make_shared<StringDictionary>(key, "", true, false);
  auto* proxy = owner->addStringDict(dictionary, key, dictionary->storageEntryCount());
  const auto string_id = proxy->getOrAddTransient(std::string_view{"west"});
  SQLTypeInfo text(kTEXT);
  text.set_compression(kENCODING_DICT);
  text.set_comp_param(key.dict_id);
  text.setStringDictKey(key);
  text.set_size(4);
  const TargetInfo wide{true,
                        kAVG,
                        real,
                        SQLTypeInfo(kDECIMAL, 38, 0),
                        true,
                        false,
                        false,
                        WideDecimalLayout::Avg256,
                        0};
  const TargetInfo narrow{true, kAVG, integer, integer, true, false};
  const auto plain = [](const SQLTypeInfo& ti) {
    return TargetInfo{false, kCOUNT, ti, SQLTypeInfo(kNULLT), false, false};
  };
  QueryMemoryDescriptor desc(QueryDescriptionType::Projection, 0, 0, false, {8});
  desc.addColSlotInfo({{8, 8}, {8, 8}, {8, 8}, {8, 8}, {8, 8}});
  desc.addColSlotInfo({{8, 8}, {8, 8}});
  desc.addColSlotInfo({{4, 8}});
  desc.addColSlotInfo({{4, 8}});
  desc.addColSlotInfo({{8, 8}});
  desc.setEntryCount(1);
  ResultSet rows({wide, narrow, plain(fp), plain(text), plain(stamp)},
                 ExecutorDeviceType::CPU,
                 desc,
                 owner,
                 0,
                 0);
  auto* buffer = rows.allocateStorage(std::vector<int64_t>(10))->getUnderlyingBuffer();
  write_int(buffer, 0, 8);
  const double fp_value = -1.25;
  const std::array<int64_t, 10> words{
      5, 0, 0, 0, 2, 9, 2, shared::bit_cast<int64_t>(fp_value), string_id, 1700000000};
  for (size_t i = 0; i < words.size(); ++i) {
    write_int(buffer + desc.getColOffInBytes(i), words[i], 8);
  }
  for (bool columnar : {false, true}) {
    const auto out = rows.projectWideDecimal(
        {{0, std::nullopt},
         {1, std::nullopt},
         {2, std::nullopt},
         {3, std::nullopt},
         {4, std::nullopt}},
        {{"wide", real}, {"narrow", real}, {"fp", fp}, {"key", text}, {"ts", stamp}},
        executor.get(),
        columnar);
    ASSERT_EQ(5u, out->getQueryMemDesc().getSlotCount());
    const auto row = out->getNextRow(true, false);
    ASSERT_EQ(5u, row.size());
    EXPECT_EQ(2.5, v<double>(row[0]));
    EXPECT_EQ(4.5, v<double>(row[1]));
    EXPECT_EQ(-1.25f, v<float>(row[2]));
    EXPECT_EQ("west", boost::get<std::string>(v<NullableString>(row[3])));
    EXPECT_EQ(INT64_C(1700000000), v<int64_t>(row[4]));
  }
}

TEST(WideDecimalResult, SortEmptyOrdinaryAverageAfterWideAverage) {
  const auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  const SQLTypeInfo required(kBIGINT, true);
  const TargetInfo wide{true,
                        kAVG,
                        SQLTypeInfo(kDOUBLE),
                        SQLTypeInfo(kDECIMAL, 38, 0),
                        true,
                        false,
                        false,
                        WideDecimalLayout::Avg256,
                        0};
  const TargetInfo ordinary{true, kAVG, required, required, false, false};
  const auto one_average = [&](const TargetInfo& target,
                               const std::vector<int64_t>& words) {
    QueryMemoryDescriptor desc(QueryDescriptionType::Projection, 0, 0, false, {8});
    desc.addColSlotInfo(std::vector<std::tuple<int8_t, int8_t>>(words.size(), {8, 8}));
    desc.setEntryCount(1);
    auto r = std::make_shared<ResultSet>(
        std::vector<TargetInfo>{target}, ExecutorDeviceType::CPU, desc, owner, 0, 0);
    auto* row =
        r->allocateStorage(std::vector<int64_t>(words.size()))->getUnderlyingBuffer();
    write_int(row, 0, 8);
    for (size_t i = 0; i < words.size(); ++i) {
      write_int(row + desc.getColOffInBytes(i), words[i], 8);
    }
    return r;
  };
  auto rows = one_average(wide, {9, 0, 0, 0, 3});
  auto empty = one_average(ordinary, {0, 0});
  rows->append(*empty);
  rows->sort({{1, false, false}}, 0, ExecutorDeviceType::CPU, executor.get());
  const auto first = rows->getNextRow(false, false);
  const auto second = rows->getNextRow(false, false);
  ASSERT_EQ(1u, first.size());
  ASSERT_EQ(1u, second.size());
  EXPECT_EQ(3.0, v<double>(first.front()));
  EXPECT_EQ(NULL_DOUBLE, v<double>(second.front()));
}

TEST(WideDecimalResult, ProjectCompletedSparseBinsInBothLayouts) {
  const auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  const SQLTypeInfo raw(kDECIMAL, 38, 30, false), cents(kDECIMAL, 18, 2, false),
      tenths(kDECIMAL, 30, 1, false), integer(kINT, true);
  TargetInfo sum{true, kSUM, raw, raw, true, false};
  sum.wide_decimal_layout = WideDecimalLayout::Sum256;
  sum.wide_decimal_source_scale = 30;
  const TargetInfo count{true, kCOUNT, integer, SQLTypeInfo(kNULLT), false, false};
  const wide_decimal_project::Plan plan{{0, cents}, {1, std::nullopt}, {0, tenths}};
  const std::vector<TargetMetaInfo> meta{
      {"cents", cents}, {"n", integer}, {"tenths", tenths}};
  // 10^42 as four little-endian limbs, followed by seen and an ordinary count.
  const uint64_t data[][6] = {
      {11806718586779598848ULL, 13574535716559052564ULL, 2938, 0, 1, 7},
      {0, 0, 0, 0, 0, 0},
      {0, 0, 0, 0, 0, 11}};
  for (const bool input_columnar : {false, true}) {
    QueryMemoryDescriptor desc(
        QueryDescriptionType::GroupByPerfectHash, 0, 2, false, {8});
    desc.addColSlotInfo({{8, 8}, {8, 8}, {8, 8}, {8, 8}, {8, 8}});
    desc.addColSlotInfo({{4, 8}});
    desc.setEntryCount(3);
    desc.setOutputColumnar(input_columnar);
    ResultSet rows({sum, count}, ExecutorDeviceType::CPU, desc, owner, 0, 0);
    auto* buffer = rows.allocateStorage()->getUnderlyingBuffer();
    for (size_t i = 0; i < 3; ++i) {
      auto* base = input_columnar ? buffer : buffer + i * desc.getRowSize();
      write_int(base + (input_columnar ? i * 8 : 0),
                i == 1 ? EMPTY_KEY_64 : static_cast<int64_t>(i),
                8);
      for (size_t j = 0; j < 6; ++j) {
        std::memcpy(base + desc.getColOffInBytes(j) + (input_columnar ? i * 8 : 0),
                    &data[i][j],
                    8);
      }
    }
    for (const bool output_columnar : {false, true}) {
      SCOPED_TRACE(::testing::Message() << input_columnar << " -> " << output_columnar);
      const auto r = rows.projectWideDecimal(plan, meta, executor.get(), output_columnar);
      EXPECT_EQ(output_columnar, r->didOutputColumnar());
      ASSERT_EQ(size_t(2), r->rowCount());
      for (int i = 0; i < 2; ++i) {
        const auto row = r->getNextRow(false, false);
        ASSERT_EQ(size_t(3), row.size());
        EXPECT_EQ(i ? inline_int_null_val(cents) : INT64_C(100000000000000),
                  v<int64_t>(row[0]));
        EXPECT_EQ(i ? 11 : 7, v<int64_t>(row[1]));
        const auto& t = boost::get<result_set::FinalizedDecimalTarget>(row[2]);
        EXPECT_EQ(1, t.scale);
        ASSERT_EQ(i == 0, t.coefficient.has_value());
        if (!i) {
          EXPECT_EQ(UINT64_C(10000000000000), t.coefficient->words[0]);
          EXPECT_EQ(UINT64_C(0), t.coefficient->words[1]);
        }
      }
      EXPECT_TRUE(r->getNextRow(false, false).empty());
    }
  }
}

TEST(WideDecimalResult, NarrowNumericColumnarArrow) {
  ScopeGuard restore = [direct = g_enable_direct_columnarization] {
    g_enable_direct_columnarization = direct;
  };
  g_enable_direct_columnarization = true;
  const SQLTypeInfo numeric(kNUMERIC, 18, 2, false), decimal(kDECIMAL, 18, 3, false);
  const SQLTypeInfo integer(kBIGINT, true);
  const std::vector<TargetInfo> targets{
      {false, kMIN, numeric, SQLTypeInfo(kNULLT), false, false},
      {false, kMIN, integer, SQLTypeInfo(kNULLT), false, false},
      {false, kMIN, decimal, SQLTypeInfo(kNULLT), false, false}};
  QueryMemoryDescriptor desc(QueryDescriptionType::Projection, 0, 0, false, {8});
  for (size_t col = 0; col < targets.size(); ++col) {
    desc.addColSlotInfo({{8, 8}});
  }
  desc.setOutputColumnar(true);
  desc.setEntryCount(3);
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  auto rows =
      std::make_shared<ResultSet>(targets, ExecutorDeviceType::CPU, desc, owner, 0, 0);
  auto* buf = rows->allocateStorage()->getUnderlyingBuffer();
  const int64_t values[][3] = {
      {-125, 17, 2000}, {NULL_BIGINT, 19, -1}, {0, 23, NULL_BIGINT}};
  for (size_t r = 0; r < 3; ++r) {
    write_int(buf + r * 8, r, 8);
    for (size_t c = 0; c < 3; ++c) {
      write_int(buf + desc.getColOffInBytes(c) + r * 8, values[r][c], 8);
    }
  }
  ASSERT_TRUE(rows->isDirectColumnarConversionPossible());
  ArrowResultSetConverter converter(rows,
                                    nullptr,
                                    ExecutorDeviceType::CPU,
                                    0,
                                    {"n", "id", "d"},
                                    -1,
                                    ArrowTransport::WIRE);
  const auto batch = converter.convertToArrow();
  ASSERT_TRUE(batch->ValidateFull().ok());
  ASSERT_EQ(3, batch->num_rows());
  const auto n = std::dynamic_pointer_cast<arrow::Decimal128Array>(batch->column(0));
  const auto id = std::dynamic_pointer_cast<arrow::Int64Array>(batch->column(1));
  const auto d = std::dynamic_pointer_cast<arrow::Decimal128Array>(batch->column(2));
  ASSERT_TRUE(n && id && d);
  EXPECT_EQ("-1.25", n->FormatValue(0));
  EXPECT_TRUE(n->IsNull(1));
  EXPECT_EQ("0.00", n->FormatValue(2));
  EXPECT_EQ("2.000", d->FormatValue(0));
  EXPECT_EQ("-0.001", d->FormatValue(1));
  EXPECT_TRUE(d->IsNull(2));
  for (size_t i = 0; i < 3; ++i) {
    EXPECT_EQ(values[i][1], id->Value(i));
  }
}

TEST(WideDecimalResult, ExactAndLegacyIteration) {
  const SQLTypeInfo integer(kDECIMAL, 38, 0, false);
  const SQLTypeInfo fraction(kDECIMAL, 38, 38, false);
  const SQLTypeInfo narrow(kDECIMAL, 18, 5, true);
  TargetInfo product{false, kMIN, integer, SQLTypeInfo(kNULLT), false, false};
  product.wide_decimal_layout = WideDecimalLayout::Value128;
  TargetInfo sum{true, kSUM, fraction, fraction, true, false};
  sum.wide_decimal_layout = WideDecimalLayout::Sum256;
  sum.wide_decimal_source_scale = 39;
  const TargetInfo legacy{false, kMIN, narrow, SQLTypeInfo(kNULLT), false, false};
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  wide_decimal::Int256 cancelled{{0, 0, 1, 0}};
  ASSERT_TRUE(wide_decimal::add(cancelled, {{10, 0, UINT64_MAX, UINT64_MAX}}));
  for (bool columnar : {false, true}) {
    SCOPED_TRACE(columnar);
    QueryMemoryDescriptor desc(QueryDescriptionType::Projection, 0, 0, false, {8});
    desc.addColSlotInfo({{8, 8}, {8, 8}, {8, 8}});
    desc.addColSlotInfo({{8, 8}, {8, 8}, {8, 8}, {8, 8}, {8, 8}});
    desc.addColSlotInfo({{8, 8}});
    desc.setOutputColumnar(columnar);
    desc.setEntryCount(4);
    const auto result =
        std::make_shared<ResultSet>(std::vector<TargetInfo>{product, sum, legacy},
                                    ExecutorDeviceType::CPU,
                                    desc,
                                    owner,
                                    0,
                                    0);
    auto& rows = *result;
    auto* buffer =
        rows.allocateStorage(std::vector<int64_t>(9, 0))->getUnderlyingBuffer();
    const uint64_t data[][9] = {{0, 1, 1, 0, 0, 1, 0, 1, 125000},
                                {1,
                                 1,
                                 1,
                                 cancelled.words[0],
                                 cancelled.words[1],
                                 cancelled.words[2],
                                 cancelled.words[3],
                                 1,
                                 125000},
                                {UINT64_MAX,
                                 UINT64_MAX - 1,
                                 1,
                                 UINT64_MAX - 14,
                                 UINT64_MAX,
                                 UINT64_MAX,
                                 UINT64_MAX,
                                 1,
                                 125000},
                                {123, 0, 0, 456, 0, 0, 0, 0, 125000}};
    for (size_t i = 0; i < 4; ++i) {
      auto* key = buffer + i * (columnar ? 8 : desc.getRowSize());
      write_int(key, i, 8);
      for (size_t j = 0; j < 9; ++j) {
        auto* slot = (columnar ? buffer + i * 8 : key) + desc.getColOffInBytes(j);
        std::memcpy(slot, &data[i][j], sizeof(uint64_t));
      }
    }
    // Independent expected limbs of round(2^128 / 10), 1, and -2.
    const uint64_t lows[] = {11068046444225730970ULL, 1, UINT64_MAX - 1};
    const uint64_t highs[] = {1844674407370955161ULL, 0, UINT64_MAX};
    for (size_t i = 0; i < 4; ++i) {
      const auto row = rows.getNextRow(false, false);
      ASSERT_EQ(3u, row.size());
      const auto& p = boost::get<result_set::FinalizedDecimalTarget>(row[0]);
      const auto& s = boost::get<result_set::FinalizedDecimalTarget>(row[1]);
      EXPECT_EQ(0, p.scale);
      EXPECT_EQ(38, s.scale);
      ASSERT_EQ(i != 3, p.coefficient.has_value());
      ASSERT_EQ(i != 3, s.coefficient.has_value());
      if (i != 3) {
        EXPECT_EQ(data[i][0], p.coefficient->words[0]);
        EXPECT_EQ(data[i][1], p.coefficient->words[1]);
        EXPECT_EQ(lows[i], s.coefficient->words[0]);
        EXPECT_EQ(highs[i], s.coefficient->words[1]);
      }
      EXPECT_EQ(int64_t{125000}, v<int64_t>(row[2]));
    }
    EXPECT_TRUE(rows.getNextRow(false, false).empty());
    rows.moveToBegin();
    const double p_values[] = {0x1p64, 0x1p64, -0x1p64, NULL_DOUBLE};
    const double s_values[] = {
        0.34028236692093846346337460743176821146, 1e-38, -2e-38, NULL_DOUBLE};
    for (size_t i = 0; i < 4; ++i) {
      const auto row = rows.getNextRow(false, true);
      ASSERT_EQ(3u, row.size());
      EXPECT_EQ(p_values[i], v<double>(row[0]));
      EXPECT_EQ(s_values[i], v<double>(row[1]));
      EXPECT_EQ(1.25, v<double>(row[2]));
    }
    EXPECT_TRUE(rows.getNextRow(false, true).empty());
    ArrowResultSetConverter converter(result,
                                      nullptr,
                                      ExecutorDeviceType::CPU,
                                      0,
                                      {"product", "total", "legacy"},
                                      -1,
                                      ArrowTransport::WIRE);
    const auto batch = converter.convertToArrow();
    ASSERT_TRUE(batch->ValidateFull().ok());
    ASSERT_EQ(3, batch->num_columns());
    ASSERT_EQ(4, batch->num_rows());
    for (int col = 0; col < 3; ++col) {
      const auto array =
          std::dynamic_pointer_cast<arrow::Decimal128Array>(batch->column(col));
      ASSERT_TRUE(array);
      EXPECT_EQ(col == 2 ? 0 : 1, array->null_count());
      for (size_t i = 0; i < 4; ++i) {
        const auto value = result_set::readArrowDecimal(*array, i);
        EXPECT_EQ(col == 0 ? 0 : (col == 1 ? 38 : 5), value.scale);
        ASSERT_EQ(col == 2 || i != 3, value.coefficient.has_value());
        if (value.coefficient) {
          EXPECT_EQ(col == 2 ? 125000 : (col == 0 ? data[i][0] : lows[i]),
                    value.coefficient->words[0]);
          EXPECT_EQ(col == 2 ? 0 : (col == 0 ? data[i][1] : highs[i]),
                    value.coefficient->words[1]);
        }
      }
    }
    ArrowResultSet loopback(result);
    const auto exact = loopback.getNextRow(false, false);
    ASSERT_EQ(3u, exact.size());
    const auto& coefficient =
        boost::get<result_set::FinalizedDecimalTarget>(exact[0]).coefficient;
    ASSERT_TRUE(coefficient);
    EXPECT_EQ(0u, coefficient->words[0]);
    EXPECT_EQ(1u, coefficient->words[1]);
    EXPECT_EQ(int64_t{125000}, v<int64_t>(exact[2]));
    const auto second = loopback.getNextRow(false, true);
    ASSERT_EQ(3u, second.size());
    EXPECT_EQ(0x1p64, v<double>(second[0]));
    EXPECT_EQ(1e-38, v<double>(second[1]));
    EXPECT_EQ(1.25, v<double>(second[2]));
    const auto nulls = *loopback.rowIterator(3, false, false);
    ASSERT_EQ(3u, nulls.size());
    EXPECT_FALSE(boost::get<result_set::FinalizedDecimalTarget>(nulls[0]).coefficient);
    EXPECT_EQ(NULL_DOUBLE, v<double>(loopback.getRowAt(3, true)[1]));
  }
}

TEST(WideDecimalResult, SortFinalizedCoefficientsAndFollowingKey) {
  const auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  ScopeGuard restore = [saved = g_enable_result_reduction_pipeline] {
    g_enable_result_reduction_pipeline = saved;
  };
  const SQLTypeInfo decimal(kDECIMAL, 38, 0, false);
  const TargetInfo id{
      false, kMIN, SQLTypeInfo(kBIGINT), SQLTypeInfo(kNULLT), false, false};
  struct OrderCase {
    std::list<Analyzer::OrderEntry> order;
    size_t limit;
    std::vector<int64_t> ids;
    bool unordered_tie{false};
  };
  const std::vector<OrderCase> cases{
      {{{1, true, false}}, 0, {10, 20, 40, 30, 50}, true},
      {{{1, false, true}, {2, true, false}}, 0, {50, 30, 40, 20, 10}},
      {{{1, true, false}, {2, true, false}}, 3, {20, 10, 40}},
      {{{2, false, false}}, 0, {10, 20, 30, 40, 50}}};
  for (const bool sum : {false, true}) {
    const TargetInfo target{sum,
                            sum ? kSUM : kMIN,
                            decimal,
                            decimal,
                            sum,
                            false,
                            false,
                            sum ? WideDecimalLayout::Sum256 : WideDecimalLayout::Value128,
                            sum ? 1 : 0};
    const auto slots = wide_decimal_slot_count(target.wide_decimal_layout);
    for (const bool columnar : {false, true}) {
      QueryMemoryDescriptor desc(QueryDescriptionType::Projection, 0, 0, false, {8});
      desc.addColSlotInfo(std::vector<std::tuple<int8_t, int8_t>>(slots, {8, 8}));
      desc.addColSlotInfo({{8, 8}});
      desc.setOutputColumnar(columnar);
      desc.setEntryCount(5);
      for (const bool pipeline : {false, true}) {
        g_enable_result_reduction_pipeline = pipeline;
        SCOPED_TRACE(::testing::Message() << sum << "/" << columnar << "/" << pipeline);
        for (const auto& c : cases) {
          ResultSet rows({target, id}, ExecutorDeviceType::CPU, desc, owner, 0, 0);
          auto* buffer = rows.allocateStorage(std::vector<int64_t>(slots + 1))
                             ->getUnderlyingBuffer();
          // IDs 10 and 20 finalize to 2^64+1, 40 to 2^64. Their raw SUMs
          // differ in the discarded decimal place; the second key breaks the tie.
          const std::array<int64_t, 5> ids{10, 50, 30, 40, 20};
          for (size_t i = 0; i < ids.size(); ++i) {
            auto* base = buffer + i * (columnar ? sizeof(int64_t) : desc.getRowSize());
            write_int(base, i, 8);
            const auto put = [&](const size_t slot, const int64_t word) {
              write_int(base + desc.getColOffInBytes(slot), word, 8);
            };
            const int64_t lo = ids[i] == 30   ? (sum ? -24 : -2)
                               : ids[i] == 40 ? 0
                               : sum          ? (ids[i] == 10 ? 9 : 11)
                                              : 1;
            put(0, lo);
            put(1, lo < 0 ? -1 : sum ? 10 : 1);
            if (sum) {
              put(2, lo < 0 ? -1 : 0);
              put(3, lo < 0 ? -1 : 0);
            }
            put(slots - 1, ids[i] != 50);
            put(slots, ids[i]);
          }
          rows.sort(c.order, c.limit, ExecutorDeviceType::CPU, executor.get());
          std::vector<int64_t> sorted;
          for (size_t i = 0; i < c.ids.size(); ++i) {
            const auto row = rows.getNextRow(false, false);
            ASSERT_EQ(2u, row.size());
            const auto key = v<int64_t>(row[1]);
            sorted.push_back(key);
            const auto& exact = boost::get<result_set::FinalizedDecimalTarget>(row[0]);
            ASSERT_EQ(key != 50, exact.coefficient.has_value());
            if (exact.coefficient) {
              EXPECT_EQ(key == 30   ? UINT64_MAX - 1
                        : key == 40 ? 0u
                                    : 1u,
                        exact.coefficient->words[0]);
              EXPECT_EQ(key == 30 ? UINT64_MAX : 1u, exact.coefficient->words[1]);
            }
          }
          EXPECT_TRUE(rows.getNextRow(false, false).empty());
          if (c.unordered_tie) {
            std::sort(sorted.begin(), sorted.begin() + 2);
          }
          EXPECT_EQ(c.ids, sorted);
        }
      }
    }
  }
}

TEST(PhysicalSortSlots, FullDecimalAndAverageInBothSortModes) {
  auto* qr = QR::get();
  const ScopeGuard restore = [saved = g_enable_result_reduction_pipeline,
                              cache = g_use_query_resultset_cache] {
    g_enable_result_reduction_pipeline = saved;
    g_use_query_resultset_cache = cache;
  };
  g_use_query_resultset_cache = false;
  qr->runDDLStatement("DROP TABLE IF EXISTS sort_exact_pairs;");
  qr->runDDLStatement("CREATE TABLE sort_exact_pairs(k INT,d DECIMAL(12,2));");
  ScopeGuard drop = [qr] { qr->runDDLStatement("DROP TABLE sort_exact_pairs;"); };
  const auto cpu = ExecutorDeviceType::CPU;
  qr->runSQL(
      "INSERT INTO sort_exact_pairs VALUES(1,-1.25),(1,2.25),(2,NULL),"
      "(3,5.75),(4,-1.25);",
      cpu);
  for (bool pipeline : {false, true}) {
    g_enable_result_reduction_pipeline = pipeline;
    const auto check = [&](const std::string& sql, const std::vector<double>& expected) {
      const auto rows = qr->runSQL(sql, cpu);
      ASSERT_EQ(rows->rowCount(), expected.size());
      for (const auto value : expected) {
        const auto row = rows->getNextRow(false, true);
        ASSERT_EQ(row.size(), size_t{1});
        EXPECT_EQ(v<double>(row.front()), value);
      }
    };
    check("SELECT d FROM sort_exact_pairs ORDER BY d NULLS LAST;",
          {-1.25, -1.25, 2.25, 5.75, NULL_DOUBLE});
    check(
        "SELECT AVG(d) AS a FROM sort_exact_pairs GROUP BY k ORDER BY a DESC NULLS "
        "FIRST;",
        {NULL_DOUBLE, 5.75, 0.5, -1.25});
  }
}

TEST(PhysicalSortSlots, SingleKeyAvgSumRadix) {
  auto qr = QR::get();
  ScopeGuard restore = [retry = g_allow_cpu_retry,
                        step = g_allow_query_step_cpu_retry,
                        cache = g_use_query_resultset_cache,
                        pipeline = g_enable_result_reduction_pipeline] {
    g_allow_cpu_retry = retry;
    g_allow_query_step_cpu_retry = step;
    g_use_query_resultset_cache = cache;
    g_enable_result_reduction_pipeline = pipeline;
  };
  g_allow_cpu_retry = g_allow_query_step_cpu_retry = false;
  g_use_query_resultset_cache = g_enable_result_reduction_pipeline = false;
  const auto drop = [&] { qr->runDDLStatement("DROP TABLE IF EXISTS slot_radix;"); };
  drop();
  qr->runDDLStatement(
      "CREATE TABLE slot_radix(k INT NOT NULL,x INT NOT NULL,"
      "y INT NOT NULL);");
  ScopeGuard cleanup = drop;
  // One perfect-hash key with range above the block-sharing threshold. Only
  // four groups are populated, and the AVG count and SUM order differently.
  qr->runSQL(
      "INSERT INTO slot_radix VALUES (0,3,14),(0,7,16),(12001,9,-7),"
      "(2,4,18),(5000,1,3);",
      ExecutorDeviceType::CPU);
  for (const auto dt : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    if (skip_tests(dt)) {
      GTEST_SKIP() << "GPU portion requires a GPU";
    }
    SCOPED_TRACE(::testing::Message() << "device=" << dt);
    const auto rows = qr->runSQL(
        "SELECT AVG(x),SUM(y) AS s FROM slot_radix "
        "GROUP BY k ORDER BY s DESC NULLS LAST LIMIT 3;",
        dt);
    EXPECT_EQ(dt, rows->getDeviceType());
    if (dt == ExecutorDeviceType::GPU) {
      const auto& desc = rows->getQueryMemDesc();
      ASSERT_EQ(QueryDescriptionType::GroupByPerfectHash, desc.getQueryDescriptionType());
      EXPECT_FALSE(desc.hasKeylessHash());
      EXPECT_TRUE(desc.didOutputColumnar());
      EXPECT_TRUE(desc.sortOnGpu());
      ASSERT_EQ(2u, rows->getTargetInfos().size());
      ASSERT_EQ(kAVG, rows->getTargetInfos()[0].agg_kind);
      ASSERT_EQ(kSUM, rows->getTargetInfos()[1].agg_kind);
      EXPECT_EQ((std::vector<size_t>{2}), desc.getColSlotContext().getSlotsForCol(1));
    }
    ASSERT_EQ(3u, rows->rowCount());
    const std::vector<std::pair<double, int64_t>> expected{{5, 30}, {4, 18}, {1, 3}};
    for (const auto& [avg, sum] : expected) {
      const auto row = rows->getNextRow(true, true);
      ASSERT_EQ(2u, row.size());
      EXPECT_EQ(avg, v<double>(row[0]));
      EXPECT_EQ(sum, v<int64_t>(row[1]));
    }
  }
}

TEST(PhysicalSortSlots, LogicalIntKeepsNarrowSentinelValue) {
  const SQLTypeInfo fixed(kINT, 0, 0, false, kENCODING_FIXED, 16, kNULLT);
  const auto logical = get_logical_type_info(fixed);
  ASSERT_EQ(kENCODING_NONE, logical.get_compression());
  ASSERT_EQ(16, logical.get_comp_param());
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  for (bool columnar : {false, true}) {
    QueryMemoryDescriptor desc(QueryDescriptionType::Projection, 0, 0, false, {8});
    const int8_t slot_width = columnar ? 4 : 8;
    desc.addColSlotInfo({{4, slot_width}});
    desc.setOutputColumnar(columnar);
    desc.setEntryCount(3);
    ResultSet rows({{false, kMIN, logical, SQLTypeInfo(kNULLT), false, false}},
                   ExecutorDeviceType::CPU,
                   desc,
                   owner,
                   0,
                   0);
    auto* buffer = rows.allocateStorage({0})->getUnderlyingBuffer();
    const std::array<int32_t, 3> values{7, NULL_INT, -32768};
    for (size_t i = 0; i < values.size(); ++i) {
      auto* row = buffer + i * (columnar ? 8 : desc.getRowSize());
      write_int(row, i, 8);
      write_int(columnar ? buffer + desc.getColOffInBytes(0) + i * 4 : row + 8,
                values[i],
                slot_width);
    }
    rows.sort({{1, false, false}}, 0, ExecutorDeviceType::CPU, executor.get());
    EXPECT_EQ((Permutation{2, 0, 1}), rows.getPermutationBuffer());
    for (int32_t expected : {-32768, 7, NULL_INT}) {
      const auto row = rows.getNextRow(false, false);
      ASSERT_EQ(size_t{1}, row.size());
      EXPECT_EQ(int64_t(expected), v<int64_t>(row.front()));
    }
  }
}

TEST(PhysicalSortSlots, ColumnarFloatAfterText) {
  const SQLTypeInfo text(kTEXT, false);
  const SQLTypeInfo fp(kFLOAT, false);
  const std::array<float, 6> values{
      1.25f, -2.5f, static_cast<float>(inline_fp_null_val(fp)), -0.5f, 0.f, 3.f};
  const std::array<std::string, 6> labels{"aa", "b", "cc", "d", "ee", "f"};
  QueryMemoryDescriptor desc(QueryDescriptionType::Projection, 0, 0, false, {8});
  desc.setEntryCount(values.size());
  desc.addColSlotInfo({{8, 8}, {8, 8}});
  desc.addColSlotInfo({{4, 4}});
  desc.setOutputColumnar(true);
  const std::vector<TargetInfo> targets{
      {false, kMIN, text, SQLTypeInfo(kNULLT), false, false},
      {false, kMIN, fp, SQLTypeInfo(kNULLT), false, false}};
  auto owner = std::make_shared<RowSetMemoryOwner>(Executor::getArenaBlockSize(),
                                                   Executor::UNITARY_EXECUTOR_ID);
  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  ResultSet rows(targets, ExecutorDeviceType::CPU, desc, owner, 0, 0);
  auto* buffer = rows.allocateStorage({0, 0, 0})->getUnderlyingBuffer();
  ASSERT_TRUE(rows.didOutputColumnar());
  ASSERT_EQ(2u, desc.getSlotIndexForSingleSlotCol(1));
  ASSERT_EQ(4, desc.getPaddedSlotWidthBytes(2));
  for (size_t i = 0; i < values.size(); ++i) {
    write_int(buffer + i * 8, i, 8);
    write_int(buffer + desc.getColOffInBytes(0) + i * 8,
              reinterpret_cast<int64_t>(labels[i].data()),
              8);
    write_int(buffer + desc.getColOffInBytes(1) + i * 8, labels[i].size(), 8);
    std::memcpy(buffer + desc.getColOffInBytes(2) + i * 4, &values[i], 4);
  }
  rows.sort({{2, false, true}}, 5, ExecutorDeviceType::CPU, executor.get());
  EXPECT_EQ((Permutation{2, 1, 3, 4, 0}), rows.getPermutationBuffer());
}

#ifdef HAVE_CUDA
TEST(PhysicalSortSlots, InplaceGpuAfterAvg) {
  if (skip_tests(ExecutorDeviceType::GPU)) {
    GTEST_SKIP() << "Requires a GPU";
  }
  constexpr size_t n = 4;
  QueryMemoryDescriptor desc(
      QueryDescriptionType::GroupByPerfectHash, 0, n - 1, false, {8});
  desc.setEntryCount(n);
  desc.addColSlotInfo({{8, 8}, {8, 8}});  // AVG sum and count
  desc.addColSlotInfo({{4, 4}});          // ORDER BY the second target
  desc.addColSlotInfo({{16, 16}});        // exercise the byte-wise payload permutation
  desc.setOutputColumnar(true);
  ASSERT_EQ(2u, desc.getSlotIndexForSingleSlotCol(1));
  const auto prefix = align_to_int64(n * sizeof(int32_t));
  std::vector<int8_t> before(prefix + desc.getBufferSizeBytes(ExecutorDeviceType::GPU));
  const std::array<int32_t, n> keys{30, -7, 18, 3};
  const std::array<int32_t, n> order{1, 3, 2, 0};
  auto* columns = before.data() + prefix;
  for (size_t i = 0; i < n; ++i) {
    write_int(columns + i * 8, 100 + i, 8);
    write_int(columns + desc.getColOffInBytes(0) + i * 8, 3 * i + 1, 8);
    write_int(columns + desc.getColOffInBytes(1) + i * 8, i + 1, 8);
    write_int(columns + desc.getColOffInBytes(2) + i * 4, keys[i], 4);
    auto* bytes = columns + desc.getColOffInBytes(3) + i * 16;
    std::iota(bytes, bytes + 16, i * 16);
  }
  auto& data_mgr = Catalog_Namespace::SysCatalog::instance().getDataMgr();
  auto mgr = data_mgr.getCudaMgr();
  mgr->setContext(0);
  auto stream = mgr->getDeviceTransferStream(0);
  CudaAllocator allocator(&data_mgr, 0, stream);
  auto* device = allocator.alloc(before.size());
  allocator.copyToDevice(device, before.data(), before.size(), "inplace sort input");
  inplace_sort_gpu({{2, false, false}},
                   desc,
                   {nullptr, device + prefix, n, nullptr},
                   &allocator,
                   stream);
  std::vector<int8_t> after(before.size());
  allocator.copyFromDevice(after.data(), device, after.size(), "inplace sort output");
  ASSERT_EQ(CUDA_SUCCESS, cuStreamSynchronize(stream));
  ASSERT_EQ(0, std::memcmp(after.data(), order.data(), sizeof(order)));
  for (size_t i = 0; i < n; ++i) {
    EXPECT_EQ(0, std::memcmp(after.data() + prefix + i * 8, columns + order[i] * 8, 8));
    for (size_t slot = 0; slot < desc.getSlotCount(); ++slot) {
      const auto width = desc.getPaddedSlotWidthBytes(slot);
      const auto offset = desc.getColOffInBytes(slot);
      EXPECT_EQ(0,
                std::memcmp(after.data() + prefix + offset + i * width,
                            columns + offset + order[i] * width,
                            width))
          << "row=" << i << " slot=" << slot;
    }
  }
}
#endif

int main(int argc, char** argv) {
  g_is_test_env = true;

  TestHelpers::init_logger_stderr_only(argc, argv);
  testing::InitGoogleTest(&argc, argv);

  QR::init(BASE_PATH);

  // Set a large enough max CPU slab size for the ReduceLargeBuffers* test cases.
  SystemParameters sys_params;
  sys_params.max_cpu_slab_size = 12500000000;
  auto& data_mgr = Catalog_Namespace::SysCatalog::instance().getDataMgr();
  data_mgr.resetBufferMgrs({}, 0, sys_params);
  int err{0};
  try {
    err = RUN_ALL_TESTS();
  } catch (const std::exception& e) {
    LOG(ERROR) << e.what();
  }
  QR::reset();
  return err;
}
