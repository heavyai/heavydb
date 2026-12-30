/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "Catalog/Catalog.h"
#include "Catalog/DBObject.h"
#include "DataMgr/DataMgr.h"
#include "Logger/Logger.h"
#include "QueryEngine/ColumnFetcher.h"
#include "QueryEngine/DataRecycler/HashtableRecycler.h"
#include "QueryEngine/Execute.h"
#include "QueryEngine/GpuJoinSelection.h"
#ifdef HAVE_CUDA
#include "QueryEngine/GpuJoinSelectionKernels.h"
#endif
#include "QueryEngine/ExtensionFunctionsWhitelist.h"
#include "QueryEngine/ExternalCacheInvalidators.h"
#include "QueryEngine/JoinHashTable/BoundingBoxIntersectJoinHashTable.h"
#include "QueryEngine/JoinHashTable/Builders/BaselineHashTableBuilder.h"
#include "QueryEngine/JoinHashTable/Builders/PerfectHashTableBuilder.h"
#include "QueryEngine/JoinHashTable/JoinColumnFetchPolicy.h"
#include "QueryEngine/JoinHashTable/Runtime/HashJoinRuntime.h"
#include "QueryEngine/RelAlgDag.h"
#include "QueryEngine/ResultSet.h"
#include "QueryRunner/QueryRunner.h"
#include "Shared/scope.h"
#include "Shared/thread_count.h"
#include "TestHelpers.h"

#include <gtest/gtest.h>

#include <boost/filesystem.hpp>
#include <boost/filesystem/operations.hpp>
#include <boost/program_options.hpp>

#include <array>
#include <csignal>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <ostream>
#include <set>
#include <vector>

#ifndef BASE_PATH
#define BASE_PATH "./tmp"
#endif

using namespace Catalog_Namespace;
using namespace TestHelpers;

using QR = QueryRunner::QueryRunner;

extern bool g_allow_cpu_retry;
extern bool g_allow_query_step_cpu_retry;
extern bool g_enable_result_reduction_pipeline;
extern bool g_from_table_reordering;
extern unsigned g_trivial_loop_join_threshold;
extern bool g_use_hashtable_cache;
extern bool g_use_query_resultset_cache;

namespace {
ExecutorDeviceType g_device_type;
}

class Build : public TestHelpers::TbbPrivateServerKiller {};
class MultiFragmentTest : public TestHelpers::TbbPrivateServerKiller {};
class Other : public TestHelpers::TbbPrivateServerKiller {};

TEST_F(Build, JoinSelectionKeepsExactInnerJoinAndDateBounds) {
  const auto qr = QR::get();
  ScopeGuard restore = [old = g_enable_gpu_join_selection,
                        pipeline = g_enable_result_reduction_pipeline,
                        retry = g_allow_cpu_retry,
                        step = g_allow_query_step_cpu_retry,
                        reorder = g_from_table_reordering] {
    g_enable_gpu_join_selection = old;
    g_enable_result_reduction_pipeline = pipeline;
    g_allow_cpu_retry = retry;
    g_allow_query_step_cpu_retry = step;
    g_from_table_reordering = reorder;
  };
  g_from_table_reordering = g_allow_cpu_retry = g_allow_query_step_cpu_retry = false;
  g_enable_result_reduction_pipeline = true;
  auto drop = [&] {
    for (std::string name : {"js_key", "js_map", "js_fact"})
      qr->runDDLStatement("DROP TABLE IF EXISTS " + name + ";");
  };
  drop();
  ScopeGuard cleanup = drop;
  qr->runDDLStatement(
      "CREATE TABLE js_key(k BIGINT NOT NULL, name TEXT ENCODING DICT(32)) WITH "
      "(fragment_size=4);");
  qr->runDDLStatement(
      "CREATE TABLE js_map(k BIGINT NOT NULL, s BIGINT NOT NULL, qty INT);");
  qr->runDDLStatement(
      "CREATE TABLE js_fact(k BIGINT NOT NULL,s BIGINT NOT NULL, qty BIGINT, d DATE "
      "ENCODING DAYS(32)) WITH (fragment_size=4);");
  auto insert = [&](const std::string& table, const std::string& rows) {
    qr->runSQL("INSERT INTO " + table + " VALUES " + rows + ";", ExecutorDeviceType::CPU);
  };
  insert("js_key",
         "(-8,'metal'),(12,'mint'),(90,'wood'),(77,NULL),(44,'marble'),(91,'peat'),(92,'"
         "birch'),(93,'stone')");
  insert("js_map", "(-8,1,4),(12,2,1),(12,2,5),(90,1,2),(44,3,7),(77,1,0)");
  insert("js_fact",
         "(-8,1,3,'2020-01-01'),(12,1,500,'2020-01-01'),(90,1,6,'2020-01-01'),"
         "(44,3,100,'2021-01-01'),(12,2,11,'2020-12-31'),(12,2,25,NULL),"
         "(77,1,19,'2020-01-01'),(44,3,8,'2019-12-31')");
  using Rows = std::multiset<std::pair<int64_t, int64_t>>;
  for (auto dt : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    if (dt == ExecutorDeviceType::GPU && !qr->gpusPresent()) {
      continue;
    }
    auto run = [&](const std::string& pattern,
                   const std::string& date,
                   bool outer = false) {
      const auto sql = std::string("SELECT f.k,SUM(f.qty) FROM js_fact f ") +
                       (outer ? "LEFT " : "") +
                       "JOIN (SELECT m.k,m.s,MAX(m.qty) AS payload FROM js_map m JOIN "
                       "(SELECT DISTINCT k FROM js_key WHERE name LIKE '" +
                       pattern +
                       "') z ON m.k=z.k "
                       "GROUP BY m.k,m.s) a ON f.k=a.k AND f.s=a.s "
                       "WHERE f.d >= DATE '" +
                       date +
                       "' AND f.d < DATE '2021-01-01' "
                       "GROUP BY f.k,f.s,a.payload;";
      auto rs = qr->runSQL(sql, dt, true, false);
      Rows rows;
      for (size_t i = 0; i < rs->rowCount(); ++i) {
        auto row = rs->getNextRow(true, false);
        rows.emplace(v<int64_t>(row.at(0)), v<int64_t>(row.at(1)));
      }
      return rows;
    };
    for (bool enable : {false, true}) {
      g_enable_gpu_join_selection = enable;
      // Two candidate offsets in the first fragment exceed the one-slot
      // budget. Retain both join keys even on the unfiltered retry.
      EXPECT_EQ((Rows{{-8, 3}, {12, 11}}), run("m%", "2020-01-01"));
      EXPECT_EQ((Rows{{-8, 3}}), run("me%", "2020-01-01"));
      EXPECT_EQ((Rows{{90, 6}}), run("w%", "2020-01-01"));
      EXPECT_EQ((Rows{{12, 11}}), run("m%", "2020-02-01"));
      EXPECT_TRUE(run("no-match%", "2020-01-01").empty());
      EXPECT_EQ((Rows{{-8, 3}, {12, 500}, {12, 11}, {77, 19}, {90, 6}}),
                run("m%", "2020-01-01", true));
    }
    if (dt == ExecutorDeviceType::GPU) {
      // A new matching key must be visible. The duplicate in a different
      // fragment must not multiply the joined rows.
      insert("js_key", "(90,'mahogany'),(12,'maple')");
      for (int i = 0; i < 2; ++i) {
        EXPECT_EQ((Rows{{-8, 3}, {12, 11}, {90, 6}}), run("m%", "2020-01-01"));
      }
    }
  }
}

#ifdef HAVE_CUDA
TEST_F(Build, JoinSelectionCheckedBitmapAndOverflow) {
  if (!QR::get()->gpusPresent())
    GTEST_SKIP() << "No GPU available";
  using namespace gpu_join_selection;
  auto* dm = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID)->getDataMgr();
  dm->getCudaMgr()->setContext(0);
  CudaAllocator alloc(dm, 0, nullptr);
  auto upload = [&](const auto& in) {
    auto* ptr = alloc.alloc(sizeof(in));
    alloc.copyToDevice(ptr, in.data(), sizeof(in), "join selection test");
    return ptr;
  };
  auto read = [&](auto& out, auto* p) {
    alloc.copyFromDevice(out.data(), p, sizeof(out), "join selection test");
  };
  const std::array<int64_t, 6> keys{-7, -7, 25, -6, -5, 35};
  const std::array<int32_t, 6> values{0, 0, 31, 1, INT32_MIN, 31};
  Slice input{reinterpret_cast<int64_t*>(upload(keys)),
              reinterpret_cast<int32_t*>(upload(values)),
              6};
  auto* matched = reinterpret_cast<int64_t*>(upload(std::array<int64_t, 2>{0, 31}));
  auto* truth = reinterpret_cast<uint32_t*>(upload(std::array<uint32_t, 1>{0}));
  dictionaryMask(truth, matched, 2, 32, nullptr);
  auto* bits = reinterpret_cast<uint32_t*>(upload(std::array<uint32_t, 3>{}));
  distinctKeys(bits, -7, 33, input, truth, 32, nullptr);
  std::array<uint32_t, 3> marked{};
  read(marked, bits);
  EXPECT_EQ((std::array<uint32_t, 3>{1, 1, 1}), marked);
  auto* buf = reinterpret_cast<uint32_t*>(upload(std::array<uint32_t, 3>{0, 0, 101}));
  pack(bits, 2, buf, 1, nullptr);
  read(marked, buf);
  EXPECT_EQ(2u, marked[0]);
  EXPECT_EQ(101u, marked[2]);
  auto* slices = reinterpret_cast<Slice*>(upload(std::array<Slice, 1>{input}));
  auto* count = reinterpret_cast<uint32_t*>(upload(std::array<uint32_t, 1>{}));
  auto* offsets = reinterpret_cast<int64_t*>(upload(std::array<int64_t, 2>{-1, 99}));
  selectRows(slices, 1, bits, uint64_t(-7), 33, 0, 31, 1, count, offsets, nullptr);
  std::array<int64_t, 2> result{};
  read(result, offsets);
  std::array<uint32_t, 1> size{};
  read(size, count);
  EXPECT_EQ(2u, size[0]);
  EXPECT_EQ(0, result[0]);
  EXPECT_EQ(99, result[1]);
  auto* merged = reinterpret_cast<uint32_t*>(upload(std::array<uint32_t, 3>{}));
  auto* positions =
      reinterpret_cast<uint32_t*>(upload(std::array<uint32_t, 3>{0, 32, 0}));
  publish(merged, positions, 3, merged + 2, nullptr);
  read(marked, merged);
  EXPECT_EQ((std::array<uint32_t, 3>{1, 1, 1}), marked);
}
#endif

TEST_F(Build, TemporaryProducerCacheLookupFollowsPipelinePolicy) {
  ScopeGuard restore = [pipeline = g_enable_result_reduction_pipeline] {
    g_enable_result_reduction_pipeline = pipeline;
  };
  const auto source = std::make_shared<RelLogicalValues>();
  const RelSort sorted({}, 1, 0, source);
  const shared::TableKey temp{3, -7};
  const auto safe = [&](const TableIdToNodeMap& producers, bool translate = false) {
    return HashtableRecycler::isSafeToCacheHashtable(producers, translate, {}, temp);
  };
  for (bool pipeline : {false, true}) {
    g_enable_result_reduction_pipeline = pipeline;
    SCOPED_TRACE(pipeline);
    EXPECT_TRUE(safe({{{3, 7}, source.get()}}));
    EXPECT_FALSE(safe({}));
    EXPECT_EQ(pipeline, safe({{{0, 7}, source.get()}}));
    EXPECT_FALSE(safe({{{0, 7}, &sorted}}));
    EXPECT_FALSE(safe({{{3, 7}, &sorted}, {{0, 7}, source.get()}}));
    EXPECT_FALSE(safe({{{3, 7}, source.get()}}, true));
  }
}

template <typename Key>
void checkEmptyBaselineSlots(Executor* executor, const bool gpu) {
  constexpr size_t slots = 2;
  for (const auto layout : {HashType::OneToOne, HashType::OneToMany}) {
    SCOPED_TRACE(::testing::Message()
                 << "gpu=" << gpu << " key bytes=" << sizeof(Key)
                 << " one-to-one=" << (layout == HashType::OneToOne));
    const BaselineHashTableEntryInfo info(slots, 0, 4, 2, sizeof(Key), layout);
    const auto size = info.computeHashTableSize();
    const auto copy_out = [&](void* dst, const void* src, size_t bytes) {
      if (gpu) {
        executor->getCudaAllocator(0)->copyFromDevice(dst, src, bytes, "empty table");
      } else {
        std::memcpy(dst, src, bytes);
      }
    };
    // Recycle storage with live-looking keys. The assertions do not depend on the
    // allocator returning this particular block.
    {
      BaselineHashTable prior(gpu ? MemoryLevel::GPU_LEVEL : MemoryLevel::CPU_LEVEL,
                              info,
                              executor->maxCpuSlabSize(),
                              gpu ? executor->getDataMgr() : nullptr,
                              gpu ? 0 : -1);
      const std::vector<Key> stale(size / sizeof(Key), Key{3});
      if (gpu) {
        executor->getCudaAllocator(0)->copyToDevice(
            prior.getGpuBuffer(), stale.data(), size, "prior table");
      } else {
        std::memcpy(prior.getCpuBuffer(), stale.data(), size);
      }
    }
    BaselineJoinHashTableBuilder builder;
    if (gpu) {
      ASSERT_EQ(0,
                builder.initHashTableOnGpu<GenericKeyHandler>(
                    nullptr, {}, JoinType::INNER, info, 0, executor, {}));
    } else {
      ASSERT_EQ(0,
                builder.initHashTableOnCpu<GenericKeyHandler>(
                    nullptr, {}, {}, {}, {}, {}, info, JoinType::INNER, executor, {}));
    }
    const auto table = builder.getHashTable();
    ASSERT_EQ(slots, table->getEntryCount());
    const auto* buffer = gpu ? table->getGpuBuffer() : table->getCpuBuffer();
    ASSERT_NE(nullptr, buffer);
    const auto stride = info.computeKeySize() / sizeof(Key);
    std::vector<Key> keys(slots * stride);
    copy_out(keys.data(), buffer, keys.size() * sizeof(Key));
    for (size_t i = 0; i < keys.size(); i += stride) {
      EXPECT_EQ(std::numeric_limits<Key>::max(), keys[i]);
      EXPECT_EQ(std::numeric_limits<Key>::max(), keys[i + 1]);
      if (layout == HashType::OneToOne) {
        EXPECT_EQ(-1, keys[i + 2]);
      }
    }
    if (layout == HashType::OneToMany) {
      std::array<int32_t, 2 * slots> offsets_and_counts;
      copy_out(offsets_and_counts.data(),
               buffer + keys.size() * sizeof(Key),
               sizeof(offsets_and_counts));
      EXPECT_EQ((std::array<int32_t, 4>{-1, -1, 0, 0}), offsets_and_counts);
    }
  }
}

TEST_F(Build, EmptyBaselineTableInitializesAllocatedSlots) {
  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  checkEmptyBaselineSlots<int32_t>(executor.get(), false);
  checkEmptyBaselineSlots<int64_t>(executor.get(), false);
}

TEST_F(Build, PerfectFillRespectsKeyRangeAndDictionaryDomain) {
  const auto check_fill = [](std::array<int32_t, 3> keys, const int32_t* translation) {
    std::array<int32_t, 4> storage{{91, -1, -1, 92}};
    const JoinChunk chunk{reinterpret_cast<const int8_t*>(keys.data()), keys.size(), 0};
    const JoinColumn column{reinterpret_cast<const int8_t*>(&chunk),
                            sizeof(chunk),
                            1,
                            keys.size(),
                            sizeof(int32_t)};
    const JoinColumnTypeInfo type{
        sizeof(int32_t), 4, 5, inline_int_null_value<int32_t>(), false, 0, Signed};
    OneToOnePerfectJoinHashTableFillFuncArgs args{
        storage.data() + 1, nullptr, -1, false, column, type, translation, 1, 2, 1};
    EXPECT_EQ(0, fill_hash_join_buff(args, 0, 1));
    EXPECT_EQ((std::array<int32_t, 4>{91, -1, 1, 92}), storage);
  };
  check_fill({3, 5, 6}, nullptr);
  // Only ID 1 is in the declared translation domain [1,2). Its neighbors
  // have backing storage too, so an erroneous lookup is visible in the result.
  const std::array<int32_t, 3> map{{4, 5, 4}};
  check_fill({0, 1, 2}, map.data() + 1);
}

TEST_F(Build, EmptyPerfectBuildInitializesItsNonemptyKeyRange) {
  auto exec = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  const Analyzer::ColumnVar key(SQLTypeInfo(kINT, false), shared::ColumnKey{1, 1, 1}, 0);
  const auto range = ExpressionRange::makeIntRange(4, 6, 0, false);
  for (const auto layout : {HashType::OneToOne, HashType::OneToMany}) {
    PerfectJoinHashTableBuilder builder;
    const PerfectHashTableEntryInfo info(3, 0, sizeof(int32_t), layout);
    if (layout == HashType::OneToOne) {
      builder.initOneToOneHashTableOnCpu({},
                                         range,
                                         false,
                                         {&key, &key},
                                         nullptr,
                                         JoinType::INNER,
                                         {3, 1},
                                         info,
                                         -1,
                                         exec.get());
    } else {
      builder.initOneToManyHashTableOnCpu({},
                                          range,
                                          false,
                                          {&key, &key},
                                          nullptr,
                                          JoinType::INNER,
                                          {3, 1},
                                          info,
                                          -1,
                                          exec.get());
    }
    auto table = builder.getHashTable();
    const auto* slots = reinterpret_cast<const int32_t*>(table->getCpuBuffer());
    ASSERT_TRUE(slots);
    for (size_t i = 0; i < 3; ++i) {
      EXPECT_EQ(-1, slots[i]);
    }
  }
}

TEST_F(Build, RankedPayloadReservesTheEmptyRowId) {
  constexpr size_t invalid = UINT32_MAX;
  const int32_t key{1};
  const uint32_t bitmap{1}, rank{0}, offset{0};
  const JoinColumnTypeInfo type{
      sizeof(key), key, key, inline_int_null_value<int32_t>(), false, 0, Signed};
  const auto filter = make_empty_join_column_filter();
  for (const size_t row : {invalid - 1, invalid, invalid + 1}) {
    SCOPED_TRACE(row);
    const JoinChunk chunk{reinterpret_cast<const int8_t*>(&key), 1, row};
    const JoinColumn col{
        reinterpret_cast<const int8_t*>(&chunk), sizeof(chunk), 1, 1, sizeof(key)};
    uint32_t payload = UINT32_MAX, count = 0;
    uint64_t segment = reinterpret_cast<uint64_t>(&payload);
    const auto check = [&](const char* layout, int result, bool many = false) {
      SCOPED_TRACE(layout);
      EXPECT_EQ(row < invalid ? 0 : -1, result);
      EXPECT_EQ(row < invalid ? static_cast<uint32_t>(row) : UINT32_MAX, payload);
      EXPECT_EQ(many && row < invalid ? 1u : 0u, count);
      payload = UINT32_MAX;
      count = 0;
    };
    check("one-to-one",
          fill_ranked_bitmap_payload(
              &payload, &bitmap, &rank, col, type, filter, 1, 1, 1, 1, 0, 1));
    check("unique",
          fill_ranked_bitmap_payload_unique(
              &payload, &bitmap, &rank, col, type, 1, 1, 1, 1, 0, 1));
    check("segmented",
          fill_ranked_bitmap_payload_segmented(
              &segment, 1, &bitmap, &rank, col, type, filter, 1, 1, 1, 1, 0, 1));
    check("unique segmented",
          fill_ranked_bitmap_payload_unique_segmented(
              &segment, 1, &bitmap, &rank, col, type, 1, 1, 1, 1, 0, 1));
    check("one-to-many segmented",
          fill_ranked_bitmap_payload_one_to_many_segmented(
              &segment, 1, &count, &offset, &bitmap, &rank, col, type, 1, 1, 1, 1, 0, 1),
          true);
  }
}

#ifdef HAVE_CUDA
TEST_F(Build, EmptyGpuBaselineTableInitializesAllocatedSlots) {
  if (!QR::get()->gpusPresent()) {
    GTEST_SKIP() << "No GPU available";
  }
  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  if (!executor->isDevicesToUseInitialized()) {
    executor->mockDeviceIdSelectionLogicToOnlyUseSingleDevice();
  }
  executor->initializeCudaAllocator();
  checkEmptyBaselineSlots<int32_t>(executor.get(), true);
  checkEmptyBaselineSlots<int64_t>(executor.get(), true);
}
#endif

TEST_F(Build, PerfectOneToOneNullSlotBoundary) {
  constexpr int32_t null_value = std::numeric_limits<int32_t>::min();
  for (const int32_t min_key : {-6, 0, 5}) {
    const std::array<int32_t, 4> keys{{min_key, min_key + 1, null_value, null_value}};
    for (const bool duplicate_null : {false, true}) {
      const size_t count = duplicate_null ? 4 : 3;
      const JoinChunk chunk{reinterpret_cast<const int8_t*>(keys.data()), count, 0};
      const JoinColumn column{reinterpret_cast<const int8_t*>(&chunk),
                              sizeof(chunk),
                              1,
                              count,
                              sizeof(int32_t)};
      const JoinColumnTypeInfo type_info{sizeof(int32_t),
                                         min_key,
                                         min_key + 1,
                                         null_value,
                                         true,
                                         min_key + 2,
                                         ColumnType::Signed};
      for (const bool semi : {false, true}) {
        // Guard words make a misplaced NULL write deterministic, without an
        // out-of-bounds access by the test itself.
        for (const int32_t guard : {-1, 12345}) {
          SCOPED_TRACE(::testing::Message()
                       << "min=" << min_key << " duplicate=" << duplicate_null
                       << " semi=" << semi << " guard=" << guard);
          std::array<int32_t, 5> buffer{{guard, -1, -1, -1, guard}};
          const OneToOnePerfectJoinHashTableFillFuncArgs args{
              buffer.data() + 1, nullptr, -1, semi, column, type_info, nullptr, 0, 0, 1};
          EXPECT_EQ(duplicate_null && !semi ? -1 : 0,
                    fill_hash_join_buff_bitwise_eq(args, 0, 1));
          EXPECT_EQ((std::array<int32_t, 5>{{guard, 0, 1, 2, guard}}), buffer);
        }
      }
    }
  }
}

TEST_F(MultiFragmentTest, LinearizedIteratorBelongsToFetchingKernel) {
  const auto cpu = ExecutorDeviceType::CPU;
  QR::get()->runDDLStatement("DROP TABLE IF EXISTS iter_owners;");
  QR::get()->runDDLStatement(
      "CREATE TABLE iter_owners (s TEXT ENCODING NONE, a INT[]) WITH (fragment_size=2);");
  ScopeGuard drop = [] { QR::get()->runDDLStatement("DROP TABLE iter_owners;"); };
  QR::get()->runMultipleStatements(
      "INSERT INTO iter_owners VALUES ('one', ARRAY[1]);"
      "INSERT INTO iter_owners VALUES ('two', ARRAY[2]);"
      "INSERT INTO iter_owners VALUES ('three', ARRAY[3,4]);",
      cpu);

  const auto cat = QR::get()->getCatalog();
  const auto td = cat->getMetadataForTable("iter_owners");
  ASSERT_TRUE(td);
  const auto info = td->fragmenter->getFragmentsForQuery();
  ASSERT_EQ(2u, info.fragments.size());
  const shared::TableKey key{cat->getDatabaseId(), td->tableId};
  const std::map<shared::TableKey, const TableFragments*> fragments{
      {key, &info.fragments}};
  const auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  ColumnCacheMap cache;
  ColumnFetcher fetcher(executor.get(), cache);
  ScopeGuard release = [&] {
    fetcher.freeLinearizedBuf();
    fetcher.freeTemporaryCpuLinearizedIdxBuf();
  };
  for (const auto name : {"s", "a"}) {
    SCOPED_TRACE(name);
    const auto cd = cat->getMetadataForColumn(td->tableId, name);
    ASSERT_TRUE(cd);
    std::array<std::list<std::shared_ptr<Chunk_NS::Chunk>>, 3> chunks;
    std::array<std::list<ChunkIter>, 3> iters;
    for (size_t kernel = 0; kernel < iters.size(); ++kernel) {
      const auto ptr = fetcher.linearizeColumnFragments(key,
                                                        cd->columnId,
                                                        fragments,
                                                        chunks[kernel],
                                                        iters[kernel],
                                                        Data_Namespace::CPU_LEVEL,
                                                        0,
                                                        nullptr,
                                                        kernel);
      ASSERT_EQ(1u, iters[kernel].size());
      auto& iter = iters[kernel].back();
      ASSERT_EQ(ptr, reinterpret_cast<const int8_t*>(&iter));
      EXPECT_EQ(iter.start_pos, iter.current_pos);
      if (kernel == 0) {
        // A caller's cursor must not become the cached starting position.
        iter.current_pos = iter.end_pos;
      }
    }
    auto& first = iters[0].back();
    auto& second = iters[1].back();
    ASSERT_NE(&first, &second);
    EXPECT_EQ(first.start_pos, second.start_pos);
    EXPECT_EQ(first.second_buf, second.second_buf);
    ASSERT_EQ(3u, second.num_elems);
    bool end{};
    if (cd->columnType.is_array()) {
      ArrayDatum value;
      ChunkIter_get_nth(&second, 2, &value, &end);
      ASSERT_FALSE(end);
      ASSERT_FALSE(value.is_null);
      ASSERT_EQ(2 * sizeof(int32_t), value.length);
      std::array<int32_t, 2> actual;
      std::memcpy(actual.data(), value.pointer, value.length);
      EXPECT_EQ((std::array<int32_t, 2>{3, 4}), actual);
    } else {
      VarlenDatum value;
      ChunkIter_get_nth(&second, 2, false, &value, &end);
      ASSERT_FALSE(end);
      ASSERT_FALSE(value.is_null);
      EXPECT_EQ("three",
                std::string(reinterpret_cast<char*>(value.pointer), value.length));
    }
  }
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

inline auto sql(std::string_view sql_stmts) {
  return QR::get()->runMultipleStatements(std::string(sql_stmts), g_device_type);
}

std::shared_ptr<HashJoin> buildPerfect(std::string_view table1,
                                       std::string_view column1,
                                       std::string_view table2,
                                       std::string_view column2) {
  auto catalog = QR::get()->getCatalog();
  CHECK(catalog);

  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  CHECK(executor);

  auto memory_level =
      (g_device_type == ExecutorDeviceType::CPU ? Data_Namespace::CPU_LEVEL
                                                : Data_Namespace::GPU_LEVEL);

  // this function can be called via test suites without properly initializing device ids
  // and corresponding cuda allocator in such case, we initialize device ids and cuda
  // allocator if necessary
  if (!executor->isDevicesToUseInitialized()) {
    executor->mockDeviceIdSelectionLogicToOnlyUseSingleDevice();
  }
  if (memory_level == MemoryLevel::GPU_LEVEL) {
    executor->initializeCudaAllocator();
  }

  ColumnCacheMap column_cache;
  return HashJoin::getSyntheticInstance(table1,
                                        column1,
                                        *catalog,
                                        table2,
                                        column2,
                                        *catalog,
                                        memory_level,
                                        HashType::OneToOne,
                                        executor->getAvailableDevicesToProcessQuery(),
                                        column_cache,
                                        executor.get());
}

std::shared_ptr<HashJoin> buildKeyed(std::shared_ptr<Analyzer::BinOper> op) {
  auto catalog = QR::get()->getCatalog();
  CHECK(catalog);

  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  CHECK(executor);

  auto memory_level =
      (g_device_type == ExecutorDeviceType::CPU ? Data_Namespace::CPU_LEVEL
                                                : Data_Namespace::GPU_LEVEL);

  // this function can be called via test suites without properly initializing device ids
  // and corresponding cuda allocator in such case, we initialize device ids and cuda
  // allocator if necessary
  if (!executor->isDevicesToUseInitialized()) {
    executor->mockDeviceIdSelectionLogicToOnlyUseSingleDevice();
  }
  if (memory_level == MemoryLevel::GPU_LEVEL) {
    executor->initializeCudaAllocator();
  }

  ColumnCacheMap column_cache;

  return HashJoin::getSyntheticInstance(op,
                                        memory_level,
                                        HashType::OneToOne,
                                        executor->getAvailableDevicesToProcessQuery(),
                                        column_cache,
                                        executor.get());
}

std::pair<std::string, std::shared_ptr<HashJoin>> checkProperQualDetection(
    std::vector<std::shared_ptr<Analyzer::BinOper>> quals) {
  auto catalog = QR::get()->getCatalog();
  CHECK(catalog);

  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  CHECK(executor);

  auto memory_level =
      (g_device_type == ExecutorDeviceType::CPU ? Data_Namespace::CPU_LEVEL
                                                : Data_Namespace::GPU_LEVEL);

  // this function can be called via test suites without properly initializing device ids
  // and corresponding cuda allocator in such case, we initialize device ids and cuda
  // allocator if necessary
  if (!executor->isDevicesToUseInitialized()) {
    executor->mockDeviceIdSelectionLogicToOnlyUseSingleDevice();
  }
  if (memory_level == MemoryLevel::GPU_LEVEL) {
    executor->initializeCudaAllocator();
  }

  ColumnCacheMap column_cache;

  return HashJoin::getSyntheticInstance(quals,
                                        memory_level,
                                        HashType::OneToOne,
                                        executor->getAvailableDevicesToProcessQuery(),
                                        column_cache,
                                        executor.get());
}

TEST_F(Build, PerfectOneToOne1) {
  for (auto dt : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    SKIP_NO_GPU();
    g_device_type = dt;

    JoinHashTableCacheInvalidator::invalidateCaches();

    // | perfect one-to-one | payloads 0 1 2 3 4 5 6 7 8 9 |
    const DecodedJoinHashBufferSet s1 = {{{0}, {0}},
                                         {{1}, {1}},
                                         {{2}, {2}},
                                         {{3}, {3}},
                                         {{4}, {4}},
                                         {{5}, {5}},
                                         {{6}, {6}},
                                         {{7}, {7}},
                                         {{8}, {8}},
                                         {{9}, {9}}};

    sql(R"(
      drop table if exists table1;
      drop table if exists table2;

      create table table1 (nums1 integer);
      create table table2 (nums2 integer);

      insert into table1 values (1);
      insert into table1 values (8);

      insert into table2 values (0);
      insert into table2 values (1);
      insert into table2 values (2);
      insert into table2 values (3);
      insert into table2 values (4);
      insert into table2 values (5);
      insert into table2 values (6);
      insert into table2 values (7);
      insert into table2 values (8);
      insert into table2 values (9);
    )");

    auto hash_table = buildPerfect("table1", "nums1", "table2", "nums2");
    EXPECT_EQ(hash_table->getHashType(), HashType::OneToOne);

    auto s2 = hash_table->toSet(g_device_type, 0);

    EXPECT_EQ(s1, s2);

    sql(R"(
      drop table if exists table1;
      drop table if exists table2;
    )");
  }
}

TEST_F(Build, PerfectOneToOne2) {
  for (auto dt : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    SKIP_NO_GPU();
    g_device_type = dt;

    JoinHashTableCacheInvalidator::invalidateCaches();

    // | perfect one-to-one | payloads 0 1 2 * 3 4 5 6 * 7 |
    const DecodedJoinHashBufferSet s1 = {{{0}, {0}},
                                         {{1}, {1}},
                                         {{2}, {2}},
                                         {{4}, {3}},
                                         {{5}, {4}},
                                         {{6}, {5}},
                                         {{7}, {6}},
                                         {{9}, {7}}};

    sql(R"(
      drop table if exists table1;
      drop table if exists table2;

      create table table1 (nums1 integer);
      create table table2 (nums2 integer);

      insert into table1 values (1);
      insert into table1 values (8);

      insert into table2 values (0);
      insert into table2 values (1);
      insert into table2 values (2);
      insert into table2 values (4);
      insert into table2 values (5);
      insert into table2 values (6);
      insert into table2 values (7);
      insert into table2 values (9);
    )");

    auto hash_table = buildPerfect("table1", "nums1", "table2", "nums2");
    EXPECT_EQ(hash_table->getHashType(), HashType::OneToOne);

    auto s2 = hash_table->toSet(g_device_type, 0);

    EXPECT_EQ(s1, s2);

    sql(R"(
      drop table if exists table1;
      drop table if exists table2;
    )");
  }
}

TEST_F(Build, PerfectOneToMany1) {
  for (auto dt : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    SKIP_NO_GPU();
    g_device_type = dt;

    JoinHashTableCacheInvalidator::invalidateCaches();

    // | perfect one-to-many | offsets 0 2 4 6 8 | counts 2 2 2 2 2 | payloads 0 5 1 6 2 7
    // 3 8 4 9 |
    const DecodedJoinHashBufferSet s1 = {
        {{0}, {0, 5}}, {{1}, {1, 6}}, {{2}, {2, 7}}, {{3}, {3, 8}}, {{4}, {4, 9}}};

    sql(R"(
      drop table if exists table1;
      drop table if exists table2;

      create table table1 (nums1 integer);
      create table table2 (nums2 integer);

      insert into table1 values (1);
      insert into table1 values (8);

      insert into table2 values (0);
      insert into table2 values (1);
      insert into table2 values (2);
      insert into table2 values (3);
      insert into table2 values (4);
      insert into table2 values (0);
      insert into table2 values (1);
      insert into table2 values (2);
      insert into table2 values (3);
      insert into table2 values (4);
    )");

    auto hash_table = buildPerfect("table1", "nums1", "table2", "nums2");
    EXPECT_EQ(hash_table->getHashType(), HashType::OneToMany);

    auto s2 = hash_table->toSet(g_device_type, 0);

    EXPECT_EQ(s1, s2);

    sql(R"(
      drop table if exists table1;
      drop table if exists table2;
    )");
  }
}

TEST_F(Build, PerfectOneToMany2) {
  for (auto dt : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    SKIP_NO_GPU();
    g_device_type = dt;

    JoinHashTableCacheInvalidator::invalidateCaches();

    // | perfect one-to-many | offsets 0 * 2 4 6 | counts 2 * 2 2 2 | payloads 0 4 1 5 2 6
    // 3 7 |
    const DecodedJoinHashBufferSet s1 = {
        {{0}, {0, 4}}, {{2}, {1, 5}}, {{3}, {2, 6}}, {{4}, {3, 7}}};

    sql(R"(
      drop table if exists table1;
      drop table if exists table2;

      create table table1 (nums1 integer);
      create table table2 (nums2 integer);

      insert into table1 values (1);
      insert into table1 values (8);

      insert into table2 values (0);
      insert into table2 values (2);
      insert into table2 values (3);
      insert into table2 values (4);
      insert into table2 values (0);
      insert into table2 values (2);
      insert into table2 values (3);
      insert into table2 values (4);
    )");

    auto hash_table = buildPerfect("table1", "nums1", "table2", "nums2");
    EXPECT_EQ(hash_table->getHashType(), HashType::OneToMany);

    auto s2 = hash_table->toSet(g_device_type, 0);

    EXPECT_EQ(s1, s2);

    sql(R"(
      drop table if exists table1;
      drop table if exists table2;
    )");
  }
}

TEST_F(Build, detectProperJoinQual) {
  auto catalog = QR::get()->getCatalog();
  CHECK(catalog);

  auto executor = Executor::getExecutor(catalog->getCurrentDB().dbId).get();
  CHECK(executor);

  for (auto dt : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    SKIP_NO_GPU();
    g_device_type = dt;

    JoinHashTableCacheInvalidator::invalidateCaches();

    // | perfect one-to-many | offsets 0 2 4 6 8 | counts 2 2 2 2 2 | payloads 0 5 1 6 2 7
    // 3 8 4 9 |
    const DecodedJoinHashBufferSet s1 = {
        {{0}, {0, 5}}, {{1}, {1, 6}}, {{2}, {2, 7}}, {{3}, {3, 8}}, {{4}, {4, 9}}};

    sql(R"(
      drop table if exists table1;
      drop table if exists table2;

      create table table1 (t11 integer, t12 integer);
      create table table2 (t21 integer, t22 integer);

      insert into table1 values (1, 1);
      insert into table1 values (8, 1);

      insert into table2 values (0, 1);
      insert into table2 values (1, 1);
      insert into table2 values (2, 1);
      insert into table2 values (3, 1);
      insert into table2 values (4, 1);
      insert into table2 values (0, 1);
      insert into table2 values (1, 1);
      insert into table2 values (2, 1);
      insert into table2 values (3, 1);
      insert into table2 values (4, 1);
    )");

    Datum d;
    d.intval = 1;
    SQLTypeInfo ti(kINT, 0, 0, false);
    auto c = std::make_shared<Analyzer::Constant>(ti, false, d);

    // case 1: t12 = 1 AND t11 = t21
    // case 2: 1 = t12 AND t11 = t21
    // case 3: t22 = 1 AND t11 = t21
    // case 4: 1 = t22 AND t11 = t21
    auto t11 = getSyntheticColumnVar("table1", "t11", 0, *catalog);
    auto t21 = getSyntheticColumnVar("table2", "t21", 1, *catalog);
    auto qual2 = std::make_shared<Analyzer::BinOper>(kBOOLEAN, kEQ, kONE, t11, t21);
    auto create_join_qual = [&c, catalog](int case_num) {
      std::shared_ptr<Analyzer::ColumnVar> q1_lhs;
      std::shared_ptr<Analyzer::BinOper> qual1;
      switch (case_num) {
        case 1: {
          q1_lhs = getSyntheticColumnVar("table1", "t12", 0, *catalog);
          qual1 = std::make_shared<Analyzer::BinOper>(kBOOLEAN, kEQ, kONE, c, q1_lhs);
          break;
        }
        case 2: {
          q1_lhs = getSyntheticColumnVar("table1", "t12", 0, *catalog);
          qual1 = std::make_shared<Analyzer::BinOper>(kBOOLEAN, kEQ, kONE, q1_lhs, c);
          break;
        }
        case 3: {
          q1_lhs = getSyntheticColumnVar("table2", "t22", 1, *catalog);
          qual1 = std::make_shared<Analyzer::BinOper>(kBOOLEAN, kEQ, kONE, c, q1_lhs);
          break;
        }
        case 4: {
          q1_lhs = getSyntheticColumnVar("table2", "t22", 1, *catalog);
          qual1 = std::make_shared<Analyzer::BinOper>(kBOOLEAN, kEQ, kONE, q1_lhs, c);
          break;
        }
        default:
          break;
      }
      return qual1;
    };

    for (int i = 1; i <= 4; ++i) {
      auto qual1 = create_join_qual(i);
      std::vector<std::shared_ptr<Analyzer::BinOper>> quals;
      quals.push_back(qual1);
      quals.push_back(qual2);
      auto res = checkProperQualDetection(quals);
      auto hash_table = res.second;
      EXPECT_EQ(hash_table->getHashType(), HashType::OneToMany);
      auto s2 = hash_table->toSet(g_device_type, 0);
      EXPECT_EQ(s1, s2);
      EXPECT_TRUE(!res.first.empty());
    }
    sql(R"(
      drop table if exists table1;
      drop table if exists table2;
    )");
  }
}

TEST_F(Build, KeyedOneToOne) {
  auto catalog = QR::get()->getCatalog();
  CHECK(catalog);

  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  CHECK(executor);

  for (auto dt : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    SKIP_NO_GPU();
    g_device_type = dt;

    JoinHashTableCacheInvalidator::invalidateCaches();

    // | keyed one-to-one | keys * (1,1,1) (3,3,2) (0,0,0) * * |
    const DecodedJoinHashBufferSet s1 = {{{0, 0}, {0}}, {{1, 1}, {1}}, {{3, 3}, {2}}};

    sql(R"(
      drop table if exists table1;
      drop table if exists table2;

      create table table1 (a1 integer, a2 integer);
      create table table2 (b integer);

      insert into table1 values (1, 11);
      insert into table1 values (2, 12);
      insert into table1 values (3, 13);
      insert into table1 values (4, 14);

      insert into table2 values (0);
      insert into table2 values (1);
      insert into table2 values (3);
    )");

    auto a1 = getSyntheticColumnVar("table1", "a1", 0, *catalog);
    auto a2 = getSyntheticColumnVar("table1", "a2", 0, *catalog);
    auto b = getSyntheticColumnVar("table2", "b", 1, *catalog);

    using VE = std::vector<std::shared_ptr<Analyzer::Expr>>;
    auto et1 = std::make_shared<Analyzer::ExpressionTuple>(VE{a1, a2});
    auto et2 = std::make_shared<Analyzer::ExpressionTuple>(VE{b, b});

    // a1 = b and a2 = b
    auto op = std::make_shared<Analyzer::BinOper>(kBOOLEAN, kEQ, kONE, et1, et2);
    auto hash_table = buildKeyed(op);

    EXPECT_EQ(hash_table->getHashType(), HashType::OneToOne);

    auto s2 = hash_table->toSet(g_device_type, 0);

    EXPECT_EQ(s1, s2);

    sql(R"(
      drop table if exists table1;
      drop table if exists table2;
    )");
  }
}

TEST_F(Build, KeyedOneToMany) {
  auto catalog = QR::get()->getCatalog();
  CHECK(catalog);

  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  CHECK(executor);

  for (auto dt : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    SKIP_NO_GPU();
    g_device_type = dt;

    JoinHashTableCacheInvalidator::invalidateCaches();

    // | keyed one-to-many | keys * (1,1) (3,3) (0,0) * * | offsets * 0 1 3 * * | counts *
    // 1 2 1 * * | payloads 1 2 3 0 |
    const DecodedJoinHashBufferSet s1 = {{{0}, {0}}, {{1}, {1}}, {{3}, {2, 3}}};

    sql(R"(
      drop table if exists table1;
      drop table if exists table2;

      create table table1 (a1 integer, a2 integer);
      create table table2 (b integer);

      insert into table1 values (1, 11);
      insert into table1 values (2, 12);
      insert into table1 values (3, 13);
      insert into table1 values (4, 14);

      insert into table2 values (0);
      insert into table2 values (1);
      insert into table2 values (3);
      insert into table2 values (3);
    )");

    auto a1 = getSyntheticColumnVar("table1", "a1", 0, *catalog);
    auto a2 = getSyntheticColumnVar("table1", "a2", 0, *catalog);
    auto b = getSyntheticColumnVar("table2", "b", 1, *catalog);

    using VE = std::vector<std::shared_ptr<Analyzer::Expr>>;
    auto et1 = std::make_shared<Analyzer::ExpressionTuple>(VE{a1, a2});
    auto et2 = std::make_shared<Analyzer::ExpressionTuple>(VE{b, b});

    // a1 = b and a2 = b
    auto op = std::make_shared<Analyzer::BinOper>(kBOOLEAN, kEQ, kONE, et1, et2);
    auto hash_table = buildKeyed(op);

    EXPECT_EQ(hash_table->getHashType(), HashType::OneToMany);

    auto s2 = hash_table->toSet(g_device_type, 0);

    EXPECT_EQ(s1, s2);

    sql(R"(
      drop table if exists table1;
      drop table if exists table2;
    )");
  }
}

TEST_F(Build, GeoOneToMany1) {
  auto catalog = QR::get()->getCatalog();
  CHECK(catalog);

  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  CHECK(executor);

  for (auto dt : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    SKIP_NO_GPU();
    g_device_type = dt;

    JoinHashTableCacheInvalidator::invalidateCaches();

    // | geo one-to-many | keys * (0,2) * * * (1,1) * * * (0,1) (2,1) (2,0) (2,2) (1,2)
    // (0,0) * * (1,0) | offsets * 0 * * * 1 * * * 5 7 9 10 11 13 * * 14 | counts * 1 * *
    // * 4 * * * 2 2 1 1 2 1 * * 2 | payloads 2 0 2 1 3 0 2 1 3 1 3 2 3 0 0 1 |
    // TODO: Fixup above comment to match below
    const DecodedJoinHashBufferSet s1 = {
        {{0}, {0}},    {{0}, {0, 2}}, {{0}, {2}},    {{1}, {0}},          {{1}, {0, 2}},
        {{1}, {2}},    {{2}, {0}},    {{2}, {0, 2}}, {{2}, {2}},          {{3}, {0}},
        {{3}, {0, 2}}, {{3}, {2}},    {{4}, {0, 1}}, {{4}, {0, 1, 2, 3}}, {{4}, {2, 3}},
        {{5}, {1}},    {{5}, {1, 3}}, {{5}, {3}},    {{6}, {1}},          {{6}, {1, 3}},
        {{6}, {3}},    {{7}, {1}},    {{7}, {1, 3}}, {{7}, {3}},          {{8}, {1}},
        {{8}, {1, 3}}, {{8}, {3}}};

    sql(R"(
      drop table if exists my_points;
      drop table if exists my_grid;

      create table my_points (locations geometry(point, 4326) encoding none);
      create table my_grid (cells geometry(multipolygon, 4326) encoding none);

      insert into my_points values ('point(5 5)');
      insert into my_points values ('point(5 25)');
      insert into my_points values ('point(10 5)');

      insert into my_grid values ('multipolygon(((0 0,1 0,1 1,0 1,0 0)))');
      insert into my_grid values ('multipolygon(((1 0,2 0,2 1,1 1,1 0)))');
      insert into my_grid values ('multipolygon(((0 1,1 1,1 2,0 2,0 1)))');
      insert into my_grid values ('multipolygon(((1 1,2 1,2 2,1 2,1 1)))');
    )");

    auto a1 = getSyntheticColumnVar("my_points", "locations", 0, *catalog);
    auto a2 = getSyntheticColumnVar("my_grid", "cells", 1, *catalog);

    auto op =
        std::make_shared<Analyzer::BinOper>(kBOOLEAN, kBBOX_INTERSECT, kONE, a1, a2);

    auto memory_level =
        (g_device_type == ExecutorDeviceType::CPU ? Data_Namespace::CPU_LEVEL
                                                  : Data_Namespace::GPU_LEVEL);
    ColumnCacheMap column_cache;

    auto hash_table =
        HashJoin::getSyntheticInstance(op,
                                       memory_level,
                                       HashType::OneToMany,
                                       executor->getAvailableDevicesToProcessQuery(),
                                       column_cache,
                                       executor.get());

    EXPECT_EQ(hash_table->getHashType(), HashType::OneToMany);

    auto s2 = hash_table->toSet(g_device_type, 0);

    EXPECT_EQ(s1, s2);

    sql(R"(
      drop table if exists table1;
      drop table if exists table2;
    )");
  }
}

TEST_F(Build, GeoOneToMany2) {
  auto catalog = QR::get()->getCatalog();
  CHECK(catalog);

  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  CHECK(executor);

  for (auto dt : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    SKIP_NO_GPU();
    g_device_type = dt;

    JoinHashTableCacheInvalidator::invalidateCaches();

    // | geo one-to-many | keys (11,0) (1,1) * * * * (0,0) * (10,0) (10,1) * (1,0) *
    // (11,1) * (0,1) | offsets 0 1 * * * * 2 * 3 4 * 5 * 6 * 7 | counts 1 1 * * * * 1 * 1
    // 1 * 1 * 1 * 1 | payloads 1 0 0 1 1 0 1 0 |
    const DecodedJoinHashBufferSet s1 = {
        {{0}, {0}}, {{1}, {0}}, {{10}, {1}}, {{11}, {1}}};

    sql(R"(
      drop table if exists my_points;
      drop table if exists my_grid;

      create table my_points (locations geometry(point, 4326) encoding none);
      create table my_grid (cells geometry(multipolygon, 4326) encoding none);

      insert into my_points values ('point(5 5)');
      insert into my_points values ('point(5 25)');
      insert into my_points values ('point(10 5)');

      insert into my_grid values ('multipolygon(((0 0,10 0,10 10,0 10,0 0)))');
      insert into my_grid values ('multipolygon(((100 0,110 0,110 10,100 10,100 0)))');
    )");

    auto a1 = getSyntheticColumnVar("my_points", "locations", 0, *catalog);
    auto a2 = getSyntheticColumnVar("my_grid", "cells", 1, *catalog);

    auto op =
        std::make_shared<Analyzer::BinOper>(kBOOLEAN, kBBOX_INTERSECT, kONE, a1, a2);

    auto memory_level =
        (g_device_type == ExecutorDeviceType::CPU ? Data_Namespace::CPU_LEVEL
                                                  : Data_Namespace::GPU_LEVEL);
    ColumnCacheMap column_cache;

    auto hash_table =
        HashJoin::getSyntheticInstance(op,
                                       memory_level,
                                       HashType::OneToMany,
                                       executor->getAvailableDevicesToProcessQuery(),
                                       column_cache,
                                       executor.get());

    EXPECT_EQ(hash_table->getHashType(), HashType::OneToMany);

    auto s2 = hash_table->toSet(g_device_type, 0);

    EXPECT_EQ(s1, s2);

    sql(R"(
      drop table if exists table1;
      drop table if exists table2;
    )");
  }
}

TEST_F(MultiFragmentTest, PerfectOneToOne) {
  for (auto dt : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    SKIP_NO_GPU();
    g_device_type = dt;

    JoinHashTableCacheInvalidator::invalidateCaches();

    sql(R"(
      drop table if exists table1;
      drop table if exists table2;

      create table table1 (nums1 integer);
      create table table2 (nums2 integer);

      insert into table1 values (1);
      insert into table1 values (7);

      insert into table2 values (0);
      insert into table2 values (1);
      insert into table2 values (2);
      insert into table2 values (3);
      insert into table2 values (4);
      insert into table2 values (5);
      insert into table2 values (6);
      insert into table2 values (7);
      insert into table2 values (8);
      insert into table2 values (9);
    )");

    sql(R"(
      drop table if exists table3;
      drop table if exists table4;

      create table table3 (nums3 integer) with (fragment_size = 3);
      create table table4 (nums4 integer) with (fragment_size = 3);

      insert into table3 values (1);
      insert into table3 values (7);

      insert into table4 values (0);
      insert into table4 values (1);
      insert into table4 values (2);
      insert into table4 values (3);
      insert into table4 values (4);
      insert into table4 values (5);
      insert into table4 values (6);
      insert into table4 values (7);
      insert into table4 values (8);
      insert into table4 values (9);
    )");

    auto hash_table1 = buildPerfect("table1", "nums1", "table2", "nums2");
    EXPECT_EQ(hash_table1->getHashType(), HashType::OneToOne);

    auto hash_table2 = buildPerfect("table3", "nums3", "table4", "nums4");
    EXPECT_EQ(hash_table2->getHashType(), HashType::OneToOne);

    // | perfect one-to-one | payloads 0 1 2 3 4 5 6 7 8 9 |
    auto s1 = hash_table1->toSet(g_device_type, 0);
    auto s2 = hash_table2->toSet(g_device_type, 0);
    EXPECT_EQ(s1, s2);

    sql(R"(
      drop table if exists table1;
      drop table if exists table2;
      drop table if exists table3;
      drop table if exists table4;
    )");
  }
}

TEST_F(MultiFragmentTest, PerfectOneToMany) {
  for (auto dt : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    SKIP_NO_GPU();
    g_device_type = dt;

    JoinHashTableCacheInvalidator::invalidateCaches();

    sql(R"(
      drop table if exists table1;
      drop table if exists table2;

      create table table1 (nums1 integer);
      create table table2 (nums2 integer);

      insert into table1 values (1);
      insert into table1 values (7);

      insert into table2 values (0);
      insert into table2 values (1);
      insert into table2 values (2);
      insert into table2 values (3);
      insert into table2 values (4);
      insert into table2 values (5);
      insert into table2 values (6);
      insert into table2 values (7);
      insert into table2 values (8);
      insert into table2 values (9);
      insert into table2 values (9);
    )");

    sql(R"(
      drop table if exists table3;
      drop table if exists table4;

      create table table3 (nums3 integer) with (fragment_size = 3);
      create table table4 (nums4 integer) with (fragment_size = 3);

      insert into table3 values (1);
      insert into table3 values (7);

      insert into table4 values (0);
      insert into table4 values (1);
      insert into table4 values (2);
      insert into table4 values (3);
      insert into table4 values (4);
      insert into table4 values (5);
      insert into table4 values (6);
      insert into table4 values (7);
      insert into table4 values (8);
      insert into table4 values (9);
      insert into table4 values (9);
    )");

    auto hash_table1 = buildPerfect("table1", "nums1", "table2", "nums2");
    EXPECT_EQ(hash_table1->getHashType(), HashType::OneToMany);

    auto hash_table2 = buildPerfect("table3", "nums3", "table4", "nums4");
    EXPECT_EQ(hash_table2->getHashType(), HashType::OneToMany);

    // | perfect one-to-many | offsets 0 1 2 3 4 5 6 7 8 9 | counts 1 1 1 1 1 1 1 1 1 2 |
    // payloads 0 1 2 3 4 5 6 7 8 9 10 |
    auto s1 = hash_table1->toSet(g_device_type, 0);
    auto s2 = hash_table2->toSet(g_device_type, 0);
    EXPECT_EQ(s1, s2);

    sql(R"(
      drop table if exists table1;
      drop table if exists table2;
      drop table if exists table3;
      drop table if exists table4;
    )");
  }
}

TEST_F(MultiFragmentTest, KeyedOneToOne) {
  auto catalog = QR::get()->getCatalog();
  CHECK(catalog);

  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  CHECK(executor);

  for (auto dt : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    SKIP_NO_GPU();
    g_device_type = dt;

    JoinHashTableCacheInvalidator::invalidateCaches();

    sql(R"(
      drop table if exists table1;
      drop table if exists table2;

      create table table1 (a1 integer, a2 integer);
      create table table2 (b integer);

      insert into table1 values (1, 11);
      insert into table1 values (2, 12);
      insert into table1 values (3, 13);
      insert into table1 values (4, 14);

      insert into table2 values (0);
      insert into table2 values (1);
      insert into table2 values (3);
    )");

    auto a1 = getSyntheticColumnVar("table1", "a1", 0, *catalog);
    auto a2 = getSyntheticColumnVar("table1", "a2", 0, *catalog);
    auto b = getSyntheticColumnVar("table2", "b", 1, *catalog);

    using VE = std::vector<std::shared_ptr<Analyzer::Expr>>;
    auto et1 = std::make_shared<Analyzer::ExpressionTuple>(VE{a1, a2});
    auto et2 = std::make_shared<Analyzer::ExpressionTuple>(VE{b, b});

    // a1 = b and a2 = b
    auto op = std::make_shared<Analyzer::BinOper>(kBOOLEAN, kEQ, kONE, et1, et2);
    auto hash_table1 = buildKeyed(op);
    auto baseline = std::dynamic_pointer_cast<BaselineJoinHashTable>(hash_table1);
    CHECK(baseline);
    EXPECT_EQ(hash_table1->getHashType(), HashType::OneToOne);

    sql(R"(
      drop table if exists table3;
      drop table if exists table4;

      create table table3 (a1 integer, a2 integer) with (fragment_size = 1);
      create table table4 (b integer) with (fragment_size = 1);

      insert into table3 values (1, 11);
      insert into table3 values (2, 12);
      insert into table3 values (3, 13);
      insert into table3 values (4, 14);

      insert into table4 values (0);
      insert into table4 values (1);
      insert into table4 values (3);
    )");

    a1 = getSyntheticColumnVar("table3", "a1", 0, *catalog);
    a2 = getSyntheticColumnVar("table3", "a2", 0, *catalog);
    b = getSyntheticColumnVar("table4", "b", 1, *catalog);

    et1 = std::make_shared<Analyzer::ExpressionTuple>(VE{a1, a2});
    et2 = std::make_shared<Analyzer::ExpressionTuple>(VE{b, b});

    // a1 = b and a2 = b
    op = std::make_shared<Analyzer::BinOper>(kBOOLEAN, kEQ, kONE, et1, et2);
    auto hash_table2 = buildKeyed(op);
    EXPECT_EQ(hash_table2->getHashType(), HashType::OneToOne);

    auto const s1 = hash_table1->toSet(g_device_type, 0);
    auto const s2 = hash_table2->toSet(g_device_type, 0);

    EXPECT_EQ(s1, s2);

    sql(R"(
      drop table if exists table1;
      drop table if exists table2;
      drop table if exists table3;
      drop table if exists table4;
    )");
  }
}

TEST_F(MultiFragmentTest, KeyedOneToMany) {
  auto catalog = QR::get()->getCatalog();
  CHECK(catalog);

  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  CHECK(executor);

  for (auto dt : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    SKIP_NO_GPU();
    g_device_type = dt;

    JoinHashTableCacheInvalidator::invalidateCaches();

    sql(R"(
      drop table if exists table1;
      drop table if exists table2;

      create table table1 (a1 integer, a2 integer);
      create table table2 (b integer);

      insert into table1 values (1, 11);
      insert into table1 values (2, 12);
      insert into table1 values (3, 13);
      insert into table1 values (4, 14);

      insert into table2 values (0);
      insert into table2 values (1);
      insert into table2 values (3);
      insert into table2 values (3);
    )");

    auto a1 = getSyntheticColumnVar("table1", "a1", 0, *catalog);
    auto a2 = getSyntheticColumnVar("table1", "a2", 0, *catalog);
    auto b = getSyntheticColumnVar("table2", "b", 1, *catalog);

    using VE = std::vector<std::shared_ptr<Analyzer::Expr>>;
    auto et1 = std::make_shared<Analyzer::ExpressionTuple>(VE{a1, a2});
    auto et2 = std::make_shared<Analyzer::ExpressionTuple>(VE{b, b});

    // a1 = b and a2 = b
    auto op = std::make_shared<Analyzer::BinOper>(kBOOLEAN, kEQ, kONE, et1, et2);
    auto hash_table1 = buildKeyed(op);
    EXPECT_EQ(hash_table1->getHashType(), HashType::OneToMany);

    sql(R"(
      drop table if exists table3;
      drop table if exists table4;

      create table table3 (a1 integer, a2 integer) with (fragment_size = 1);
      create table table4 (b integer) with (fragment_size = 1);

      insert into table3 values (1, 11);
      insert into table3 values (2, 12);
      insert into table3 values (3, 13);
      insert into table3 values (4, 14);

      insert into table4 values (0);
      insert into table4 values (1);
      insert into table4 values (3);
      insert into table4 values (3);
    )");

    a1 = getSyntheticColumnVar("table3", "a1", 0, *catalog);
    a2 = getSyntheticColumnVar("table3", "a2", 0, *catalog);
    b = getSyntheticColumnVar("table4", "b", 1, *catalog);

    using VE = std::vector<std::shared_ptr<Analyzer::Expr>>;
    et1 = std::make_shared<Analyzer::ExpressionTuple>(VE{a1, a2});
    et2 = std::make_shared<Analyzer::ExpressionTuple>(VE{b, b});

    // a1 = b and a2 = b
    op = std::make_shared<Analyzer::BinOper>(kBOOLEAN, kEQ, kONE, et1, et2);
    auto hash_table2 = buildKeyed(op);
    EXPECT_EQ(hash_table2->getHashType(), HashType::OneToMany);

    //
    auto s1 = hash_table1->toSet(g_device_type, 0);
    auto s2 = hash_table2->toSet(g_device_type, 0);

    EXPECT_EQ(s1, s2);

    sql(R"(
      drop table if exists table1;
      drop table if exists table2;
      drop table if exists table3;
      drop table if exists table4;
    )");
  }
}

TEST(JoinColumnFetch, PhysicalAndGroupedBuilds) {
  ScopeGuard restore = [parallel = g_enable_parallel_join_column_fetch,
                        pipeline = g_enable_result_reduction_pipeline,
                        reorder = g_from_table_reordering,
                        threshold = g_trivial_loop_join_threshold,
                        ht_cache = g_use_hashtable_cache,
                        rs_cache = g_use_query_resultset_cache,
                        retry = g_allow_cpu_retry,
                        step_retry = g_allow_query_step_cpu_retry] {
    g_enable_parallel_join_column_fetch = parallel;
    g_enable_result_reduction_pipeline = pipeline;
    g_from_table_reordering = reorder;
    g_trivial_loop_join_threshold = threshold;
    g_use_hashtable_cache = ht_cache;
    g_use_query_resultset_cache = rs_cache;
    g_allow_cpu_retry = retry;
    g_allow_query_step_cpu_retry = step_retry;
  };
  g_allow_cpu_retry = g_allow_query_step_cpu_retry = false;
  g_use_query_resultset_cache = g_use_hashtable_cache = false;
  g_from_table_reordering = false;
  g_trivial_loop_join_threshold = 1;

  const auto qr = QR::get();
  auto drop = [&] {
    qr->runDDLStatement("DROP TABLE IF EXISTS jcf_left;");
    qr->runDDLStatement("DROP TABLE IF EXISTS jcf_right;");
  };
  drop();
  ScopeGuard cleanup = drop;
  for (const std::string name : {"jcf_left", "jcf_right"}) {
    qr->runDDLStatement("CREATE TABLE " + name +
                        "(k INT, x INT, v INT) WITH (fragment_size=2);");
  }
  qr->runSQL(
      "INSERT INTO jcf_left VALUES "
      "(1,4,10),(1,5,20),(2,4,30),(9,9,40),(1,4,50),(2,6,60);",
      ExecutorDeviceType::CPU);
  qr->runSQL("INSERT INTO jcf_right VALUES (1,4,2),(1,4,3),(1,5,7),(2,4,11),(2,7,13);",
             ExecutorDeviceType::CPU);
  using Rows = std::multiset<std::pair<int64_t, int64_t>>;
  for (const auto dt : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    SKIP_NO_GPU();
    for (bool pipeline : {false, true}) {
      g_enable_result_reduction_pipeline = pipeline;
      for (bool parallel : {false, true}) {
        g_enable_parallel_join_column_fetch = parallel;
        EXPECT_EQ(parallel,
                  can_fetch_join_columns_in_parallel({1, 1}, Data_Namespace::GPU_LEVEL));
        EXPECT_FALSE(
            can_fetch_join_columns_in_parallel({1, -1}, Data_Namespace::GPU_LEVEL));
        EXPECT_FALSE(
            can_fetch_join_columns_in_parallel({1, 1}, Data_Namespace::CPU_LEVEL));
        for (const bool grouped : {false, true}) {
          SCOPED_TRACE(::testing::Message()
                       << dt << " pipeline=" << pipeline << " parallel=" << parallel
                       << " grouped=" << grouped);
          const std::string build =
              grouped ? "(SELECT k,x,SUM(v) v FROM jcf_right GROUP BY k,x)" : "jcf_right";
          const auto rs = qr->runSQL("SELECT l.v,r.v FROM jcf_left l JOIN " + build +
                                         " r ON l.k=r.k AND l.x=r.x;",
                                     dt,
                                     true,
                                     false);
          ASSERT_EQ(dt, rs->getDeviceType());
          Rows actual;
          for (size_t i = 0; i < rs->rowCount(); ++i) {
            const auto row = rs->getNextRow(true, false);
            ASSERT_EQ(2u, row.size());
            actual.emplace(v<int64_t>(row[0]), v<int64_t>(row[1]));
          }
          const Rows expected =
              grouped ? Rows{{10, 5}, {20, 7}, {30, 11}, {50, 5}}
                      : Rows{{10, 2}, {10, 3}, {20, 7}, {30, 11}, {50, 2}, {50, 3}};
          EXPECT_EQ(expected, actual);
        }
      }
    }
  }
}

TEST_F(Other, Regression) {
  sql(R"(
      drop table if exists table_a;
      drop table if exists table_b;

      CREATE TABLE table_a (
        Small_int SMALLINT,
        dest_state TEXT ENCODING DICT,
        lines geometry(linestring, 4326)
      );
      CREATE TABLE table_b (
        Small_int SMALLINT,
        dest_state TEXT ENCODING DICT,
        lines geometry(linestring, 4326)
      );
      INSERT INTO table_a VALUES (1, 'testa_1', 'LINESTRING (30 10, 10 30, 40 40)');
      INSERT INTO table_a VALUES (1, 'testa_2', 'LINESTRING (30 10, 10 30, 40 40)');
      INSERT INTO table_b VALUES (1, 'testb_1', 'LINESTRING (30 10, 10 30, 40 40)');
      INSERT INTO table_b VALUES (2, 'testb_2', 'LINESTRING (30 10, 10 30, 40 40)');
    )");

  EXPECT_THROW(sql(R"(
        SELECT table_a.dest_state AS key0 FROM table_a, table_b WHERE (table_b.dest_state = table_a.Small_int) GROUP BY key0 LIMIT 1000000;
      )"),
               std::runtime_error);

  sql(R"(
      drop table if exists table_a;
      drop table if exists table_b;
    )");
}

int main(int argc, char** argv) {
  ::g_enable_bbox_intersect_hashjoin = true;
  TestHelpers::init_logger_stderr_only(argc, argv);
  testing::InitGoogleTest(&argc, argv);

  QR::init(BASE_PATH);
  auto executor = Executor::getExecutor(Executor::UNITARY_EXECUTOR_ID);
  CHECK(executor);
  if (QR::get()->gpusPresent()) {
    executor->initializeCudaAllocator();
  }

  int err{0};
  try {
    err = RUN_ALL_TESTS();
  } catch (const std::exception& e) {
    LOG(ERROR) << e.what();
  }
  if (QR::get()->gpusPresent()) {
    executor->clearCudaAllocator();
  }
  QR::reset();
  return err;
}
