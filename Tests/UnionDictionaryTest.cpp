/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "QueryEngine/Execute.h"
#include "QueryEngine/StringDictionaryTranslationMgr.h"
#include "QueryRunner/QueryRunner.h"
#include "Shared/scope.h"
#include "Tests/TestHelpers.h"

extern bool g_enable_union;
extern bool g_allow_cpu_retry;
extern bool g_allow_query_step_cpu_retry;
extern bool g_enable_columnar_output;
extern bool g_use_query_resultset_cache;
extern bool g_enable_result_reduction_pipeline;

namespace {
using QR = QueryRunner::QueryRunner;
using Cell = std::optional<std::string>;
using Rows = std::vector<std::vector<Cell>>;
using RawIds = std::vector<std::pair<int64_t, int64_t>>;

auto query(const std::string& sql) {
  return QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
}

Rows values(const ResultSet& result) {
  Rows rows;
  for (size_t i = 0; i < result.rowCount(); ++i) {
    const auto row = result.getNextRow(true, false);
    auto& out = rows.emplace_back();
    for (size_t j = 0; j < result.colCount(); ++j) {
      const auto& tv = row.at(j);
      if (result.getColType(j).is_string()) {
        const auto ns = TestHelpers::v<NullableString>(tv);
        const auto* str = boost::get<std::string>(&ns);
        out.push_back(str ? Cell{*str} : std::nullopt);
      } else {
        out.emplace_back(std::to_string(TestHelpers::v<int64_t>(tv)));
      }
    }
  }
  std::sort(rows.begin(), rows.end());
  return rows;
}

RawIds raw_ids(const std::string& table) {
  const auto result = query("SELECT k,d FROM " + table + ";");
  RawIds rows;
  for (size_t i = 0; i < result->rowCount(); ++i) {
    const auto row = result->getNextRow(false, false);
    rows.emplace_back(TestHelpers::v<int64_t>(row.at(0)),
                      TestHelpers::v<int64_t>(row.at(1)));
  }
  std::sort(rows.begin(), rows.end());
  return rows;
}

class UnionDictionaryTest : public ::testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    g_enable_union = true;
    g_enable_columnar_output = GetParam();
    g_use_query_resultset_cache = false;
    for (const std::string table : {"ud_left", "ud_right"}) {
      QR::get()->runDDLStatement("DROP TABLE IF EXISTS " + table + ";");
      QR::get()->runDDLStatement("CREATE TABLE " + table +
                                 "(k INT, txt TEXT ENCODING NONE,"
                                 " d TEXT ENCODING DICT(32), tail TEXT ENCODING NONE);");
    }
    query(
        "INSERT INTO ud_left VALUES (1,'one','red','a'),(2,'two','blue','bb'),"
        "(3,'three',NULL,'ccc');");
    query(
        "INSERT INTO ud_right VALUES (4,'four','blue','dddd'),(5,'five','red','e'),"
        "(6,'six','green','ff'),(7,'six','green','ff');");
  }
  void TearDown() override {
    g_enable_union = saved_union_;
    g_enable_columnar_output = saved_columnar_;
    g_use_query_resultset_cache = saved_result_cache_;
    QR::get()->runDDLStatement("DROP TABLE ud_right;");
    QR::get()->runDDLStatement("DROP TABLE ud_left;");
  }
  void check_union(const std::string& projection, Rows expected) {
    const auto left = raw_ids("ud_left");
    const auto right = raw_ids("ud_right");
    ASSERT_EQ(left.size(), size_t(3));
    ASSERT_EQ(right.size(), size_t(4));
    ASSERT_NE(left[0].second, right[1].second);  // 'red'
    ASSERT_NE(left[1].second, right[0].second);  // 'blue'
    const auto left_sql = "SELECT k,txt,d,tail FROM ud_left;";
    const auto right_sql = "SELECT k,txt,d,tail FROM ud_right;";
    const auto left_rows = values(*query(left_sql));
    const auto right_rows = values(*query(right_sql));
    std::sort(expected.begin(), expected.end());
    // Repeat the same query, then change which dictionary owns the result.
    for (bool reverse : {false, false, true}) {
      const auto sql = "SELECT " + projection +
                       (reverse ? " FROM ud_right" : " FROM ud_left") +
                       " UNION ALL SELECT " + projection +
                       (reverse ? " FROM ud_left;" : " FROM ud_right;");
      SCOPED_TRACE(sql);
      const auto result = query(sql);
      const auto& qmd = result->getQueryMemDesc();
      const bool multi_slot = result->getColType(0).is_string();
      const auto& slots = qmd.getColSlotContext();
      EXPECT_EQ(multi_slot ? 2u : 1u, slots.getSlotsForCol(0).size());
      EXPECT_EQ(multi_slot ? 2u : 1u, slots.getSlotsForCol(1).front());
      if (multi_slot && result->colCount() == 3) {
        EXPECT_EQ(2u, slots.getSlotsForCol(2).size());
      } else if (!multi_slot) {
        EXPECT_EQ(GetParam(), qmd.didOutputColumnar());
      }
      ASSERT_GT(result->getLazyFetchInfo().size(), 1u);
      EXPECT_FALSE(result->getLazyFetchInfo()[1].is_lazily_fetched);
      EXPECT_EQ(expected, values(*result));
      EXPECT_EQ(left_rows, values(*query(left_sql)));
      EXPECT_EQ(right_rows, values(*query(right_sql)));
      EXPECT_EQ(left, raw_ids("ud_left"));
      EXPECT_EQ(right, raw_ids("ud_right"));
    }
  }

 private:
  const bool saved_union_ = g_enable_union;
  const bool saved_columnar_ = g_enable_columnar_output;
  const bool saved_result_cache_ = g_use_query_resultset_cache;
};

TEST_P(UnionDictionaryTest, DictAfterUnencodedText) {
  check_union("txt,d",
              {{"one", "red"},
               {"two", "blue"},
               {"three", std::nullopt},
               {"four", "blue"},
               {"five", "red"},
               {"six", "green"},
               {"six", "green"}});
}

TEST_P(UnionDictionaryTest, DictBetweenVariableLengthTargets) {
  check_union("txt,d,tail",
              {{"one", "red", "a"},
               {"two", "blue", "bb"},
               {"three", std::nullopt, "ccc"},
               {"four", "blue", "dddd"},
               {"five", "red", "e"},
               {"six", "green", "ff"},
               {"six", "green", "ff"}});
}

TEST_P(UnionDictionaryTest, NonFirstFixedWidthTarget) {
  check_union("k,d",
              {{"1", "red"},
               {"2", "blue"},
               {"3", std::nullopt},
               {"4", "blue"},
               {"5", "red"},
               {"6", "green"},
               {"7", "green"}});
}

TEST_P(UnionDictionaryTest, SharedDictionaryNeedsNoTranslation) {
  const auto before = raw_ids("ud_left");
  EXPECT_EQ((Rows{{std::nullopt}, {std::nullopt}, {"blue"}, {"blue"}, {"red"}, {"red"}}),
            values(*query("SELECT d FROM ud_left UNION ALL SELECT d FROM ud_left;")));
  EXPECT_EQ(before, raw_ids("ud_left"));
}

TEST_P(UnionDictionaryTest, ProjectFromAggregateOnlyInput) {
  ScopeGuard restore = [saved = g_enable_result_reduction_pipeline] {
    g_enable_result_reduction_pipeline = saved;
  };
  for (bool pipeline : {false, true}) {
    SCOPED_TRACE(pipeline);
    g_enable_result_reduction_pipeline = pipeline;
    const auto result = query(
        "SELECT mx,mn+1 FROM "
        "(SELECT MAX(k) mx,MIN(k) mn FROM ud_right) a;");
    EXPECT_EQ((Rows{{"7", "5"}}), values(*result));
    const auto& fetch = result->getLazyFetchInfo();
    ASSERT_EQ(2u, fetch.size());
    EXPECT_EQ(!pipeline, fetch.front().is_lazily_fetched);
  }
}

TEST_P(UnionDictionaryTest, DefaultTemporaryRangeUsesObservedDictionaryIds) {
  ScopeGuard restore = [saved = g_enable_result_reduction_pipeline] {
    g_enable_result_reduction_pipeline = saved;
  };
  g_enable_result_reduction_pipeline = false;
  const auto ids = raw_ids("ud_left");
  ASSERT_EQ(3u, ids.size());
  ASSERT_NE(ids[0].second, ids[1].second);
  const auto rows = query("SELECT d FROM ud_left WHERE k=2;");
  ASSERT_EQ(1u, rows->rowCount());
  const auto ti = rows->getColType(0);
  ASSERT_TRUE(ti.is_dict_encoded_string());
  InputTableInfo table{{0, -1}, {}};
  auto& fragment = table.info.fragments.emplace_back();
  fragment.resultSet = rows.get();
  fragment.resultSetMutex = std::make_shared<std::mutex>();
  const Analyzer::ColumnVar column(ti, {0, -1, 0}, 0);
  const auto range = getExpressionRange(&column, {table}, QR::get()->getExecutor().get());
  ASSERT_EQ(ExpressionRangeType::Integer, range.getType());
  EXPECT_EQ(ids[1].second, range.getIntMin());
  EXPECT_EQ(ids[1].second, range.getIntMax());
}

TEST_P(UnionDictionaryTest, RawDictionaryGroupsCoverBothUnionArms) {
  ScopeGuard restore = [saved = g_enable_result_reduction_pipeline] {
    g_enable_result_reduction_pipeline = saved;
  };
  g_enable_result_reduction_pipeline = false;
  for (const std::string table : {"ud_groups1", "ud_groups2"}) {
    QR::get()->runDDLStatement("CREATE TABLE " + table +
                               "(id INT,v TEXT NOT NULL ENCODING DICT(32)) "
                               "WITH (fragment_size=2);");
  }
  ScopeGuard drop = [] {
    QR::get()->runDDLStatement("DROP TABLE ud_groups2;");
    QR::get()->runDDLStatement("DROP TABLE ud_groups1;");
  };
  query("INSERT INTO ud_groups1 VALUES (1,'x'),(1,'y'),(1,''),(1,'x');");
  query("INSERT INTO ud_groups2 VALUES (2,'kb'),(2,'ka'),(2,'');");
  const std::string arms = "SELECT v FROM ud_groups1 UNION ALL SELECT v FROM ud_groups2";
  const auto rows = query(arms + ";");
  ASSERT_EQ(7u, rows->rowCount());
  ASSERT_EQ(1u, rows->colCount());
  const auto ti = rows->getColType(0);
  ASSERT_TRUE(ti.is_dict_encoded_string());

  // Check the materialized input's key domain before using it to size a group.
  InputTableInfo table{{0, -1}, {}};
  auto& fragment = table.info.fragments.emplace_back();
  fragment.resultSet = rows.get();
  fragment.resultSetMutex = std::make_shared<std::mutex>();
  const Analyzer::ColumnVar column(ti, {0, -1, 0}, 0);
  const auto range = getExpressionRange(&column, {table}, QR::get()->getExecutor().get());
  ASSERT_EQ(ExpressionRangeType::Integer, range.getType());
  auto* proxy = rows->getStringDictionaryProxy(ti.getStringDictKey());
  ASSERT_NE(nullptr, proxy);
  rows->moveToBegin();
  std::map<std::string, size_t> seen;
  for (size_t i = 0; i < 7; ++i) {
    const auto row = rows->getNextRow(false, false);
    ASSERT_EQ(1u, row.size());
    const auto id = TestHelpers::v<int64_t>(row.front());
    if (id == inline_int_null_val(ti)) {
      ASSERT_TRUE(range.hasNulls());
      ASSERT_TRUE(rows->getTargetInfos().at(0).is_stored_notnull_dictionary);
      ++seen[""];
    } else {
      ASSERT_GE(id, range.getIntMin());
      ASSERT_LE(id, range.getIntMax());
      ASSERT_TRUE(proxy->canDecodeStringId(id));
      ++seen[proxy->getString(id)];
    }
  }
  const decltype(seen) expected{{"", 2}, {"ka", 1}, {"kb", 1}, {"x", 2}, {"y", 1}};
  ASSERT_EQ(expected, seen);

  const auto groups =
      query("SELECT u.v,COUNT(*) AS c FROM (" + arms + ") u GROUP BY u.v ORDER BY u.v;");
  for (const auto& [want, count] : expected) {
    const auto row = groups->getNextRow(true, false);
    ASSERT_EQ(2u, row.size());
    const auto text = TestHelpers::v<NullableString>(row[0]);
    const auto* value = boost::get<std::string>(&text);
    ASSERT_NE(nullptr, value);
    EXPECT_EQ(want, *value);
    EXPECT_EQ(static_cast<int64_t>(count), TestHelpers::v<int64_t>(row[1]));
  }
  EXPECT_TRUE(groups->getNextRow(true, false).empty());
}

TEST_P(UnionDictionaryTest, FinalProjectionOverRelatedTemporaryAggregates) {
  ScopeGuard restore = [saved = g_enable_result_reduction_pipeline] {
    g_enable_result_reduction_pipeline = saved;
  };
  for (bool pipeline : {false, true}) {
    SCOPED_TRACE(pipeline);
    g_enable_result_reduction_pipeline = pipeline;
    const auto result = query(
        "SELECT a.k FROM (SELECT k, COUNT(*) AS n, MAX(k) AS m FROM ud_left GROUP BY k) "
        "a "
        "JOIN (SELECT k, COUNT(*) AS n FROM ud_left GROUP BY k) b ON a.k = b.k "
        "WHERE a.m >= 2 AND a.n = b.n;");
    ASSERT_EQ(1u, result->colCount());
    EXPECT_EQ((Rows{{"2"}, {"3"}}), values(*result));
  }
}

INSTANTIATE_TEST_SUITE_P(Output,
                         UnionDictionaryTest,
                         ::testing::Bool(),
                         [](const auto& p) { return p.param ? "Columnar" : "Rowwise"; });
}  // namespace

class DictionaryTranslationBuffers : public ::testing::Test {
 protected:
  void SetUp() override {
    g_allow_cpu_retry = g_allow_query_step_cpu_retry = false;
    g_use_query_resultset_cache = false;
    QR::get()->runDDLStatement("DROP TABLE IF EXISTS numeric_dict;");
    QR::get()->runDDLStatement(
        "CREATE TABLE numeric_dict(k INT, s TEXT ENCODING DICT(32));");
    query("INSERT INTO numeric_dict VALUES (1,'12'),(2,'003');");
  }

  void TearDown() override {
    g_allow_cpu_retry = retry_;
    g_allow_query_step_cpu_retry = step_retry_;
    g_use_query_resultset_cache = result_cache_;
    g_enable_result_reduction_pipeline = pipeline_;
    QR::get()->runDDLStatement("DROP TABLE numeric_dict;");
  }

  static const int8_t* deviceData(const StringDictionaryTranslationMgr& mgr) {
    return mgr.kernel_translation_maps_.at(0);
  }

  static std::weak_ptr<Data_Namespace::AbstractBuffer> privateBuffer(
      const StringDictionaryTranslationMgr& mgr) {
    const auto it = mgr.device_buffers_.find(0);
    return it == mgr.device_buffers_.end()
               ? std::weak_ptr<Data_Namespace::AbstractBuffer>()
               : it->second;
  }

 private:
  const bool retry_ = g_allow_cpu_retry;
  const bool step_retry_ = g_allow_query_step_cpu_retry;
  const bool result_cache_ = g_use_query_resultset_cache;
  const bool pipeline_ = g_enable_result_reduction_pipeline;
};

TEST_F(DictionaryTranslationBuffers, NumericMapsInOneQuery) {
  for (const auto device : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    if (device == ExecutorDeviceType::GPU && !QR::get()->gpusPresent()) {
      continue;
    }
    for (bool pipeline : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "device=" << device << " pipeline=" << pipeline);
      g_enable_result_reduction_pipeline = pipeline;
      const auto rs = QR::get()->runSQL(
          "SELECT k,TRY_CAST(s AS BIGINT),TRY_CAST(s AS DOUBLE) FROM numeric_dict;",
          device);
      ASSERT_EQ(device, rs->getDeviceType());
      ASSERT_EQ(2u, rs->rowCount());
      std::set<int64_t> keys;
      for (size_t i = 0; i < rs->rowCount(); ++i) {
        const auto row = rs->getNextRow(true, false);
        ASSERT_EQ(3u, row.size());
        const auto k = TestHelpers::v<int64_t>(row[0]);
        keys.insert(k);
        const auto expected = k == 1 ? 12 : 3;
        EXPECT_EQ(expected, TestHelpers::v<int64_t>(row[1]));
        EXPECT_EQ(expected, TestHelpers::v<double>(row[2]));
      }
      EXPECT_EQ((std::set<int64_t>{1, 2}), keys);
    }
  }
}

TEST_F(DictionaryTranslationBuffers, DeviceOwnership) {
#ifdef HAVE_CUDA
  if (!QR::get()->gpusPresent()) {
    GTEST_SKIP() << "Requires a GPU";
  }
  const auto cat = QR::get()->getCatalog();
  const auto td = cat->getMetadataForTable("numeric_dict");
  const auto cd = cat->getMetadataForColumn(td->tableId, "s");
  const auto db_id = cat->getDatabaseId();
  auto exec = QR::get()->getExecutor();
  exec->setupCaching({PhysicalInput{cd->columnId, td->tableId, db_id}},
                     {shared::TableKey{db_id, td->tableId}});
  exec->clearDevicesToUse();
  exec->mockDeviceIdSelectionLogicToOnlyUseSingleDevice();
  exec->initializeCudaAllocator();
  ScopeGuard reset = [&] {
    exec->clearCudaAllocator();
    exec->clearDevicesToUse();
    Executor::nukeCacheOfExecutors();
  };
  auto make_mgr = [&](SQLTypes type) {
    const SQLTypeInfo ti(type, false);
    return StringDictionaryTranslationMgr(cd->columnType.getStringDictKey(),
                                          ti,
                                          {{SqlStringOpKind::TRY_STRING_CAST, ti, {}}},
                                          Data_Namespace::GPU_LEVEL,
                                          {0},
                                          exec.get(),
                                          &cat->getDataMgr(),
                                          false);
  };
  for (bool pipeline : {false, true}) {
    SCOPED_TRACE(pipeline);
    g_enable_result_reduction_pipeline = pipeline;
    const int8_t* shared_address = nullptr;
    std::weak_ptr<Data_Namespace::AbstractBuffer> private_buffer;
    {
      const auto first = make_mgr(kBIGINT);
      const auto same = make_mgr(kBIGINT);
      const auto other = make_mgr(kDOUBLE);
      ASSERT_GT(first.mapSize(), 0u);
      ASSERT_EQ(first.mapSize(), other.mapSize());
      EXPECT_EQ(first.data(), same.data());
      EXPECT_NE(first.data(), other.data());
      EXPECT_EQ(pipeline, deviceData(first) == deviceData(same));
      EXPECT_NE(deviceData(first), deviceData(other));
      private_buffer = privateBuffer(first);
      EXPECT_EQ(pipeline, private_buffer.expired());
      if (pipeline) {
        shared_address = deviceData(first);
      }
      for (auto* mgr : {&first, &same, &other}) {
        std::vector<int8_t> bytes(mgr->mapSize());
        cat->getDataMgr().getCudaMgr()->copyDeviceToHost(
            bytes.data(), deviceData(*mgr), bytes.size(), 0, "translation map check");
        EXPECT_TRUE(std::equal(bytes.begin(), bytes.end(), mgr->data()));
      }
    }
    EXPECT_TRUE(private_buffer.expired());
    if (pipeline) {
      const auto later = make_mgr(kBIGINT);
      EXPECT_EQ(shared_address, deviceData(later));
    }
  }
#else
  GTEST_SKIP() << "Requires CUDA";
#endif
}

int main(int argc, char** argv) {
  TestHelpers::init_logger_stderr_only(argc, argv);
  ::testing::InitGoogleTest(&argc, argv);
  QR::init(BASE_PATH);
  const auto status = RUN_ALL_TESTS();
  QR::reset();
  return status;
}
