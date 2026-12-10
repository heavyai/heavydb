/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <arrow/api.h>
#include <arrow/io/memory.h>
#include <arrow/ipc/api.h>
#include <arrow/ipc/writer.h>
#include <gtest/gtest.h>
#include <array>
#include <boost/filesystem.hpp>
#include <chrono>
#include <future>

#ifdef HAVE_AWS_S3
#include "AwsHelpers.h"
#include "DataMgr/HeavyDbAwsSdk.h"
#endif  // HAVE_AWS_S3
#include "Geospatial/ColumnNames.h"
#include "Geospatial/GDAL.h"
#include "LockMgr/LockMgr.h"
#include "Shared/ArrowUtil.h"
#include "Shared/ThriftTypesConvert.h"
#include "Shared/scope.h"
#include "Tests/DBHandlerTestHelpers.h"
#include "Tests/TestHelpers.h"

#ifndef BASE_PATH
#define BASE_PATH "./tmp"
#endif

class LoadTableTest : public DBHandlerTestFixture {
 protected:
  void SetUp() override {
    DBHandlerTestFixture::SetUp();
    sql("DROP TABLE IF EXISTS load_test");
    sql("DROP TABLE IF EXISTS geo_load_test");
    sql("CREATE TABLE geo_load_test(i1 INTEGER, ls LINESTRING DEFAULT 'LINESTRING(0 0, 1 "
        "1)', s TEXT, mp MULTIPOLYGON, "
        "nns TEXT not null)");
    sql("CREATE TABLE load_test(i1 INTEGER, s TEXT DEFAULT 'default str' ENCODING "
        "DICT(8), nns TEXT not null)");
    initData();
  }

  void TearDown() override {
    sql("DROP TABLE IF EXISTS load_test");
    sql("DROP TABLE IF EXISTS geo_load_test");
    DBHandlerTestFixture::TearDown();
  }

  TStringValue getNullSV() const {
    TStringValue v;
    v.is_null = true;
    v.str_val = "";
    return v;
  }

  TStringValue getSV(const std::string& value) const {
    TStringValue v;
    v.is_null = false;
    v.str_val = value;
    return v;
  }

  const std::string LINESTRING = "LINESTRING (0 0,1 1,1 2)";
  const std::string DEFAULT_LINESTRING = "LINESTRING (0 0,1 1)";
  const std::string MULTIPOLYGON =
      "MULTIPOLYGON (((0 0,4 0,4 4,0 4,0 0),"
      "(1 1,1 2,2 2,2 1,1 1)),((-1 -1,-2 -1,-2 -2,-1 -2,-1 -1)))";
  const std::string POLYGON = "POLYGON ((0 0,4 0,4 4,0 4,0 0),(1 1,1 2,2 2,2 1,1 1))";
  const std::string POLYGON_PROMOTED =
      "MULTIPOLYGON (((0 0,4 0,4 4,0 4,0 0),(1 1,1 2,2 2,2 1,1 1)))";

  TColumn i1_column, s_column, nns_column, ls_column, mp_column, p_column;
  TDatum i1_datum, s_datum, nns_datum, ls_datum, mp_datum, p_datum;
  std::shared_ptr<arrow::Field> i1_field, s_field, nns_field, ls_field, mp_field, p_field;

 private:
  void initData() {
    p_column.nulls = std::vector<bool>(1, false);
    i1_column.nulls = s_column.nulls = nns_column.nulls = ls_column.nulls =
        mp_column.nulls = p_column.nulls;
    i1_column.data.int_col = {1};
    s_column.data.str_col = {"s"};
    nns_column.data.str_col = {"nns"};
    ls_column.data.str_col = {LINESTRING};
    mp_column.data.str_col = {MULTIPOLYGON};
    p_column.data.str_col = {POLYGON};

    i1_datum.is_null = s_datum.is_null = nns_datum.is_null = ls_datum.is_null =
        mp_datum.is_null = p_datum.is_null = false;
    i1_datum.val.int_val = 1;
    s_datum.val.str_val = "s";
    nns_datum.val.str_val = "nns";
    ls_datum.val.str_val = LINESTRING;
    mp_datum.val.str_val = MULTIPOLYGON;
    p_datum.val.str_val = POLYGON;

    i1_field = arrow::field("i1", arrow::int32());
    s_field = arrow::field("s", arrow::utf8());
    nns_field = arrow::field("nns", arrow::utf8());
    ls_field = arrow::field("ls", arrow::utf8());
    mp_field = arrow::field("mp", arrow::utf8());
    p_field = arrow::field("mp", arrow::utf8());
  }
};

TEST_F(LoadTableTest, AllColumnsNoGeo) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  TStringRow row;
  row.cols = {getSV("1"), getSV("s"), getSV("nns")};
  handler->load_table(session, "load_test", {row}, {});
  sqlAndCompareResult("SELECT * FROM load_test", {{i(1), "s", "nns"}});
}

TEST_F(LoadTableTest, ValidationDoesNotWaitForInsertLock) {
  if (g_multi_instance) {
    GTEST_SKIP() << "Multi-instance loads refresh dictionary state under the insert lock";
  }
  auto* handler = getDbHandlerAndSessionId().first;
  const TSessionId session = getDbHandlerAndSessionId().second;
  auto strings = nns_column;
  strings.nulls.push_back(false);
  strings.data.str_col.emplace_back("second");
  const std::vector<TColumn> columns{strings, i1_column};
  std::future<void> load;
  std::future_status before_unlock;
  {
    const auto lock =
        lockmgr::InsertDataLockMgr::getWriteLockForTable(getCatalog(), "load_test");
    load = std::async(std::launch::async, [handler, session, &columns] {
      handler->load_table_binary_columnar(session, "load_test", columns, {"nns", "i1"});
    });
    before_unlock = load.wait_for(std::chrono::seconds(10));
  }
  // Release before get() or any assertion: a regression must not strand the worker.
  EXPECT_EQ(std::future_status::ready, before_unlock);
  executeLambdaAndAssertPartialException([&] { load.get(); },
                                         "Inconsistent number of rows in column i1");
  sqlAndCompareResult("SELECT * FROM load_test", {});
}

TEST_F(LoadTableTest, ConcurrentDictionaryLoadsPreserveRows) {
  auto* handler = getDbHandlerAndSessionId().first;
  std::array<TSessionId, 2> sessions{getDbHandlerAndSessionId().second, {}};
  handler->internal_connect(sessions[1], getCurrentUser().userName, getCatalog().name());
  ScopeGuard disconnect = [&] { logout(sessions[1]); };
  ASSERT_NE(sessions[0], sessions[1]);

  const auto row = [&](const char* id, const char* value, const char* owner) {
    TStringRow result;
    result.cols = {getSV(id), getSV(value), getSV(owner)};
    return result;
  };
  const std::array<std::vector<TStringRow>, 2> batches{
      std::vector<TStringRow>{row("1", "common", "left"), row("2", "alpha", "left")},
      std::vector<TStringRow>{row("3", "common", "right"), row("4", "beta", "right")}};

  std::array<std::promise<void>, 2> ready;
  std::array<std::future<void>, 2> loads;
  // Destroy the promise before the futures if starting a worker throws.
  std::promise<void> start;
  const auto gate = start.get_future().share();
  for (size_t i = 0; i < loads.size(); ++i) {
    loads[i] = std::async(std::launch::async, [&, i, gate] {
      ready[i].set_value();
      gate.get();
      handler->load_table(sessions[i], "load_test", batches[i], {});
    });
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  for (auto& signal : ready) {
    EXPECT_EQ(std::future_status::ready, signal.get_future().wait_until(deadline));
  }
  start.set_value();
  for (auto& load : loads) {
    load.get();
  }
  sqlAndCompareResult("SELECT i1, s, nns FROM load_test ORDER BY i1",
                      {{i(1), "common", "left"},
                       {i(2), "alpha", "left"},
                       {i(3), "common", "right"},
                       {i(4), "beta", "right"}});
}

TEST_F(LoadTableTest, DictionaryTelemetryCountsOnlyResidentOwners) {
  sql("CREATE TABLE telemetry_owner(s TEXT ENCODING DICT(32))");
  ScopeGuard drop = [&] { sql("DROP TABLE IF EXISTS telemetry_owner"); };
  auto& catalog = getCatalog();
  const auto* table = catalog.getMetadataForTable("telemetry_owner", false);
  ASSERT_TRUE(table);
  const int table_id = table->tableId;
  const auto* column = catalog.getMetadataForColumn(table_id, "s");
  ASSERT_TRUE(column);
  const int dict_id = column->columnType.get_comp_param();
  ASSERT_TRUE(catalog.getMetadataForDict(dict_id, false));
  const auto resident = [&] {
    const auto* descriptor = catalog.getMetadataForDict(dict_id, false);
    std::lock_guard lock(*descriptor->string_dict_mutex);
    return descriptor->stringDict;
  };
  const auto bytes = [] {
    return Catalog_Namespace::SysCatalog::instance().getDictionaryCacheSize();
  };
  const auto cold = bytes();
  ASSERT_FALSE(resident());  // Sampling must not load the dictionary.

  sql("INSERT INTO telemetry_owner VALUES ('retained')");
  const auto old = resident();
  ASSERT_TRUE(old);
  EXPECT_EQ(cold + old->computeCacheSize(), bytes());
  {
    auto lock = lockmgr::TableDataLockMgr::getWriteLockForTable(
        ChunkKey{catalog.getDatabaseId(), table_id});
    catalog.invalidateCachesForTable(table_id);
  }
  const auto current = resident();
  ASSERT_TRUE(current);
  ASSERT_NE(old, current);
  const auto reloaded = bytes();
  EXPECT_EQ(cold + current->computeCacheSize(), reloaded);

  const std::vector<std::string> expected{"retained"};
  const auto old_size = old->computeCacheSize();
  EXPECT_EQ(expected, old->copyStrings());
  EXPECT_GT(old->computeCacheSize(), old_size);
  EXPECT_EQ(reloaded, bytes());
  const auto current_size = current->computeCacheSize();
  EXPECT_EQ(expected, current->copyStrings());
  ASSERT_GT(current->computeCacheSize(), current_size);
  EXPECT_EQ(reloaded + (current->computeCacheSize() - current_size), bytes());
}

TEST_F(LoadTableTest, AllColumns) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  TStringRow row;
  row.cols = {
      getSV("1"), getSV(LINESTRING), getSV("s"), getSV(MULTIPOLYGON), getSV("nns")};
  handler->load_table(session, "geo_load_test", {row}, {});
  sqlAndCompareResult("SELECT * FROM geo_load_test",
                      {{i(1), LINESTRING, "s", MULTIPOLYGON, "nns"}});
}

TEST_F(LoadTableTest, AllColumnsPromotePolyToMPoly) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  TStringRow row;
  row.cols = {getSV("1"), getSV(LINESTRING), getSV("s"), getSV(POLYGON), getSV("nns")};
  handler->load_table(session, "geo_load_test", {row}, {});
  sqlAndCompareResult("SELECT * FROM geo_load_test",
                      {{i(1), LINESTRING, "s", POLYGON_PROMOTED, "nns"}});
}

TEST_F(LoadTableTest, AllColumnsReordered) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  std::vector<std::string> column_names{"mp", "nns", "ls", "i1", "s"};
  TStringRow row;
  row.cols = {
      getSV(MULTIPOLYGON), getSV("nns"), getSV(LINESTRING), getSV("1"), getSV("s")};
  handler->load_table(session, "geo_load_test", {row}, column_names);
  sqlAndCompareResult("SELECT mp, nns, ls, i1, s FROM geo_load_test",
                      {{MULTIPOLYGON, "nns", LINESTRING, i(1), "s"}});
}

TEST_F(LoadTableTest, SomeColumnsReordered) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  std::vector<std::string> column_names{"mp", "nns", "ls"};
  TStringRow row;
  row.cols = {getSV(MULTIPOLYGON), getSV("nns"), getSV(LINESTRING)};
  handler->load_table(session, "geo_load_test", {row}, column_names);
  sqlAndCompareResult("SELECT mp, nns, ls, i1, s FROM geo_load_test",
                      {{MULTIPOLYGON, "nns", LINESTRING, nullptr, nullptr}});
}

TEST_F(LoadTableTest, OmitNotNullableColumn) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  std::vector<std::string> column_names{"mp", "ls"};
  TStringRow row;
  row.cols = {getSV(MULTIPOLYGON), getSV(LINESTRING)};
  executeLambdaAndAssertException(
      [&]() { handler->load_table(session, "geo_load_test", {row}, column_names); },
      "TException - service has thrown: TDBException(error_msg="
      "Column 'nns' cannot be omitted due to NOT NULL constraint)");
}

TEST_F(LoadTableTest, OmitGeoColumn) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  std::vector<std::string> column_names{"i1", "s", "nns", "ls"};
  TStringRow row;
  row.cols = {getSV("1"), getSV("s"), getSV("nns"), getSV(LINESTRING)};
  handler->load_table(session, "geo_load_test", {row}, column_names);
  sqlAndCompareResult("SELECT i1, s, nns, mp, ls FROM geo_load_test",
                      {{i(1), "s", "nns", (void*)0, LINESTRING}});
}

TEST_F(LoadTableTest, DuplicateColumns) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  std::vector<std::string> column_names{"mp", "ls", "mp", "nns"};
  TStringRow row;
  row.cols = {getSV(MULTIPOLYGON), getSV(LINESTRING), getSV(MULTIPOLYGON), getSV("nns")};
  executeLambdaAndAssertException(
      [&]() { handler->load_table(session, "geo_load_test", {row}, column_names); },
      "TException - service has thrown: TDBException(error_msg="
      "Column mp is mentioned multiple times)");
}

TEST_F(LoadTableTest, UnexistingColumn) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  std::vector<std::string> column_names{"mp", "ls", "mp2", "nns"};
  TStringRow row;
  row.cols = {getSV(MULTIPOLYGON), getSV(LINESTRING), getSV(MULTIPOLYGON), getSV("nns")};
  executeLambdaAndAssertException(
      [&]() { handler->load_table(session, "geo_load_test", {row}, column_names); },
      "TException - service has thrown: TDBException(error_msg="
      "Column mp2 does not exist)");
}

TEST_F(LoadTableTest, ColumnNumberMismatch) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  std::vector<std::string> column_names{"mp", "ls", "i1", "nns"};
  TStringRow row;
  row.cols = {getSV(MULTIPOLYGON), getSV(LINESTRING), getSV("nns")};
  executeLambdaAndAssertException(
      [&]() { handler->load_table(session, "geo_load_test", {row}, column_names); },
      "TException - service has thrown: TDBException(error_msg="
      "Number of columns specified does not match the number of columns given (3 vs 4))");
}

TEST_F(LoadTableTest, NoColumns) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  executeLambdaAndAssertException(
      [&]() { handler->load_table(session, "geo_load_test", {}, {}); },
      "TException - service has thrown: TDBException(error_msg="
      "No rows to insert)");
}

TEST_F(LoadTableTest, DefaultString) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  std::vector<std::string> column_names{"i1", "nns"};
  TStringRow row;
  row.cols = {getSV("1"), getSV("nns")};
  handler->load_table(session, "load_test", {row}, column_names);
  sqlAndCompareResult("SELECT i1, s, nns FROM load_test", {{i(1), "default str", "nns"}});
}

TEST_F(LoadTableTest, DefaultGeo) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  std::vector<std::string> column_names{"i1", "s", "nns", "mp"};
  TStringRow row;
  row.cols = {getSV("1"), getSV("s"), getSV("nns"), getSV(MULTIPOLYGON)};
  handler->load_table(session, "geo_load_test", {row}, column_names);
  sqlAndCompareResult("SELECT i1, s, nns, mp, ls FROM geo_load_test",
                      {{i(1), "s", "nns", MULTIPOLYGON, DEFAULT_LINESTRING}});
}

TEST_F(LoadTableTest, BinaryAllColumnsNoGeo) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  TRow row;
  row.cols = {i1_datum, s_datum, nns_datum};
  handler->load_table_binary(session, "load_test", {row}, {});
  sqlAndCompareResult("SELECT * FROM load_test", {{i(1), "s", "nns"}});
}

TEST_F(LoadTableTest, DictOutOfBounds) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  std::vector<TRow> rows;
  for (int i = 0; i < 300; i++) {
    TRow row;
    TDatum str_datum;
    str_datum.is_null = false;
    i1_datum.val.int_val = 1;
    str_datum.val.str_val = std::to_string(i);

    row.cols = {i1_datum, str_datum, nns_datum};
    rows.emplace_back(row);
  }
  executeLambdaAndAssertPartialException(
      [&]() { handler->load_table_binary(session, "load_test", rows, {}); },
      "has exceeded it's limit of 8 bits (255 unique values) while attempting to "
      "add the new string '255'. To load more data, please re-create the table "
      "with this column as type TEXT ENCODING DICT(16) or TEXT ENCODING DICT(32) "
      "and reload your data.");

  sqlAndCompareResult("SELECT count(*) FROM load_test", {{i(0)}});
}

// TODO(max): load_table_binary doesn't support tables with geo columns yet
TEST_F(LoadTableTest, DISABLED_BinaryAllColumnsPromotePolyToMPoly) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  TRow row;
  row.cols = {i1_datum, ls_datum, s_datum, p_datum, nns_datum};
  handler->load_table_binary(session, "geo_load_test", {row}, {});
  sqlAndCompareResult("SELECT * FROM geo_load_test",
                      {{i(1), LINESTRING, "s", POLYGON_PROMOTED, "nns"}});
}

TEST_F(LoadTableTest, DISABLED_BinaryAllColumns) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  TRow row;
  row.cols = {i1_datum, ls_datum, s_datum, mp_datum, nns_datum};
  handler->load_table_binary(session, "geo_load_test", {row}, {});
  sqlAndCompareResult("SELECT * FROM geo_load_test",
                      {{i(1), LINESTRING, "s", MULTIPOLYGON, "nns"}});
}

TEST_F(LoadTableTest, BinaryAllColumnsReorderedNoGeo) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  std::vector<std::string> column_names{"nns", "i1", "s"};
  TRow row;
  row.cols = {nns_datum, i1_datum, s_datum};
  handler->load_table_binary(session, "load_test", {row}, column_names);
  sqlAndCompareResult("SELECT i1, s, nns FROM load_test", {{i(1), "s", "nns"}});
}

TEST_F(LoadTableTest, BinarySomeColumnsReorderedNoGeo) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  std::vector<std::string> column_names{"nns", "s"};
  TRow row;
  row.cols = {nns_datum, s_datum};
  handler->load_table_binary(session, "load_test", {row}, column_names);
  sqlAndCompareResult("SELECT i1, s, nns FROM load_test", {{nullptr, "s", "nns"}});
}

TEST_F(LoadTableTest, BinaryOmitNotNullableColumnNoGeo) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  std::vector<std::string> column_names{"i1", "s"};
  TRow row;
  row.cols = {i1_datum, s_datum};
  executeLambdaAndAssertException(
      [&]() { handler->load_table_binary(session, "load_test", {row}, column_names); },
      "TException - service has thrown: TDBException(error_msg="
      "Column 'nns' cannot be omitted due to NOT NULL constraint)");
}

TEST_F(LoadTableTest, BinaryDuplicateColumnsNoGeo) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  std::vector<std::string> column_names{"nns", "i1", "i1"};
  TRow row;
  row.cols = {nns_datum, i1_datum, i1_datum};
  executeLambdaAndAssertException(
      [&]() { handler->load_table_binary(session, "load_test", {row}, column_names); },
      "TException - service has thrown: TDBException(error_msg="
      "Column i1 is mentioned multiple times)");
}

TEST_F(LoadTableTest, BinaryUnexistingColumnNoGeo) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  std::vector<std::string> column_names{"nns", "i1", "i2"};
  TRow row;
  row.cols = {nns_datum, i1_datum, i1_datum};
  executeLambdaAndAssertException(
      [&]() { handler->load_table_binary(session, "load_test", {row}, column_names); },
      "TException - service has thrown: TDBException(error_msg="
      "Column i2 does not exist)");
}

TEST_F(LoadTableTest, BinaryColumnNumberMismatchNoGeo) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  std::vector<std::string> column_names{"nns", "i1", "s"};
  TRow row;
  row.cols = {nns_datum, i1_datum};
  executeLambdaAndAssertException(
      [&]() { handler->load_table_binary(session, "load_test", {row}, column_names); },
      "TException - service has thrown: TDBException(error_msg="
      "Number of columns specified does not match the number of columns given "
      "(2 vs 3))");
}

TEST_F(LoadTableTest, BinaryNoColumns) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  executeLambdaAndAssertException(
      [&]() { handler->load_table_binary(session, "load_test", {}, {}); },
      "TException - service has thrown: TDBException(error_msg="
      "No rows to insert)");
}

TEST_F(LoadTableTest, BinaryDefaultString) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  std::vector<std::string> column_names{"i1", "nns"};
  TRow row;
  row.cols = {i1_datum, nns_datum};
  handler->load_table_binary(session, "load_test", {row}, column_names);
  sqlAndCompareResult("SELECT * FROM load_test", {{i(1), "default str", "nns"}});
}

TEST_F(LoadTableTest, ColumnarNullsEmpty) {
  executeLambdaAndAssertException(
      [&]() {
        std::vector<std::string> column_names{"nns"};
        auto [handler, session] = getDbHandlerAndSessionId();
        auto nns_nulls_empty = nns_column;
        nns_nulls_empty.nulls.clear();
        handler->load_table_binary_columnar(
            session, "load_test", {nns_nulls_empty}, column_names);
      },
      "load_table_binary_columnar: Input exception thrown: Column nulls vector and data "
      "vector sizes do not match.. Issue at column : 3. Import aborted");
  sqlAndCompareResult("SELECT * FROM load_test;", {});
}

TEST_F(LoadTableTest, ColumnarNullsCountMismatch) {
  executeLambdaAndAssertException(
      [&]() {
        std::vector<std::string> column_names{"nns"};
        auto [handler, session] = getDbHandlerAndSessionId();
        auto nns = nns_column;
        nns.data.str_col.emplace_back("nns");
        // Do not add null.
        handler->load_table_binary_columnar(session, "load_test", {nns}, column_names);
      },
      "load_table_binary_columnar: Input exception thrown: Column nulls vector and data "
      "vector sizes do not match.. Issue at column : 3. Import aborted");
  sqlAndCompareResult("SELECT * FROM load_test;", {});
}

TEST_F(LoadTableTest, ColumnarInconsistentRowCount) {
  executeLambdaAndAssertPartialException(
      [&]() {
        std::vector<std::string> column_names{"nns", "i1"};
        auto [handler, session] = getDbHandlerAndSessionId();
        auto nns = nns_column;
        nns.data.str_col.emplace_back("nns");
        nns.nulls.emplace_back(false);
        handler->load_table_binary_columnar(
            session, "load_test", {nns, i1_column}, column_names);
      },
      "load_table_binary_columnar: Inconsistent number of rows in column i1 ,  expecting "
      "2 rows, column 0 has 1 rows). Issue at column : 1. Import aborted");
  sqlAndCompareResult("SELECT * FROM load_test;", {});
}

TEST_F(LoadTableTest, ColumnarWrongColumnTypeData) {
  executeLambdaAndAssertException(
      [&]() {
        std::vector<std::string> column_names{"nns"};
        auto [handler, session] = getDbHandlerAndSessionId();
        auto nns = nns_column;
        // Add an integer row instead of a string row.
        nns.data.int_col.emplace_back(10);
        nns.nulls.emplace_back(false);
        handler->load_table_binary_columnar(session, "load_test", {nns}, column_names);
      },
      "load_table_binary_columnar: Input exception thrown: Column data set for the wrong "
      "type.. Issue at column : 3. Import aborted");
  sqlAndCompareResult("SELECT * FROM load_test;", {});
}

TEST_F(LoadTableTest, ColumnarCorrectAndWrongColumnTypeData) {
  executeLambdaAndAssertException(
      [&]() {
        std::vector<std::string> column_names{"nns"};
        auto [handler, session] = getDbHandlerAndSessionId();
        auto nns = nns_column;
        // Correctly add a string row, but also incorrectly add an integer row.
        nns.data.str_col.emplace_back("nns");
        nns.data.int_col.emplace_back(10);
        nns.nulls.emplace_back(false);
        handler->load_table_binary_columnar(session, "load_test", {nns}, column_names);
      },
      "load_table_binary_columnar: Input exception thrown: Column data set for the wrong "
      "type.. Issue at column : 3. Import aborted");
  sqlAndCompareResult("SELECT * FROM load_test;", {});
}

TEST_F(LoadTableTest, ColumnarWrongColumnTypeDataAndMissingNullFlag) {
  executeLambdaAndAssertException(
      [&]() {
        std::vector<std::string> column_names{"nns"};
        auto [handler, session] = getDbHandlerAndSessionId();
        auto nns = nns_column;
        // Add an integer row instead of a string row.
        nns.data.int_col.emplace_back(10);
        handler->load_table_binary_columnar(session, "load_test", {nns}, column_names);
      },
      "load_table_binary_columnar: Input exception thrown: Column data set for the wrong "
      "type.. Issue at column : 3. Import aborted");
  sqlAndCompareResult("SELECT * FROM load_test;", {});
}

TEST_F(LoadTableTest, ColumnarAllColumnsNoGeo) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  handler->load_table_binary_columnar(
      session, "load_test", {i1_column, s_column, nns_column}, {});
  sqlAndCompareResult("SELECT * FROM load_test", {{i(1), "s", "nns"}});
}

TEST_F(LoadTableTest, ColumnarAllColumns) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  handler->load_table_binary_columnar(
      session,
      "geo_load_test",
      {i1_column, ls_column, s_column, mp_column, nns_column},
      {});
  sqlAndCompareResult("SELECT * FROM geo_load_test",
                      {{i(1), LINESTRING, "s", MULTIPOLYGON, "nns"}});
}

TEST_F(LoadTableTest, ColumnarAllColumnsPromotePolyToMPoly) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  handler->load_table_binary_columnar(
      session,
      "geo_load_test",
      {i1_column, ls_column, s_column, p_column, nns_column},
      {});
  sqlAndCompareResult("SELECT * FROM geo_load_test",
                      {{i(1), LINESTRING, "s", POLYGON_PROMOTED, "nns"}});
}

TEST_F(LoadTableTest, ColumnarAllColumnsReordered) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  std::vector<std::string> column_names{"mp", "nns", "ls", "i1", "s"};
  handler->load_table_binary_columnar(
      session,
      "geo_load_test",
      {mp_column, nns_column, ls_column, i1_column, s_column},
      column_names);
  sqlAndCompareResult("SELECT mp, nns, ls, i1, s FROM geo_load_test",
                      {{MULTIPOLYGON, "nns", LINESTRING, i(1), "s"}});
}

TEST_F(LoadTableTest, ColumnarSomeColumnsReordered) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  std::vector<std::string> column_names{"mp", "nns", "ls"};
  handler->load_table_binary_columnar(
      session, "geo_load_test", {mp_column, nns_column, ls_column}, column_names);
  sqlAndCompareResult("SELECT mp, nns, ls, i1, s FROM geo_load_test",
                      {{MULTIPOLYGON, "nns", LINESTRING, nullptr, nullptr}});
}

TEST_F(LoadTableTest, ColumnarOmitNotNullableColumn) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  std::vector<std::string> column_names{"mp", "ls"};
  executeLambdaAndAssertException(
      [&]() {
        handler->load_table_binary_columnar(
            session, "geo_load_test", {mp_column, ls_column}, column_names);
      },
      "Column 'nns' cannot be omitted due to NOT NULL constraint");
}

TEST_F(LoadTableTest, ColumnarOmitGeoColumn) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  std::vector<std::string> column_names{"i1", "s", "nns", "ls"};
  handler->load_table_binary_columnar(session,
                                      "geo_load_test",
                                      {i1_column, s_column, nns_column, ls_column},
                                      column_names);
  sqlAndCompareResult("SELECT i1, s, nns, mp, ls FROM geo_load_test",
                      {{i(1), "s", "nns", (void*)0, LINESTRING}});
}

TEST_F(LoadTableTest, ColumnarDuplicateColumns) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  std::vector<std::string> column_names{"mp", "ls", "mp"};
  executeLambdaAndAssertException(
      [&]() {
        handler->load_table_binary_columnar(
            session, "geo_load_test", {mp_column, ls_column, mp_column}, column_names);
      },
      "Column mp is mentioned multiple times");
}

TEST_F(LoadTableTest, ColumnarUnexistingColumn) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  std::vector<std::string> column_names{"mp", "ls", "mp2"};
  executeLambdaAndAssertException(
      [&]() {
        handler->load_table_binary_columnar(
            session, "geo_load_test", {mp_column, ls_column, mp_column}, column_names);
      },
      "Column mp2 does not exist");
}

TEST_F(LoadTableTest, ColumnarColumnNumberMismatch) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  std::vector<std::string> column_names{"mp", "ls", "i1"};
  executeLambdaAndAssertException(
      [&]() {
        handler->load_table_binary_columnar(
            session, "geo_load_test", {mp_column, ls_column}, column_names);
      },
      "Number of columns specified does not match the number of columns given (2 vs 3)");
}

TEST_F(LoadTableTest, ColumnarNoColumns) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  executeLambdaAndAssertException(
      [&]() { handler->load_table_binary_columnar(session, "geo_load_test", {}, {}); },
      "No columns to insert");
}

TEST_F(LoadTableTest, ColumnarDefaultStr) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  std::vector<std::string> column_names{"i1", "nns"};
  handler->load_table_binary_columnar(
      session, "load_test", {i1_column, nns_column}, column_names);
  sqlAndCompareResult("SELECT * FROM load_test", {{i(1), "default str", "nns"}});
}

TEST_F(LoadTableTest, ColumnarDefaultGeo) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  std::vector<std::string> column_names{"i1", "s", "mp", "nns"};
  handler->load_table_binary_columnar(session,
                                      "geo_load_test",
                                      {i1_column, s_column, mp_column, nns_column},
                                      column_names);
  sqlAndCompareResult("SELECT * FROM geo_load_test",
                      {{i(1), DEFAULT_LINESTRING, "s", MULTIPOLYGON, "nns"}});
}

// A small helper to build Arrow stream for load_table_binary_arrow
class ArrowStreamBuilder {
 public:
  ArrowStreamBuilder(const std::shared_ptr<arrow::Schema>& schema) : schema_(schema) {}

  std::string finish() {
    CHECK(columns_.size() == schema_->fields().size());
    size_t length = columns_.empty() ? 0 : columns_[0]->length();
    auto records = arrow::RecordBatch::Make(schema_, length, columns_);
    auto out_stream = *arrow::io::BufferOutputStream::Create();
    auto stream_writer = *arrow::ipc::MakeStreamWriter(out_stream.get(), schema_);
    ARROW_THROW_NOT_OK(stream_writer->WriteRecordBatch(*records));
    ARROW_THROW_NOT_OK(stream_writer->Close());
    auto buffer = *out_stream->Finish();
    columns_.clear();
    return buffer->ToString();
  }

  void appendInt32(const std::vector<int32_t>& values,
                   const std::vector<bool>& is_null = {}) {
    append<arrow::Int32Builder, int32_t>(values, is_null);
  }
  void appendString(const std::vector<std::string>& values,
                    const std::vector<bool>& is_null = {}) {
    append<arrow::StringBuilder, std::string>(values, is_null);
  }

 private:
  template <typename Builder, typename T>
  void append(const std::vector<T>& values, const std::vector<bool>& is_null) {
    Builder builder;
    CHECK(is_null.empty() || values.size() == is_null.size());
    for (size_t i = 0; i < values.size(); ++i) {
      if (!is_null.empty() && is_null[i]) {
        ARROW_THROW_NOT_OK(builder.AppendNull());
      } else {
        ARROW_THROW_NOT_OK(builder.Append(values[i]));
      }
    }
    columns_.push_back(nullptr);
    ARROW_THROW_NOT_OK(builder.Finish(&columns_.back()));
  }

  std::shared_ptr<arrow::Schema> schema_;
  std::vector<std::shared_ptr<arrow::Array>> columns_;
};

TEST_F(LoadTableTest, ArrowAllColumnsNoGeo) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  auto schema = arrow::schema({i1_field, s_field, nns_field});
  ArrowStreamBuilder builder(schema);
  builder.appendInt32({1});
  builder.appendString({"s"});
  builder.appendString({"nns"});
  handler->load_table_binary_arrow(session, "load_test", builder.finish(), false);
  sqlAndCompareResult("SELECT * FROM load_test", {{i(1), "s", "nns"}});
}

TEST_F(LoadTableTest, ArrowAllColumnsPromotePolyToMPoly) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  auto schema = arrow::schema({i1_field, ls_field, s_field, p_field, nns_field});
  ArrowStreamBuilder builder(schema);
  builder.appendInt32({1});
  builder.appendString({LINESTRING});
  builder.appendString({"s"});
  builder.appendString({POLYGON});
  builder.appendString({"nns"});
  handler->load_table_binary_arrow(session, "geo_load_test", builder.finish(), false);
  sqlAndCompareResult("SELECT * FROM geo_load_test",
                      {{i(1), LINESTRING, "s", POLYGON_PROMOTED, "nns"}});
}

TEST_F(LoadTableTest, ArrowAllColumns) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  auto schema = arrow::schema({i1_field, ls_field, s_field, mp_field, nns_field});
  ArrowStreamBuilder builder(schema);
  builder.appendInt32({1});
  builder.appendString({LINESTRING});
  builder.appendString({"s"});
  builder.appendString({MULTIPOLYGON});
  builder.appendString({"nns"});
  handler->load_table_binary_arrow(session, "geo_load_test", builder.finish(), false);
  sqlAndCompareResult("SELECT * FROM geo_load_test",
                      {{i(1), LINESTRING, "s", MULTIPOLYGON, "nns"}});
}

TEST_F(LoadTableTest, ArrowAllColumnsReorderedNoGeo) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  auto schema = arrow::schema({nns_field, i1_field, s_field});
  ArrowStreamBuilder builder(schema);
  builder.appendString({"nns"});
  builder.appendInt32({1});
  builder.appendString({"s"});
  handler->load_table_binary_arrow(session, "load_test", builder.finish(), true);
  sqlAndCompareResult("SELECT i1, s, nns FROM load_test", {{i(1), "s", "nns"}});
}

TEST_F(LoadTableTest, ArrowSomeColumnsReorderedNoGeo) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  auto schema = arrow::schema({nns_field, s_field});
  ArrowStreamBuilder builder(schema);
  builder.appendString({"nns"});
  builder.appendString({"s"});
  handler->load_table_binary_arrow(session, "load_test", builder.finish(), true);
  sqlAndCompareResult("SELECT i1, s, nns FROM load_test", {{nullptr, "s", "nns"}});
}

TEST_F(LoadTableTest, ArrowOmitNotNullableColumnNoGeo) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  auto schema = arrow::schema({i1_field, s_field});
  ArrowStreamBuilder builder(schema);
  builder.appendInt32({1});
  builder.appendString({"s"});
  executeLambdaAndAssertException(
      [&]() {
        handler->load_table_binary_arrow(session, "load_test", builder.finish(), true);
      },
      "Column 'nns' cannot be omitted due to NOT NULL constraint");
}

TEST_F(LoadTableTest, ArrowDuplicateColumnsNoGeo) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  auto schema = arrow::schema({nns_field, i1_field, i1_field});
  ArrowStreamBuilder builder(schema);
  builder.appendString({"nns"});
  builder.appendInt32({1});
  builder.appendInt32({1});
  executeLambdaAndAssertException(
      [&]() {
        handler->load_table_binary_arrow(session, "load_test", builder.finish(), true);
      },
      "Column i1 is mentioned multiple times");
}

TEST_F(LoadTableTest, ArrowUnexistingColumnNoGeo) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  std::shared_ptr<arrow::Field> i2_field = arrow::field("i2", arrow::int32());
  auto bad_schema = arrow::schema({nns_field, i1_field, i2_field});
  ArrowStreamBuilder builder(bad_schema);
  builder.appendString({"nns"});
  builder.appendInt32({1});
  builder.appendInt32({2});
  executeLambdaAndAssertException(
      [&]() {
        handler->load_table_binary_arrow(session, "load_test", builder.finish(), true);
      },
      "Column i2 does not exist");
}

TEST_F(LoadTableTest, ArrowNoColumns) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  auto schema = arrow::schema({});
  ArrowStreamBuilder builder(schema);
  executeLambdaAndAssertException(
      [&]() {
        handler->load_table_binary_arrow(session, "load_test", builder.finish(), false);
      },
      "No columns to insert");
}

TEST_F(LoadTableTest, ArrowDefaultStr) {
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  auto schema = arrow::schema({i1_field, nns_field});
  ArrowStreamBuilder builder(schema);
  builder.appendInt32({1});
  builder.appendString({"nns"});
  handler->load_table_binary_arrow(session, "load_test", builder.finish(), true);
  sqlAndCompareResult("SELECT * FROM load_test", {{i(1), "default str", "nns"}});
}

namespace {
struct MemorySignature {
  Buffer_Namespace::MemStatus memStatus_;
  Data_Namespace::MemoryLevel memLevel_;
};

void assert_memory_signature_for_chunk_key_prefix(
    const std::shared_ptr<DataMgr> data_mgr,
    const ChunkKey& table_chunk_key,
    const std::vector<MemorySignature>& expected_memory_signature) {
  std::vector<MemorySignature> actual_memory_signature;

  for (int memory_level = Data_Namespace::MemoryLevel::DISK_LEVEL;
       memory_level <= Data_Namespace::MemoryLevel::GPU_LEVEL;
       ++memory_level) {
    auto memory_level_info_vec =
        data_mgr->getMemoryInfo(static_cast<Data_Namespace::MemoryLevel>(memory_level));
    for (auto memory_info : memory_level_info_vec) {
      for (auto memory_data : memory_info.node_memory_data) {
        if (has_table_prefix(memory_data.chunk_key) &&
            in_same_table(table_chunk_key, memory_data.chunk_key)) {
          actual_memory_signature.push_back(
              {memory_data.mem_status,
               static_cast<Data_Namespace::MemoryLevel>(memory_level)});
        }
      }
    }
  }

  ASSERT_EQ(actual_memory_signature.size(), expected_memory_signature.size());
  for (size_t i = 0; i < actual_memory_signature.size(); i++) {
    ASSERT_EQ(actual_memory_signature[i].memStatus_,
              expected_memory_signature[i].memStatus_);
    ASSERT_EQ(actual_memory_signature[i].memLevel_,
              expected_memory_signature[i].memLevel_);
  }
}
}  // namespace

TEST_F(LoadTableTest, TemporaryTableChunkBufferCleanup) {
  // create a temporary table with multiple fragments to make that we're not leaking any
  // buffers on fragment creation
  sql("drop table if exists temp_table_cleanup_chuk_buffers;");
  sql("create temporary table temp_table_cleanup_chuk_buffers (i1 integer) with "
      "(FRAGMENT_SIZE=1);");
  sql("insert into temp_table_cleanup_chuk_buffers values(1);");
  sql("insert into temp_table_cleanup_chuk_buffers values(2);");

  auto [db_handler, _] = getDbHandlerAndSessionId();
  auto data_mgr = db_handler->data_mgr_;
  auto tb_id = getCatalog().getTableId("temp_table_cleanup_chuk_buffers");
  CHECK(tb_id.has_value());
  ChunkKey table_chunk_key;
  table_chunk_key.push_back(getCatalog().getDatabaseId());
  table_chunk_key.push_back(tb_id.value());
  CHECK(has_table_prefix(table_chunk_key));

  assert_memory_signature_for_chunk_key_prefix(
      data_mgr,
      table_chunk_key,
      {{Buffer_Namespace::MemStatus::USED, MemoryLevel::CPU_LEVEL},
       {Buffer_Namespace::MemStatus::USED, MemoryLevel::CPU_LEVEL},
       {Buffer_Namespace::MemStatus::USED, MemoryLevel::CPU_LEVEL},
       {Buffer_Namespace::MemStatus::USED, MemoryLevel::CPU_LEVEL}});

  sql("drop table temp_table_cleanup_chuk_buffers;");
  assert_memory_signature_for_chunk_key_prefix(
      data_mgr,
      table_chunk_key,
      {{Buffer_Namespace::MemStatus::FREE, MemoryLevel::CPU_LEVEL}});
}

class ImportGeoTableTest : public DBHandlerTestFixture {
 protected:
  void SetUp() override {
    DBHandlerTestFixture::SetUp();
    sql("DROP TABLE IF EXISTS import_geo_table_test");
  }

  const std::string getGeoFileName() const {
    auto geo_file_name =
        boost::filesystem::absolute(
            boost::filesystem::path(
                "../../Tests/ImportGeoTableTest/datafiles/geospatial_poly.geojson"))
            .string();
    return geo_file_name;
  }

  const TCopyParams getCopyParams() const {
    TCopyParams copy_params;
    copy_params.source_type = TSourceType::GEO_FILE;
    return copy_params;
  }

  TColumnType getScalarColumnType(const std::string& name,
                                  const TDatumType::type type) const {
    TColumnType ct;
    ct.col_name = name;
    ct.col_type.type = type;
    ct.col_type.encoding = TEncodingType::type::NONE;
    ct.col_type.nullable = true;
    ct.col_type.is_array = false;
    ct.col_type.precision = 0;
    ct.col_type.scale = 0;
    ct.col_type.comp_param = 0;
    ct.col_type.size = 0;
    ct.is_reserved_keyword = false;
    ct.src_name = name;
    ct.is_system = false;
    ct.is_physical = false;
    ct.col_id = 0;
    return ct;
  };

  TColumnType getPolyColumnType(const std::string& name) const {
    TColumnType ct;
    ct.col_name = name;
    ct.col_type.type = TDatumType::type::POLYGON;
    ct.col_type.encoding = TEncodingType::type::GEOINT;
    ct.col_type.nullable = true;
    ct.col_type.is_array = false;
    ct.col_type.precision = 23;  // aka subtype = SQLTypes::kGEOMETRY (not the same as
                                 // TDatumType::type::GEOMETRY)
    ct.col_type.scale = 4326;    // aka output_srid = WGS84
    ct.col_type.comp_param = 32;
    ct.col_type.size = 0;
    ct.is_reserved_keyword = false;
    ct.src_name = name;
    ct.is_system = false;
    ct.is_physical = false;
    ct.col_id = 0;
    return ct;
  };

  void TearDown() override {
    sql("DROP TABLE IF EXISTS import_geo_table_test");
    DBHandlerTestFixture::TearDown();
  }
};

TEST_F(ImportGeoTableTest, ImportGeoTableAuto) {
  // geo import with empty row descriptor
  // will automatically create table
  // equivalent to COPY FROM WITH (source_type='geo_file')
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  TRowDescriptor row_descriptor;
  EXPECT_NO_THROW(handler->import_geo_table(session,
                                            "import_geo_table_test",
                                            getGeoFileName(),
                                            getCopyParams(),
                                            row_descriptor));
  sqlAndCompareResult("SELECT count(*) FROM import_geo_table_test", {{i(10)}});
  sqlAndCompareResult("SELECT trip FROM import_geo_table_test WHERE rowid=0", {{0.0f}});
}

TEST_F(ImportGeoTableTest, ImportGeoTableExplicit) {
  // geo import with explicit row descriptor (e.g. Immerse import)
  // must create table first
  // correct types
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  TRowDescriptor row_descriptor{getScalarColumnType("trip", TDatumType::type::FLOAT),
                                getPolyColumnType(Geospatial::kGeoColumnName)};
  EXPECT_NO_THROW(
      handler->create_table(session, "import_geo_table_test", row_descriptor));
  EXPECT_NO_THROW(handler->import_geo_table(session,
                                            "import_geo_table_test",
                                            getGeoFileName(),
                                            getCopyParams(),
                                            row_descriptor));
  sqlAndCompareResult("SELECT count(*) FROM import_geo_table_test", {{i(10)}});
  sqlAndCompareResult("SELECT trip FROM import_geo_table_test WHERE rowid=0", {{0.0f}});
}

TEST_F(ImportGeoTableTest, ImportGeoTableOverride) {
  // geo import with explicit row descriptor (e.g. Immerse import)
  // must create table first
  // type of column 'trip' overridden from FLOAT to INT (valid)
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  TRowDescriptor row_descriptor{getScalarColumnType("trip", TDatumType::type::INT),
                                getPolyColumnType(Geospatial::kGeoColumnName)};
  EXPECT_NO_THROW(
      handler->create_table(session, "import_geo_table_test", row_descriptor));
  EXPECT_NO_THROW(handler->import_geo_table(session,
                                            "import_geo_table_test",
                                            getGeoFileName(),
                                            getCopyParams(),
                                            row_descriptor));
  sqlAndCompareResult("SELECT count(*) FROM import_geo_table_test", {{i(10)}});
  sqlAndCompareResult("SELECT trip FROM import_geo_table_test WHERE rowid=0", {{i(0)}});
}

TEST_F(ImportGeoTableTest, ImportGeoTableTypeMismatch1) {
  // geo import with explicit row descriptor (e.g. Immerse import)
  // must create table first
  // types of columns swapped (possible in Immerse for now)
  // import will not fail, but should reject all rows
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  TRowDescriptor row_descriptor{
      getPolyColumnType("trip"),
      getScalarColumnType(Geospatial::kGeoColumnName, TDatumType::type::FLOAT)};
  EXPECT_NO_THROW(
      handler->create_table(session, "import_geo_table_test", row_descriptor));
  EXPECT_THROW(handler->import_geo_table(session,
                                         "import_geo_table_test",
                                         getGeoFileName(),
                                         getCopyParams(),
                                         row_descriptor),
               TDBException);
  sqlAndCompareResult("SELECT count(*) FROM import_geo_table_test", {{i(0)}});
}

TEST_F(ImportGeoTableTest, ImportGeoTableFailTypeMismatch2) {
  // geo import with explicit row descriptor (e.g. Immerse import)
  // must create table first
  // column types valid but columns swapped (possible in Immerse for now)
  // import will not fail, but should reject all rows
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  TRowDescriptor row_descriptor{
      getScalarColumnType(Geospatial::kGeoColumnName, TDatumType::type::FLOAT),
      getPolyColumnType("trip")};
  EXPECT_NO_THROW(
      handler->create_table(session, "import_geo_table_test", row_descriptor));
  EXPECT_THROW(handler->import_geo_table(session,
                                         "import_geo_table_test",
                                         getGeoFileName(),
                                         getCopyParams(),
                                         row_descriptor),
               TDBException);
  sqlAndCompareResult("SELECT count(*) FROM import_geo_table_test", {{i(0)}});
}

TEST_F(ImportGeoTableTest, ImportGeoTableFailNoGeoColumns) {
  // geo import with explicit row descriptor (e.g. Immerse import)
  // must create table first
  // no geo columns in row descriptor
  // import should fail
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  TRowDescriptor row_descriptor{getScalarColumnType("trip", TDatumType::type::FLOAT)};
  EXPECT_NO_THROW(
      handler->create_table(session, "import_geo_table_test", row_descriptor));
  EXPECT_THROW(handler->import_geo_table(session,
                                         "import_geo_table_test",
                                         getGeoFileName(),
                                         getCopyParams(),
                                         row_descriptor),
               TDBException);
  sqlAndCompareResult("SELECT count(*) FROM import_geo_table_test", {{i(0)}});
}

TEST_F(ImportGeoTableTest, ImportGeoTableFailTooManyGeoColumns) {
  // geo import with explicit row descriptor (e.g. Immerse import)
  // must create table first
  // more than one geo column in row descriptor
  // import should fail
  auto* handler = getDbHandlerAndSessionId().first;
  auto& session = getDbHandlerAndSessionId().second;
  TRowDescriptor row_descriptor{getScalarColumnType("trip", TDatumType::type::FLOAT),
                                getPolyColumnType("geo1"),
                                getPolyColumnType("geo2")};
  EXPECT_NO_THROW(
      handler->create_table(session, "import_geo_table_test", row_descriptor));
  EXPECT_THROW(handler->import_geo_table(session,
                                         "import_geo_table_test",
                                         getGeoFileName(),
                                         getCopyParams(),
                                         row_descriptor),
               TDBException);
  sqlAndCompareResult("SELECT count(*) FROM import_geo_table_test", {{i(0)}});
}

#ifdef HAVE_AWS_S3
class ThriftDetectServerPrivilegeTest : public DBHandlerTestFixture {
 protected:
  inline const static std::string PUBLIC_S3_FILE =
      "s3://omnisci-fsi-test-public/FsiDataFiles/0.csv";
  inline const static std::string PRIVATE_S3_FILE =
      "s3://omnisci-fsi-test/FsiDataFiles/0.csv";
  inline const static std::string AWS_DUMMY_CREDENTIALS_DIR =
      to_string(BASE_PATH) + "/aws";
  inline static std::map<std::string, std::string> aws_environment_;

  static void SetUpTestSuite() {
    DBHandlerTestFixture::SetUpTestSuite();
    g_allow_s3_server_privileges = true;
    aws_environment_ = unset_aws_env();
    create_stub_aws_profile(AWS_DUMMY_CREDENTIALS_DIR);
  }

  static void TearDownTestSuite() {
    DBHandlerTestFixture::TearDownTestSuite();
    g_allow_s3_server_privileges = false;
    restore_aws_env(aws_environment_);
    boost::filesystem::remove_all(AWS_DUMMY_CREDENTIALS_DIR);
  }

  std::string detectTable(const std::string& file_name,
                          const std::string& s3_access_key = "",
                          const std::string& s3_secret_key = "",
                          const std::string& s3_session_token = "",
                          const std::string& s3_region = "us-west-1") {
    const auto& db_handler_and_session_id = getDbHandlerAndSessionId();
    TDetectResult thrift_result;
    TCopyParams copy_params;
    // Setting S3 credentials through copy params simulates
    // environment variables configured on the heavysql client
    copy_params.s3_access_key = s3_access_key;
    copy_params.s3_secret_key = s3_secret_key;
    copy_params.s3_session_token = s3_session_token;
    copy_params.s3_region = s3_region;
    db_handler_and_session_id.first->detect_column_types(
        thrift_result, db_handler_and_session_id.second, file_name, copy_params);
    std::stringstream oss;
    for (const auto& tct : thrift_result.row_set.row_desc) {
      oss << tct.col_name;
    }
    oss << "\n";
    for (const auto& tct : thrift_result.row_set.row_desc) {
      oss << thrift_to_name(tct.col_type);
    }
    oss << "\n";
    for (const auto& row : thrift_result.row_set.rows) {
      for (const auto& col : row.cols) {
        oss << col.val.str_val;
      }
      oss << "\n";
    }
    oss << "\nCREATE TABLE your_table_name(";
    for (size_t i = 0; i < thrift_result.row_set.row_desc.size(); ++i) {
      const auto tct = thrift_result.row_set.row_desc[i];
      oss << (i ? ", " : "") << tct.col_name << " " << thrift_to_name(tct.col_type);
      if (!tct.col_type.is_array && tct.col_type.type == TDatumType::STR) {
        oss << " ENCODING DICT";
      }
    }
    oss << ");\n";

    return oss.str();
  }
};

// TODO(IAM): re-enable once anonymous access (or a CI IAM user) on the
// public S3 fixture is available. Currently the bucket no longer allows
// unsigned reads and the CI key isn't granted GetObject on it.
TEST_F(ThriftDetectServerPrivilegeTest, DISABLED_S3_Public_without_credentials) {
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, false);
  const auto result = detectTable(PUBLIC_S3_FILE);
  ASSERT_EQ(result, "i\nSMALLINT\n0\n\nCREATE TABLE your_table_name(i SMALLINT);\n");
}

TEST_F(ThriftDetectServerPrivilegeTest, S3_Private_without_credentials) {
  if (is_valid_aws_role()) {
    GTEST_SKIP();
  }
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, false);
  EXPECT_THROW(detectTable(PRIVATE_S3_FILE), TDBException);
}

TEST_F(ThriftDetectServerPrivilegeTest, S3_Private_with_invalid_specified_credentials) {
  if (!is_valid_aws_key(aws_environment_)) {
    GTEST_SKIP();
  }
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, false);
  EXPECT_THROW(detectTable(PRIVATE_S3_FILE, "invalid_access_key", "invalid_secret_key"),
               TDBException);
}

TEST_F(ThriftDetectServerPrivilegeTest, S3_Private_with_valid_specified_credentials) {
  if (!is_valid_aws_key(aws_environment_)) {
    GTEST_SKIP();
  }
  const auto aws_access_key_id = aws_environment_.find("AWS_ACCESS_KEY_ID")->second;
  const auto aws_secret_access_key =
      aws_environment_.find("AWS_SECRET_ACCESS_KEY")->second;
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, false);
  const auto result =
      detectTable(PRIVATE_S3_FILE, aws_access_key_id, aws_secret_access_key);
  ASSERT_EQ(result, "i\nSMALLINT\n0\n\nCREATE TABLE your_table_name(i SMALLINT);\n");
}

TEST_F(ThriftDetectServerPrivilegeTest, S3_Private_with_env_credentials) {
  if (!is_valid_aws_key(aws_environment_)) {
    GTEST_SKIP();
  }
  restore_aws_keys(aws_environment_);
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, false);
  const auto result = detectTable(PRIVATE_S3_FILE);
  ASSERT_EQ(result, "i\nSMALLINT\n0\n\nCREATE TABLE your_table_name(i SMALLINT);\n");
  unset_aws_keys();
}

TEST_F(ThriftDetectServerPrivilegeTest, S3_Private_with_profile_credentials) {
  if (!is_valid_aws_key(aws_environment_)) {
    GTEST_SKIP();
  }
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, true, aws_environment_);
  const auto result = detectTable(PRIVATE_S3_FILE);
  ASSERT_EQ(result, "i\nSMALLINT\n0\n\nCREATE TABLE your_table_name(i SMALLINT);\n");
}

TEST_F(ThriftDetectServerPrivilegeTest, S3_Private_with_role_credentials) {
  if (!is_valid_aws_role()) {
    GTEST_SKIP();
  }
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, false);
  const auto result = detectTable(PRIVATE_S3_FILE);
  ASSERT_EQ(result, "i\nSMALLINT\n0\n\nCREATE TABLE your_table_name(i SMALLINT);\n");
}

class ThriftImportServerPrivilegeTest : public ThriftDetectServerPrivilegeTest {
 protected:
  void SetUp() override {
    ThriftDetectServerPrivilegeTest::SetUp();
    sql("DROP TABLE IF EXISTS import_test_table;");
    sql("CREATE TABLE import_test_table(i SMALLINT);");
  }

  void TearDown() override {
    ThriftDetectServerPrivilegeTest::TearDown();
    sql("DROP TABLE IF EXISTS import_test_table;");
  }

  void importTable(const std::string& file_name,
                   const std::string& table_name,
                   const std::string& s3_access_key = "",
                   const std::string& s3_secret_key = "",
                   const std::string& s3_session_token = "",
                   const std::string& s3_region = "us-west-1") {
    const auto& db_handler_and_session_id = getDbHandlerAndSessionId();
    TCopyParams copy_params;
    // Setting S3 credentials through copy params simulates
    // environment variables configured on the heavysql client
    copy_params.s3_access_key = s3_access_key;
    copy_params.s3_secret_key = s3_secret_key;
    copy_params.s3_session_token = s3_session_token;
    copy_params.s3_region = s3_region;
    db_handler_and_session_id.first->import_table(
        db_handler_and_session_id.second, table_name, file_name, copy_params);
  }
};

// TODO(IAM): re-enable once anonymous access (or a CI IAM user) on the
// public S3 fixture is available.
TEST_F(ThriftImportServerPrivilegeTest, DISABLED_S3_Public_without_credentials) {
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, false);
  EXPECT_NO_THROW(importTable(PUBLIC_S3_FILE, "import_test_table"));
  sqlAndCompareResult("SELECT * FROM import_test_table", {{i(0)}});
}

TEST_F(ThriftImportServerPrivilegeTest, S3_Private_without_credentials) {
  if (is_valid_aws_role()) {
    GTEST_SKIP();
  }
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, false);
  EXPECT_THROW(importTable(PRIVATE_S3_FILE, "import_test_table"), TDBException);
}

TEST_F(ThriftImportServerPrivilegeTest, S3_Private_with_invalid_specified_credentials) {
  if (!is_valid_aws_key(aws_environment_)) {
    GTEST_SKIP();
  }
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, false);
  EXPECT_THROW(importTable(PRIVATE_S3_FILE,
                           "import_test_table",
                           "invalid_access_key",
                           "invalid_secret_key"),
               TDBException);
}

TEST_F(ThriftImportServerPrivilegeTest, S3_Private_with_valid_specified_credentials) {
  if (!is_valid_aws_key(aws_environment_)) {
    GTEST_SKIP();
  }
  const auto aws_access_key_id = aws_environment_.find("AWS_ACCESS_KEY_ID")->second;
  const auto aws_secret_access_key =
      aws_environment_.find("AWS_SECRET_ACCESS_KEY")->second;
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, false);
  EXPECT_NO_THROW(importTable(
      PRIVATE_S3_FILE, "import_test_table", aws_access_key_id, aws_secret_access_key));
  sqlAndCompareResult("SELECT * FROM import_test_table", {{i(0)}});
}

TEST_F(ThriftImportServerPrivilegeTest, S3_Private_with_env_credentials) {
  if (!is_valid_aws_key(aws_environment_)) {
    GTEST_SKIP();
  }
  restore_aws_keys(aws_environment_);
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, false);
  EXPECT_NO_THROW(importTable(PRIVATE_S3_FILE, "import_test_table"));
  sqlAndCompareResult("SELECT * FROM import_test_table", {{i(0)}});
  unset_aws_keys();
}

TEST_F(ThriftImportServerPrivilegeTest, S3_Private_with_profile_credentials) {
  if (!is_valid_aws_key(aws_environment_)) {
    GTEST_SKIP();
  }
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, true, aws_environment_);
  EXPECT_NO_THROW(importTable(PRIVATE_S3_FILE, "import_test_table"));
  sqlAndCompareResult("SELECT * FROM import_test_table", {{i(0)}});
}

TEST_F(ThriftImportServerPrivilegeTest, S3_Private_with_role_credentials) {
  if (!is_valid_aws_role()) {
    GTEST_SKIP();
  }
  set_aws_profile(AWS_DUMMY_CREDENTIALS_DIR, false);
  EXPECT_NO_THROW(importTable(PRIVATE_S3_FILE, "import_test_table"));
  sqlAndCompareResult("SELECT * FROM import_test_table", {{i(0)}});
}

#endif  // HAVE_AWS_S3

class ThriftFileGlobbingTest : public DBHandlerTestFixture,
                               public testing::WithParamInterface<std::string> {
 protected:
  void SetUp() override {
    DBHandlerTestFixture::SetUp();
    sql("DROP TABLE IF EXISTS " + test_table_name_ + ";");
    createTable();
  }

  void TearDown() override {
    sql("DROP TABLE IF EXISTS " + test_table_name_ + ";");
    if (boost::filesystem::exists(empty_dir_path_)) {
      boost::filesystem::remove_all(empty_dir_path_);
    }
    DBHandlerTestFixture::TearDown();
  }

  void createTable() {
    if (isGeoImport()) {
      sql("CREATE TABLE " + test_table_name_ + " (trip DOUBLE, geom POINT);");
    } else if (isRasterImport()) {
      sql("CREATE TABLE " + test_table_name_ +
          " (raster_lon DOUBLE, raster_lat DOUBLE, band_1_1 INTEGER);");
    } else {
      sql("CREATE TABLE " + test_table_name_ + " (i INTEGER);");
    }
  }

  bool isGeoImport() { return GetParam() == "geo"; }

  bool isRasterImport() { return GetParam() == "raster"; }

  bool isParquetImport() { return GetParam() == "parquet"; }

  bool isDelimitedImport() { return GetParam() == "delimited"; }

  void assertDetectResult(const TDetectResult& result) {
    const auto& row_set = result.row_set;
    if (isGeoImport()) {
      ASSERT_EQ(row_set.row_desc.size(), static_cast<size_t>(2));
      ASSERT_EQ(row_set.row_desc[0].col_name, "trip");
      ASSERT_EQ(row_set.row_desc[0].col_type.type, TDatumType::DOUBLE);
      ASSERT_EQ(row_set.row_desc[1].col_name, "geom");
      ASSERT_EQ(row_set.row_desc[1].col_type.type, TDatumType::POINT);
      ASSERT_EQ(row_set.rows.size(), static_cast<size_t>(10));
      for (const auto& row : row_set.rows) {
        ASSERT_EQ(row.cols.size(), static_cast<size_t>(2));
      }
    } else if (isRasterImport()) {
      ASSERT_EQ(row_set.row_desc.size(), static_cast<size_t>(3));
      ASSERT_EQ(row_set.row_desc[0].col_name, "raster_lon");
      ASSERT_EQ(row_set.row_desc[0].col_type.type, TDatumType::DOUBLE);
      ASSERT_EQ(row_set.row_desc[1].col_name, "raster_lat");
      ASSERT_EQ(row_set.row_desc[1].col_type.type, TDatumType::DOUBLE);
      ASSERT_EQ(row_set.row_desc[2].col_name, "band_1_1");
      ASSERT_EQ(row_set.row_desc[2].col_type.type, TDatumType::INT);
      ASSERT_TRUE(row_set.rows.empty());
    } else {
      CHECK(isParquetImport() || isDelimitedImport());
      ASSERT_EQ(row_set.row_desc.size(), static_cast<size_t>(1));
      ASSERT_EQ(row_set.row_desc[0].col_name, "i");
      if (isParquetImport()) {
        ASSERT_EQ(row_set.row_desc[0].col_type.type, TDatumType::BIGINT);
      } else {
        ASSERT_EQ(row_set.row_desc[0].col_type.type, TDatumType::SMALLINT);
      }
      ASSERT_EQ(row_set.rows.size(), static_cast<size_t>(2));
      ASSERT_EQ(row_set.rows[0].cols.size(), static_cast<size_t>(1));
      ASSERT_EQ(row_set.rows[0].cols[0].val.str_val, "2");
      ASSERT_EQ(row_set.rows[1].cols.size(), static_cast<size_t>(1));
      ASSERT_EQ(row_set.rows[1].cols[0].val.str_val, "1");
    }
  }

  TCopyParams getCopyParams() {
    TCopyParams copy_params;
    if (isGeoImport()) {
      copy_params.source_type = TSourceType::GEO_FILE;
    } else if (isRasterImport()) {
      copy_params.source_type = TSourceType::RASTER_FILE;
    } else if (isParquetImport()) {
      copy_params.source_type = TSourceType::PARQUET_FILE;
    } else if (isDelimitedImport()) {
      copy_params.source_type = TSourceType::DELIMITED_FILE;
    } else {
      UNREACHABLE() << "Unexpected import type: " << GetParam();
    }
    return copy_params;
  }

  std::string getTestGlobPath() {
    auto path = boost::filesystem::canonical("../../Tests").string();
    if (isGeoImport()) {
      path += "/Import/datafiles/geospatial_point/geospatial_point_*.geojson";
    } else if (isRasterImport()) {
      path += "/Import/datafiles/raster/s1b_*.tiff";
    } else if (isParquetImport()) {
      path += "/FsiDataFiles/sorted_dir/parquet/*1.parquet";
    } else if (isDelimitedImport()) {
      path += "/FsiDataFiles/sorted_dir/csv/*1.csv";
    } else {
      UNREACHABLE() << "Unexpected import type: " << GetParam();
    }
    return path;
  }

  static std::string getNonExistentGlobPath() {
    return boost::filesystem::canonical("../../Tests/FsiDataFiles/sorted_dir").string() +
           "/nonexistent*";
  }

  static std::string getEmptyDirectoryPath() {
    return boost::filesystem::canonical(empty_dir_path_).string();
  }

  void importTable(const std::string& file_path) {
    const auto& [db_handler, session_id] = getDbHandlerAndSessionId();
    if (isGeoImport() || isRasterImport()) {
      db_handler->import_geo_table(
          session_id, test_table_name_, file_path, getCopyParams(), {});
    } else {
      CHECK(isParquetImport() || isDelimitedImport());
      db_handler->import_table(session_id, test_table_name_, file_path, getCopyParams());
    }
  }

  int64_t getTestImportRowCount() {
    if (isGeoImport()) {
      return 30;
    } else if (isRasterImport()) {
      return 40000;
    } else {
      CHECK(isParquetImport() || isDelimitedImport());
      return 2;
    }
  }

  inline static const std::string test_table_name_{"test_table"};
  inline static const std::string empty_dir_path_{"./test_import_empty_dir"};
};

TEST_P(ThriftFileGlobbingTest, Detect) {
  auto [db_handler, session_id] = getDbHandlerAndSessionId();
  TDetectResult result;
  db_handler->detect_column_types(result, session_id, getTestGlobPath(), getCopyParams());
  assertDetectResult(result);
}

TEST_P(ThriftFileGlobbingTest, DetectWithNonExistentGlobPath) {
  executeLambdaAndAssertException(
      [this] {
        const auto& [db_handler, session_id] = getDbHandlerAndSessionId();
        TDetectResult result;
        db_handler->detect_column_types(
            result, session_id, getNonExistentGlobPath(), getCopyParams());
      },
      "File or directory \"" + getNonExistentGlobPath() + "\" does not exist.");
}

TEST_P(ThriftFileGlobbingTest, Import) {
  sqlAndCompareResult("SELECT * FROM " + test_table_name_ + ";", {});
  importTable(getTestGlobPath());
  sqlAndCompareResult("SELECT COUNT(*) FROM " + test_table_name_ + ";",
                      {{getTestImportRowCount()}});
  if (isParquetImport() || isDelimitedImport()) {
    sqlAndCompareResult("SELECT * FROM " + test_table_name_ + " ORDER BY i;",
                        {{i(1)}, {i(2)}});
  }
}

TEST_P(ThriftFileGlobbingTest, ImportWithNonExistentGlobPath) {
  executeLambdaAndAssertException(
      [this] { importTable(getNonExistentGlobPath()); },
      "File or directory \"" + getNonExistentGlobPath() + "\" does not exist.");
}

TEST_P(ThriftFileGlobbingTest, DetectEmptyDirectory) {
  boost::filesystem::create_directory(empty_dir_path_);
  std::string error_message{"detect_column_types error: "};
  if (isGeoImport()) {
    error_message +=
        "openGDALDataSource Error: Unable to open geo file " + getEmptyDirectoryPath();
  } else if (isRasterImport()) {
    error_message +=
        "Raster Importer: Unable to open raster file " + getEmptyDirectoryPath();
  } else if (isParquetImport()) {
    error_message += "No file found at \"" + getEmptyDirectoryPath() + "\"";
  } else if (isDelimitedImport()) {
    error_message += "No rows found in: test_import_empty_dir";
  } else {
    UNREACHABLE() << "Unexpected import type: " << GetParam();
  }
  executeLambdaAndAssertException(
      [this] {
        const auto& [db_handler, session_id] = getDbHandlerAndSessionId();
        TDetectResult result;
        db_handler->detect_column_types(
            result, session_id, getEmptyDirectoryPath(), getCopyParams());
      },
      error_message);
}

INSTANTIATE_TEST_SUITE_P(DifferentImportTypes,
                         ThriftFileGlobbingTest,
                         testing::Values("delimited", "parquet", "geo", "raster"),
                         [](const auto& param_info) { return param_info.param; });

class ThriftDetectGeoFileTest : public DBHandlerTestFixture {
 protected:
  const TCopyParams getCopyParams() const {
    TCopyParams copy_params;
    copy_params.source_type = TSourceType::GEO_FILE;
    return copy_params;
  }

  const std::string getTestFile() const {
    return boost::filesystem::canonical(
               "../../Tests/ImportGeoTableTest/datafiles/text_column.geojson")
        .string();
  }

  void assertDetectResult(const TDetectResult& result) {
    const auto& row_set = result.row_set;
    ASSERT_EQ(row_set.row_desc.size(), static_cast<size_t>(3));
    for (const auto& row : row_set.rows) {
      ASSERT_EQ(row.cols.size(), static_cast<size_t>(3));
    }

    ASSERT_EQ(row_set.row_desc[0].col_name, "test");
    ASSERT_EQ(row_set.row_desc[0].col_type.type, TDatumType::STR);
    ASSERT_EQ(row_set.row_desc[0].col_type.encoding, TEncodingType::type::DICT);
    ASSERT_EQ(row_set.row_desc[0].col_type.comp_param, 0);
    // Detection proposes an encoding before the table or dictionary exists.
    EXPECT_FALSE(row_set.row_desc[0].col_type.__isset.dict_key);
    EXPECT_EQ("TEXT", thrift_to_name(row_set.row_desc[0].col_type));

    ASSERT_EQ(row_set.row_desc[1].col_name, "test_mls");
    ASSERT_EQ(row_set.row_desc[1].col_type.type, TDatumType::STR);
    ASSERT_EQ(row_set.row_desc[1].col_type.encoding, TEncodingType::type::DICT);
    ASSERT_EQ(row_set.row_desc[1].col_type.comp_param, 0);

    ASSERT_EQ(row_set.row_desc[2].col_name, "geom");
    ASSERT_EQ(row_set.row_desc[2].col_type.type, TDatumType::MULTILINESTRING);
    ASSERT_EQ(row_set.row_desc[2].col_type.encoding, TEncodingType::type::GEOINT);
    ASSERT_EQ(row_set.row_desc[2].col_type.comp_param, 32);
    EXPECT_EQ("GEOMETRY(MULTILINESTRING, 4326)",
              thrift_to_name(row_set.row_desc[2].col_type));
  }
};

TEST_F(ThriftDetectGeoFileTest, EncodedTextColumnUsesTransientDictionary) {
  auto [db_handler, session_id] = getDbHandlerAndSessionId();
  TDetectResult result;
  db_handler->detect_column_types(result, session_id, getTestFile(), getCopyParams());
  assertDetectResult(result);
}

int main(int argc, char** argv) {
  TestHelpers::init_logger_stderr_only(argc, argv);
  testing::InitGoogleTest(&argc, argv);

#ifdef HAVE_AWS_S3
  heavydb_aws_sdk::init_sdk();
#endif

  Geospatial::GDAL::init();

  int err{0};
  try {
    testing::AddGlobalTestEnvironment(new DBHandlerTestEnvironment);
    err = RUN_ALL_TESTS();
  } catch (const std::exception& e) {
    LOG(ERROR) << e.what();
  }

#ifdef HAVE_AWS_S3
  heavydb_aws_sdk::shutdown_sdk();
#endif

  return err;
}
