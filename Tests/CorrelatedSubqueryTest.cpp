/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../QueryRunner/QueryRunner.h"
#include "../QueryEngine/InValuesBitmap.h"

#include <gtest/gtest.h>

#include <ctime>
#include <iostream>
#include "../QueryEngine/ArrowResultSet.h"
#include "../QueryEngine/Execute.h"
#include "../QueryEngine/Visitors/SQLOperatorDetector.h"
#include "TestHelpers.h"

#ifndef BASE_PATH
#define BASE_PATH "./tmp"
#endif

using QR = QueryRunner::QueryRunner;
extern bool g_enable_parallel_in_values_bitmap;
extern size_t g_in_clause_num_elem_skip_bitmap;
extern size_t g_watchdog_in_clause_max_num_elem_non_bitmap;
extern int64_t g_bitmap_memory_limit;
extern unsigned g_trivial_loop_join_threshold;

bool skip_tests_on_gpu(const ExecutorDeviceType device_type) {
#ifdef HAVE_CUDA
  return device_type == ExecutorDeviceType::GPU && !(QR::get()->gpusPresent());
#else
  return device_type == ExecutorDeviceType::GPU;
#endif
}

void setupTest(std::string valueType, int factsCount, int lookupCount) {
  QR::get()->runDDLStatement("DROP TABLE IF EXISTS test_facts;");
  QR::get()->runDDLStatement("DROP TABLE IF EXISTS test_lookup;");

  QR::get()->runDDLStatement("CREATE TABLE test_facts (id int, val " + valueType +
                             ", lookup_id int) WITH(fragment_size=3);");
  QR::get()->runDDLStatement("CREATE TABLE test_lookup (id int, val " + valueType + ");");

  // populate facts table
  for (int i = 0; i < factsCount; i++) {
    int id = i;
    int val = i;
    QR::get()->runSQL("INSERT INTO test_facts VALUES(" + std::to_string(id) + ", " +
                          std::to_string(val) + ", null); ",
                      ExecutorDeviceType::CPU);
  }

  // populate lookup table
  for (int i = 0; i < lookupCount; i++) {
    int id = i;
    int val = i;
    QR::get()->runSQL("INSERT INTO test_lookup VALUES(" + std::to_string(id) + ", " +
                          std::to_string(val) + "); ",
                      ExecutorDeviceType::CPU);
  }
}

auto getIntValue(const TargetValue& mapd_variant) {
  const auto scalar_mapd_variant = boost::get<ScalarTargetValue>(&mapd_variant);
  const auto mapd_val_as_p = boost::get<int64_t>(scalar_mapd_variant);
  const auto mapd_val = *mapd_val_as_p;
  return mapd_val;
};

auto getDoubleValue(const TargetValue& mapd_variant) {
  const auto scalar_mapd_variant = boost::get<ScalarTargetValue>(&mapd_variant);
  const auto mapd_val_as_p = boost::get<double>(scalar_mapd_variant);
  const auto mapd_val = *mapd_val_as_p;
  return mapd_val;
};

auto getValue(const TargetValue& mapd_variant) {
  const auto scalar_mapd_variant = boost::get<ScalarTargetValue>(&mapd_variant);
  const auto mapd_valf_as_p = boost::get<float>(scalar_mapd_variant);
  const auto mapd_vald_as_p = boost::get<double>(scalar_mapd_variant);
  const auto mapd_vali_as_p = boost::get<int64_t>(scalar_mapd_variant);
  const auto mapd_as_str_p = boost::get<NullableString>(scalar_mapd_variant);

  if (mapd_valf_as_p) {
    return (double)*mapd_valf_as_p;
  } else if (mapd_vald_as_p) {
    const auto mapd_val = *mapd_vald_as_p;
    return mapd_val;
  } else if (mapd_vali_as_p) {
    const auto mapd_val = *mapd_vali_as_p;
    return (double)mapd_val;
  } else if (mapd_as_str_p) {
    const auto mapd_str_notnull = boost::get<std::string>(mapd_as_str_p);
    return (double)std::stoi(*mapd_str_notnull);
  }

  throw std::runtime_error("Unexpected variant");
};

void checkSingleValueErrorCode(std::string const& query, ExecutorDeviceType dt) {
  std::string expected_exception_msg{"SINGLE_VALUE_FOUND_MULTIPLE_VALUES"};
  ASSERT_TRUE(QR::get()->runSQLThrowingException(query, expected_exception_msg, dt))
      << "The test should return std::runtime_error having error code: "
         "SINGLE_VALUE_FOUND_MULTIPLE_VALUES";
}

void runSingleValueTestValidation(std::string colType, ExecutorDeviceType dt) {
  checkSingleValueErrorCode("SELECT SINGLE_VALUE(id) FROM test_facts;", dt);
  checkSingleValueErrorCode("SELECT SINGLE_VALUE(id) FROM test_facts group by val;", dt);
  {
    auto results = QR::get()->runSQL("SELECT SINGLE_VALUE(val) FROM test_facts;", dt);
    ASSERT_EQ(uint64_t(1), results->rowCount());
    const auto select_crt_row = results->getNextRow(true, true);
    auto val = getValue(select_crt_row[0]);
    ASSERT_EQ(1, val);
  }

  {
    auto results = QR::get()->runSQL(
        "SELECT id, SINGLE_VALUE(val) FROM test_facts GROUP BY id ORDER BY id;", dt);
    ASSERT_EQ(uint64_t(3), results->rowCount());
    auto select_crt_row = results->getNextRow(true, true);
    ASSERT_EQ(1, getValue(select_crt_row[0]));
    ASSERT_EQ(1, getValue(select_crt_row[1]));
    select_crt_row = results->getNextRow(true, true);
    ASSERT_EQ(2, getValue(select_crt_row[0]));
    ASSERT_EQ(1, getValue(select_crt_row[1]));
    select_crt_row = results->getNextRow(true, true);
    ASSERT_EQ(3, getValue(select_crt_row[0]));
    ASSERT_EQ(1, getValue(select_crt_row[1]));
  }

  if (colType.find("CHAR") == std::string::npos) {
    auto results = QR::get()->runSQL(
        "SELECT id+1, val FROM (SELECT id, SINGLE_VALUE(val) as val FROM test_facts "
        "GROUP BY id) ORDER BY id;",
        dt);
    ASSERT_EQ(uint64_t(3), results->rowCount());
    auto select_crt_row = results->getNextRow(true, true);
    ASSERT_EQ(2, getValue(select_crt_row[0]));
    ASSERT_EQ(1, getValue(select_crt_row[1]));
    select_crt_row = results->getNextRow(true, true);
    ASSERT_EQ(3, getValue(select_crt_row[0]));
    ASSERT_EQ(1, getValue(select_crt_row[1]));
    select_crt_row = results->getNextRow(true, true);
    ASSERT_EQ(4, getValue(select_crt_row[0]));
    ASSERT_EQ(1, getValue(select_crt_row[1]));
  }
}

void runSingleValueTest(std::string colType, ExecutorDeviceType dt) {
  if (skip_tests_on_gpu(dt)) {
    return;
  }

  QR::get()->runDDLStatement("DROP TABLE IF EXISTS test_facts;");
  QR::get()->runDDLStatement("CREATE TABLE test_facts (id " + colType + ", val " +
                             colType + ") WITH(fragment_size=3);");

  QR::get()->runSQL("INSERT INTO test_facts VALUES(1, 1);", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_facts VALUES(2, 1);", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_facts VALUES(3, 1);", ExecutorDeviceType::CPU);

  runSingleValueTestValidation(colType, dt);

  QR::get()->runSQL("INSERT INTO test_facts VALUES(1, 1);", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_facts VALUES(2, 1);", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_facts VALUES(3, 1);", ExecutorDeviceType::CPU);

  runSingleValueTestValidation(colType, dt);

  QR::get()->runSQL("INSERT INTO test_facts VALUES(1, null); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_facts VALUES(2, 1); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_facts VALUES(3, 1); ", ExecutorDeviceType::CPU);

  QR::get()->runSQL("INSERT INTO test_facts VALUES(1, 1); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_facts VALUES(2, null); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_facts VALUES(3, 1); ", ExecutorDeviceType::CPU);

  QR::get()->runSQL("INSERT INTO test_facts VALUES(1, 1); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_facts VALUES(2, 1); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_facts VALUES(3, null); ", ExecutorDeviceType::CPU);

  runSingleValueTestValidation(colType, dt);

  QR::get()->runSQL("INSERT INTO test_facts VALUES(1, 2); ", ExecutorDeviceType::CPU);

  checkSingleValueErrorCode("SELECT SINGLE_VALUE(id) FROM test_facts;", dt);
  checkSingleValueErrorCode("SELECT SINGLE_VALUE(id) FROM test_facts group by val;", dt);

  checkSingleValueErrorCode("SELECT SINGLE_VALUE(val) FROM test_facts;", dt);
  checkSingleValueErrorCode(
      "SELECT id, SINGLE_VALUE(val) FROM test_facts GROUP BY id ORDER BY id;", dt);

  {
    auto results = QR::get()->runSQL(
        "SELECT id, SINGLE_VALUE(val) FROM test_facts WHERE id NOT IN (CAST (1 as  " +
            colType +
            " )) GROUP BY id ORDER BY "
            "id;",
        dt);
    ASSERT_EQ(uint64_t(2), results->rowCount());
    auto select_crt_row = results->getNextRow(true, true);
    ASSERT_EQ(2, getValue(select_crt_row[0]));
    ASSERT_EQ(1, getValue(select_crt_row[1]));
    select_crt_row = results->getNextRow(true, true);
    ASSERT_EQ(3, getValue(select_crt_row[0]));
    ASSERT_EQ(1, getValue(select_crt_row[1]));
  }
}

TEST(Select, SingleValue) {
  for (auto dt : {ExecutorDeviceType::CPU, ExecutorDeviceType::GPU}) {
    runSingleValueTest("TINYINT", dt);
    runSingleValueTest("SMALLINT", dt);
    runSingleValueTest("INTEGER", dt);
    runSingleValueTest("BIGINT", dt);
    runSingleValueTest("DECIMAL(10,2)", dt);
    runSingleValueTest("FLOAT", dt);
    runSingleValueTest("DOUBLE", dt);
    runSingleValueTest("VARCHAR(10)", dt);
  }
}

TEST(Select, Correlated) {
  int factsCount = 13;
  int lookupCount = 5;
  setupTest("int", factsCount, lookupCount);
  std::string sql =
      "SELECT id, val, (SELECT test_lookup.id FROM test_lookup WHERE "
      "test_lookup.val = test_facts.val) as lookup_id FROM test_facts";
  auto results = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  ASSERT_EQ(static_cast<uint32_t>(factsCount), results->rowCount());

  auto INT_NULL_SENTINEL = inline_int_null_val(SQLTypeInfo(kINT, false));

  for (int i = 0; i < factsCount; i++) {
    const auto select_crt_row = results->getNextRow(true, false);
    auto id = getIntValue(select_crt_row[0]);
    auto val = getIntValue(select_crt_row[1]);
    auto lookupId = getIntValue(select_crt_row[2]);

    ASSERT_EQ(id, val);

    if (id < lookupCount) {
      ASSERT_EQ(lookupId, id);
    } else {
      ASSERT_EQ(lookupId, INT_NULL_SENTINEL);
    }
  }
}

TEST(Select, CorrelatedWithDouble) {
  int factsCount = 13;
  int lookupCount = 5;
  setupTest("double", factsCount, lookupCount);
  std::string sql =
      "SELECT id, val, (SELECT test_lookup.id FROM test_lookup WHERE "
      "test_lookup.val = test_facts.val) as lookup_id FROM test_facts";
  auto results = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  ASSERT_EQ(static_cast<uint32_t>(factsCount), results->rowCount());

  auto INT_NULL_SENTINEL = inline_int_null_val(SQLTypeInfo(kINT, false));

  for (int i = 0; i < factsCount; i++) {
    const auto select_crt_row = results->getNextRow(true, false);
    auto id = getIntValue(select_crt_row[0]);
    auto val = getDoubleValue(select_crt_row[1]);
    auto lookupId = getIntValue(select_crt_row[2]);

    ASSERT_EQ(id, val);

    if (id < lookupCount) {
      ASSERT_EQ(lookupId, id);
    } else {
      ASSERT_EQ(lookupId, INT_NULL_SENTINEL);
    }
  }
}

TEST(Select, CorrelatedWithInnerDuplicatesFails) {
  int factsCount = 13;
  int lookupCount = 5;

  setupTest("int", factsCount, lookupCount);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(5, 0); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(6, 1); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(7, 2); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(8, 3); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(9, 4); ", ExecutorDeviceType::CPU);

  std::string sql =
      "SELECT id, val, (SELECT test_lookup.id FROM test_lookup WHERE test_lookup.val = "
      "test_facts.val) as lookup_id FROM test_facts";
  checkSingleValueErrorCode(sql, ExecutorDeviceType::CPU);
}

TEST(Select, CorrelatedWithInnerDuplicatesAndMinId) {
  int factsCount = 13;
  int lookupCount = 5;

  setupTest("int", factsCount, lookupCount);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(5, 0); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(6, 1); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(7, 2); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(8, 3); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(9, 4); ", ExecutorDeviceType::CPU);

  std::string sql =
      "SELECT id, val, (SELECT MIN(test_lookup.id) FROM test_lookup WHERE "
      "test_lookup.val = test_facts.val) as lookup_id FROM test_facts";
  auto results = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  ASSERT_EQ(static_cast<uint32_t>(factsCount), results->rowCount());

  auto INT_NULL_SENTINEL = inline_int_null_val(SQLTypeInfo(kINT, false));

  for (int i = 0; i < factsCount; i++) {
    const auto select_crt_row = results->getNextRow(true, false);
    auto id = getIntValue(select_crt_row[0]);
    auto val = getIntValue(select_crt_row[1]);
    auto lookupId = getIntValue(select_crt_row[2]);

    ASSERT_EQ(id, val);

    if (id < lookupCount) {
      ASSERT_EQ(lookupId, id);
    } else {
      ASSERT_EQ(lookupId, INT_NULL_SENTINEL);
    }
  }
}

TEST(Select, DISABLED_CorrelatedWithInnerDuplicatesDescIdOrder) {
  // this test is disabled, because the inner ordering does not work
  int factsCount = 13;
  int lookupCount = 5;

  setupTest("int", factsCount, lookupCount);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(5, 0); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(6, 1); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(7, 2); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(8, 3); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(9, 4); ", ExecutorDeviceType::CPU);

  std::string sql =
      "SELECT id, val, (SELECT test_lookup.id FROM test_lookup WHERE "
      "test_lookup.val = test_facts.val ORDER BY test_lookup.id DESC LIMIT 1) as "
      "lookup_id FROM test_facts";
  auto results = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  ASSERT_EQ(static_cast<uint32_t>(factsCount), results->rowCount());

  auto INT_NULL_SENTINEL = inline_int_null_val(SQLTypeInfo(kINT, false));

  for (int i = 0; i < factsCount; i++) {
    const auto select_crt_row = results->getNextRow(true, false);
    auto id = getIntValue(select_crt_row[0]);
    auto val = getIntValue(select_crt_row[1]);
    auto lookupId = getIntValue(select_crt_row[2]);

    ASSERT_EQ(id, val);

    if (id < lookupCount) {
      ASSERT_EQ(lookupId, id);
    } else {
      ASSERT_EQ(lookupId, INT_NULL_SENTINEL);
    }
  }
}

TEST(Select, CorrelatedWithInnerDuplicatesAndMaxId) {
  int factsCount = 13;
  int lookupCount = 5;

  setupTest("int", factsCount, lookupCount);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(5, 0); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(6, 1); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(7, 2); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(8, 3); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(9, 4); ", ExecutorDeviceType::CPU);

  std::string sql =
      "SELECT id, val, (SELECT MAX(test_lookup.id) FROM test_lookup WHERE "
      "test_lookup.val = test_facts.val) as lookup_id FROM test_facts";
  auto results = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  ASSERT_EQ(static_cast<uint32_t>(factsCount), results->rowCount());

  auto INT_NULL_SENTINEL = inline_int_null_val(SQLTypeInfo(kINT, false));

  for (int i = 0; i < factsCount; i++) {
    const auto select_crt_row = results->getNextRow(true, false);
    auto id = getIntValue(select_crt_row[0]);
    auto val = getIntValue(select_crt_row[1]);
    auto lookupId = getIntValue(select_crt_row[2]);

    ASSERT_EQ(id, val);

    if (id < lookupCount) {
      ASSERT_EQ(lookupId, id + 5);
    } else {
      ASSERT_EQ(lookupId, INT_NULL_SENTINEL);
    }
  }
}

TEST(Select, DISABLED_CorrelatedWithInnerDuplicatesAndAscIdOrder) {
  // this test is disabled, because the inner ordering does not work
  int factsCount = 13;
  int lookupCount = 5;

  setupTest("int", factsCount, lookupCount);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(5, 0); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(6, 1); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(7, 2); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(8, 3); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(9, 4); ", ExecutorDeviceType::CPU);

  std::string sql =
      "SELECT id, val, (SELECT test_lookup.id FROM test_lookup WHERE "
      "test_lookup.val = test_facts.val ORDER BY test_lookup.id ASC LIMIT 1) as "
      "lookup_id FROM "
      "test_facts";
  auto results = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  ASSERT_EQ(static_cast<uint32_t>(factsCount), results->rowCount());

  auto INT_NULL_SENTINEL = inline_int_null_val(SQLTypeInfo(kINT, false));

  for (int i = 0; i < factsCount; i++) {
    const auto select_crt_row = results->getNextRow(true, false);
    auto id = getIntValue(select_crt_row[0]);
    auto val = getIntValue(select_crt_row[1]);
    auto lookupId = getIntValue(select_crt_row[2]);

    ASSERT_EQ(id, val);

    if (id < lookupCount) {
      ASSERT_EQ(lookupId, id + 5);
    } else {
      ASSERT_EQ(lookupId, INT_NULL_SENTINEL);
    }
  }
}

TEST(Select, CorrelatedWithOuterSortAscending) {
  int factsCount = 13;
  int lookupCount = 5;
  setupTest("int", factsCount, lookupCount);
  std::string sql =
      "SELECT id, val, (SELECT test_lookup.id FROM test_lookup WHERE "
      "test_lookup.val = test_facts.val) as lookup_id FROM test_facts ORDER BY id ASC";
  auto results = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  ASSERT_EQ(static_cast<uint32_t>(factsCount), results->rowCount());

  auto INT_NULL_SENTINEL = inline_int_null_val(SQLTypeInfo(kINT, false));

  for (int i = 0; i < factsCount; i++) {
    const auto select_crt_row = results->getNextRow(true, false);
    auto id = getIntValue(select_crt_row[0]);
    auto val = getIntValue(select_crt_row[1]);
    auto lookupId = getIntValue(select_crt_row[2]);

    ASSERT_EQ(id, i);
    ASSERT_EQ(id, val);

    if (id < lookupCount) {
      ASSERT_EQ(lookupId, id);
    } else {
      ASSERT_EQ(lookupId, INT_NULL_SENTINEL);
    }
  }
}

TEST(Select, CorrelatedWithOuterSortDescending) {
  int factsCount = 13;
  int lookupCount = 5;
  setupTest("int", factsCount, lookupCount);
  std::string sql =
      "SELECT id, val, (SELECT test_lookup.id FROM test_lookup WHERE "
      "test_lookup.val = test_facts.val) as lookup_id FROM test_facts ORDER BY id DESC";
  auto results = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  ASSERT_EQ(static_cast<uint32_t>(factsCount), results->rowCount());

  auto INT_NULL_SENTINEL = inline_int_null_val(SQLTypeInfo(kINT, false));

  for (int i = factsCount - 1; i >= 0; i--) {
    const auto select_crt_row = results->getNextRow(true, false);
    auto id = getIntValue(select_crt_row[0]);
    auto val = getIntValue(select_crt_row[1]);
    auto lookupId = getIntValue(select_crt_row[2]);

    ASSERT_EQ(id, i);
    ASSERT_EQ(id, val);

    if (id < lookupCount) {
      ASSERT_EQ(lookupId, id);
    } else {
      ASSERT_EQ(lookupId, INT_NULL_SENTINEL);
    }
  }
}

TEST(Select, CorrelatedWithInnerSortDisallowed) {
  int factsCount = 13;
  int lookupCount = 5;
  setupTest("int", factsCount, lookupCount);
  std::string sql =
      "SELECT id, (SELECT test_lookup.id FROM test_lookup WHERE test_lookup.val = "
      "test_facts.val LIMIT 1) as lookup_id FROM test_facts;";
  ASSERT_ANY_THROW(QR::get()->runSQL(sql, ExecutorDeviceType::CPU));

  sql =
      "SELECT id, (SELECT test_lookup.id FROM test_lookup WHERE test_lookup.val = "
      "test_facts.val LIMIT 1 OFFSET 1) as lookup_id FROM test_facts;";
  ASSERT_ANY_THROW(QR::get()->runSQL(sql, ExecutorDeviceType::CPU));

  sql =
      "SELECT id, (SELECT test_lookup.id FROM test_lookup WHERE test_lookup.val = "
      "test_facts.val ORDER BY test_lookup.id) as lookup_id FROM test_facts;";
  ASSERT_ANY_THROW(QR::get()->runSQL(sql, ExecutorDeviceType::CPU));

  sql =
      "SELECT id, (SELECT test_lookup.id FROM test_lookup WHERE test_lookup.val = "
      "test_facts.val ORDER BY test_lookup.id LIMIT 1) as lookup_id FROM test_facts;";
  ASSERT_ANY_THROW(QR::get()->runSQL(sql, ExecutorDeviceType::CPU));
}

TEST(Select, NonCorrelatedWithInnerSortAllowed) {
  int factsCount = 13;
  int lookupCount = 5;
  setupTest("int", factsCount, lookupCount);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(5, 0); ", ExecutorDeviceType::CPU);

  std::string sql =
      "SELECT id, (SELECT test_lookup.id FROM test_lookup WHERE test_lookup.val = 0 "
      "LIMIT 1) as lookup_id FROM test_facts;";
  ASSERT_NO_THROW(QR::get()->runSQL(sql, ExecutorDeviceType::CPU));

  sql =
      "SELECT id, (SELECT test_lookup.id FROM test_lookup WHERE test_lookup.val = 0 "
      "LIMIT 1 OFFSET 1 ) as lookup_id FROM test_facts;";
  ASSERT_NO_THROW(QR::get()->runSQL(sql, ExecutorDeviceType::CPU));

  sql =
      "SELECT id, (SELECT test_lookup.id FROM test_lookup WHERE test_lookup.val = 1 "
      "ORDER BY test_lookup.id) as lookup_id FROM test_facts;";
  ASSERT_NO_THROW(QR::get()->runSQL(sql, ExecutorDeviceType::CPU));

  sql =
      "SELECT id, (SELECT test_lookup.id FROM test_lookup WHERE test_lookup.val = 1 "
      "ORDER BY test_lookup.id LIMIT 1) as lookup_id FROM test_facts;";
  ASSERT_NO_THROW(QR::get()->runSQL(sql, ExecutorDeviceType::CPU));
}

TEST(Select, CorrelatedWhere) {
  int factsCount = 13;
  int lookupCount = 5;
  setupTest("int", factsCount, lookupCount);
  std::string sql =
      "SELECT id, val, lookup_id FROM test_facts WHERE (SELECT test_lookup.id "
      "FROM test_lookup WHERE test_lookup.val = test_facts.val) < 100 ORDER BY id ASC";
  auto results = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  ASSERT_EQ(static_cast<uint32_t>(lookupCount), results->rowCount());

  auto INT_NULL_SENTINEL = inline_int_null_val(SQLTypeInfo(kINT, false));

  for (int i = 0; i < 5; i++) {
    const auto select_crt_row = results->getNextRow(true, false);
    auto id = getIntValue(select_crt_row[0]);
    auto val = getIntValue(select_crt_row[1]);
    auto lookupId = getIntValue(select_crt_row[2]);

    ASSERT_EQ(id, val);
    ASSERT_EQ(lookupId, INT_NULL_SENTINEL);
  }
}

TEST(Select, CorrelatedWhereNull) {
  int factsCount = 13;
  int lookupCount = 5;
  setupTest("int", factsCount, lookupCount);
  std::string sql =
      "SELECT id, val, lookup_id FROM test_facts WHERE (SELECT test_lookup.id "
      "FROM test_lookup WHERE test_lookup.val = test_facts.val) IS NULL ORDER BY id ASC";
  auto results = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  ASSERT_EQ(static_cast<uint32_t>(factsCount - lookupCount), results->rowCount());

  auto INT_NULL_SENTINEL = inline_int_null_val(SQLTypeInfo(kINT, false));

  for (int i = lookupCount; i < factsCount; i++) {
    const auto select_crt_row = results->getNextRow(true, false);
    auto id = getIntValue(select_crt_row[0]);
    auto val = getIntValue(select_crt_row[1]);
    auto lookupId = getIntValue(select_crt_row[2]);

    ASSERT_EQ(id, val);
    ASSERT_EQ(lookupId, INT_NULL_SENTINEL);
  }
}

TEST(Update, Correlated) {
  int factsCount = 13;
  int lookupCount = 5;
  setupTest("int", factsCount, lookupCount);

  std::string sql =
      "UPDATE test_facts SET lookup_id = (SELECT test_lookup.id FROM test_lookup "
      "WHERE "
      "test_lookup.val = test_facts.val)";
  QR::get()->runSQL(sql, ExecutorDeviceType::CPU);

  sql = "SELECT id, val, lookup_id FROM test_facts";
  auto results = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  ASSERT_EQ(static_cast<uint32_t>(factsCount), results->rowCount());

  auto INT_NULL_SENTINEL = inline_int_null_val(SQLTypeInfo(kINT, false));

  for (int i = 0; i < factsCount; i++) {
    const auto select_crt_row = results->getNextRow(true, false);
    auto id = getIntValue(select_crt_row[0]);
    auto val = getIntValue(select_crt_row[1]);
    auto lookupId = getIntValue(select_crt_row[2]);

    ASSERT_EQ(id, val);

    if (id < lookupCount) {
      ASSERT_EQ(lookupId, id);
    } else {
      ASSERT_EQ(lookupId, INT_NULL_SENTINEL);
    }
  }
}

TEST(Update, CorrelatedTwoColumns) {
  int factsCount = 13;
  int lookupCount = 5;
  setupTest("int", factsCount, lookupCount);

  std::string sql =
      "UPDATE test_facts SET val = val+1, lookup_id = (SELECT test_lookup.id "
      "FROM test_lookup "
      "WHERE "
      "test_lookup.val = test_facts.val)";
  QR::get()->runSQL(sql, ExecutorDeviceType::CPU);

  sql = "SELECT id, val, lookup_id FROM test_facts";
  auto results = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  ASSERT_EQ(static_cast<uint32_t>(factsCount), results->rowCount());

  auto INT_NULL_SENTINEL = inline_int_null_val(SQLTypeInfo(kINT, false));

  for (int i = 0; i < factsCount; i++) {
    const auto select_crt_row = results->getNextRow(true, false);
    auto id = getIntValue(select_crt_row[0]);
    auto val = getIntValue(select_crt_row[1]);
    auto lookupId = getIntValue(select_crt_row[2]);

    ASSERT_EQ(id + 1, val);

    if (id < lookupCount) {
      ASSERT_EQ(lookupId, id);
    } else {
      ASSERT_EQ(lookupId, INT_NULL_SENTINEL);
    }
  }
}
TEST(Update, CorrelatedWithWhere) {
  int factsCount = 13;
  int lookupCount = 5;
  setupTest("int", factsCount, lookupCount);

  std::string sql = "UPDATE test_facts SET lookup_id = 0;";
  QR::get()->runSQL(sql, ExecutorDeviceType::CPU);

  sql =
      "UPDATE test_facts SET lookup_id = (SELECT test_lookup.id FROM test_lookup "
      "WHERE "
      "test_lookup.val = test_facts.val) WHERE id < 10";
  QR::get()->runSQL(sql, ExecutorDeviceType::CPU);

  sql = "SELECT id, val, lookup_id FROM test_facts";
  auto results = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  ASSERT_EQ(static_cast<uint32_t>(factsCount), results->rowCount());

  auto INT_NULL_SENTINEL = inline_int_null_val(SQLTypeInfo(kINT, false));

  for (int i = 0; i < factsCount; i++) {
    const auto select_crt_row = results->getNextRow(true, false);
    auto id = getIntValue(select_crt_row[0]);
    auto val = getIntValue(select_crt_row[1]);
    auto lookupId = getIntValue(select_crt_row[2]);

    ASSERT_EQ(id, val);

    if (id < lookupCount) {
      ASSERT_EQ(lookupId, id);
    } else if (id >= 10) {
      ASSERT_EQ(lookupId, 0);
    } else {
      ASSERT_EQ(lookupId, INT_NULL_SENTINEL);
    }
  }
}

TEST(Update, CorrelatedWithTwoJoinConditions) {
  int factsCount = 13;
  int lookupCount = 5;
  setupTest("int", factsCount, lookupCount);

  std::string sql = "UPDATE test_facts SET lookup_id = 0;";
  QR::get()->runSQL(sql, ExecutorDeviceType::CPU);

  sql =
      "UPDATE test_facts SET lookup_id = (SELECT test_lookup.id FROM test_lookup "
      "WHERE "
      "val = test_facts.val AND id < 4)";
  QR::get()->runSQL(sql, ExecutorDeviceType::CPU);

  sql = "SELECT id, val, lookup_id FROM test_facts";
  auto results = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  ASSERT_EQ(static_cast<uint32_t>(factsCount), results->rowCount());

  auto INT_NULL_SENTINEL = inline_int_null_val(SQLTypeInfo(kINT, false));

  for (int i = 0; i < factsCount; i++) {
    const auto select_crt_row = results->getNextRow(true, false);
    auto id = getIntValue(select_crt_row[0]);
    auto val = getIntValue(select_crt_row[1]);
    auto lookupId = getIntValue(select_crt_row[2]);

    ASSERT_EQ(id, val);

    if (id < lookupCount - 1) {
      ASSERT_EQ(lookupId, id);
    } else {
      ASSERT_EQ(lookupId, INT_NULL_SENTINEL);
    }
  }
}

TEST(Update, MultipleCorrelatedDisallowed) {
  int factsCount = 13;
  int lookupCount = 5;
  setupTest("int", factsCount, lookupCount);

  QR::get()->runDDLStatement("DROP TABLE IF EXISTS test_lookup_where;");

  QR::get()->runDDLStatement("CREATE TABLE test_lookup_where (id int, val int);");

  // populate lookup table_join
  for (int i = 0; i < lookupCount; i++) {
    int id = i;
    int val = i;
    QR::get()->runSQL("INSERT INTO test_lookup_where VALUES(" + std::to_string(id) +
                          ", " + std::to_string(val) + "); ",
                      ExecutorDeviceType::CPU);
  }

  std::string sql = "UPDATE test_facts SET lookup_id = 0;";
  QR::get()->runSQL(sql, ExecutorDeviceType::CPU);

  sql =
      "UPDATE test_facts SET lookup_id = 1 WHERE (SELECT id FROM "
      "test_lookup_where WHERE "
      "val=test_facts.val) > 10";
  ASSERT_NO_THROW(QR::get()->runSQL(sql, ExecutorDeviceType::CPU));

  sql =
      "UPDATE test_facts SET lookup_id = (SELECT test_lookup.id FROM test_lookup "
      "WHERE val = test_facts.val) WHERE (SELECT SAMPLE(id) FROM test_lookup_where WHERE "
      "val=test_facts.val) < 10";
  ASSERT_ANY_THROW(QR::get()->runSQL(sql, ExecutorDeviceType::CPU));

  sql =
      "UPDATE test_facts SET lookup_id = (SELECT test_lookup.id FROM test_lookup "
      "WHERE val = test_facts.val), val=(SELECT id FROM test_lookup_where WHERE "
      "val=test_facts.val);";
  ASSERT_ANY_THROW(QR::get()->runSQL(sql, ExecutorDeviceType::CPU));
}

// until we get UPDATES with multiple correlated sub-queries working
TEST(Update, DISABLED_CorrelatedWithSingleCorrelatedWhere) {
  int factsCount = 13;
  int lookupCount = 5;
  setupTest("int", factsCount, lookupCount);

  QR::get()->runDDLStatement("DROP TABLE IF EXISTS test_lookup_where;");

  QR::get()->runDDLStatement("CREATE TABLE test_lookup_where (id int, val int);");

  // populate lookup table_join
  for (int i = 0; i < lookupCount; i++) {
    int id = i;
    int val = i;
    QR::get()->runSQL("INSERT INTO test_lookup_where VALUES(" + std::to_string(id) +
                          ", " + std::to_string(val) + "); ",
                      ExecutorDeviceType::CPU);
  }

  std::string sql = "UPDATE test_facts SET lookup_id = 0;";
  QR::get()->runSQL(sql, ExecutorDeviceType::CPU);

  sql =
      "UPDATE test_facts SET lookup_id = (SELECT test_lookup.id FROM test_lookup "
      "WHERE val = test_facts.val) WHERE (SELECT id FROM test_lookup_where WHERE "
      "val=test_facts.val) < 10";
  QR::get()->runSQL(sql, ExecutorDeviceType::CPU);

  sql = "SELECT id, val, lookup_id FROM test_facts";
  auto results = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  ASSERT_EQ(static_cast<uint32_t>(factsCount), results->rowCount());

  auto INT_NULL_SENTINEL = inline_int_null_val(SQLTypeInfo(kINT, false));

  for (int i = 0; i < factsCount; i++) {
    const auto select_crt_row = results->getNextRow(true, false);
    auto id = getIntValue(select_crt_row[0]);
    auto val = getIntValue(select_crt_row[1]);
    auto lookupId = getIntValue(select_crt_row[2]);

    ASSERT_EQ(id, val);

    if (id < lookupCount) {
      ASSERT_EQ(lookupId, id);
    } else if (id < 10) {
      ASSERT_EQ(lookupId, INT_NULL_SENTINEL);
    } else {
      ASSERT_EQ(lookupId, 0);
    }
  }
}

TEST(Update, CorrelatedWithJoinInSubquery) {
  int factsCount = 13;
  int lookupCount = 5;
  setupTest("int", factsCount, lookupCount);

  QR::get()->runDDLStatement("DROP TABLE IF EXISTS test_lookup_join;");

  QR::get()->runDDLStatement("CREATE TABLE test_lookup_join (id int, val int);");

  // populate lookup table_join
  for (int i = 0; i < lookupCount; i++) {
    int id = i;
    int val = i;
    QR::get()->runSQL("INSERT INTO test_lookup_join VALUES(" + std::to_string(id) + ", " +
                          std::to_string(val) + "); ",
                      ExecutorDeviceType::CPU);
  }

  std::string sql =
      "UPDATE test_facts SET lookup_id = (SELECT test_lookup_join.id FROM "
      "test_lookup JOIN test_lookup_join ON test_lookup_join.val=test_lookup.val "
      "WHERE "
      "test_lookup.val = test_facts.val )";
  QR::get()->runSQL(sql, ExecutorDeviceType::CPU);

  sql = "SELECT id, val, lookup_id FROM test_facts";
  auto results = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  ASSERT_EQ(static_cast<uint32_t>(factsCount), results->rowCount());

  auto INT_NULL_SENTINEL = inline_int_null_val(SQLTypeInfo(kINT, false));

  for (int i = 0; i < factsCount; i++) {
    const auto select_crt_row = results->getNextRow(true, false);
    auto id = getIntValue(select_crt_row[0]);
    auto val = getIntValue(select_crt_row[1]);
    auto lookupId = getIntValue(select_crt_row[2]);

    ASSERT_EQ(id, val);

    if (id < lookupCount) {
      ASSERT_EQ(lookupId, id);
    } else {
      ASSERT_EQ(lookupId, INT_NULL_SENTINEL);
    }
  }
}

TEST(Update, CorrelatedWithDouble) {
  int factsCount = 13;
  int lookupCount = 5;
  setupTest("double", factsCount, lookupCount);

  std::string sql =
      "UPDATE test_facts SET lookup_id = (SELECT test_lookup.id FROM test_lookup "
      "WHERE "
      "test_lookup.val = test_facts.val)";
  QR::get()->runSQL(sql, ExecutorDeviceType::CPU);

  sql = "SELECT id, val, lookup_id FROM test_facts";
  auto results = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  ASSERT_EQ(static_cast<uint32_t>(factsCount), results->rowCount());

  auto INT_NULL_SENTINEL = inline_int_null_val(SQLTypeInfo(kINT, false));

  for (int i = 0; i < factsCount; i++) {
    const auto select_crt_row = results->getNextRow(true, false);
    auto id = getIntValue(select_crt_row[0]);
    auto val = getDoubleValue(select_crt_row[1]);
    auto lookupId = getIntValue(select_crt_row[2]);

    ASSERT_EQ(id, val);

    if (id < lookupCount) {
      ASSERT_EQ(lookupId, id);
    } else {
      ASSERT_EQ(lookupId, INT_NULL_SENTINEL);
    }
  }
}

TEST(Update, CorrelatedWithGeo) {
  int factsCount = 13;
  int lookupCount = 5;

  QR::get()->runDDLStatement("DROP TABLE IF EXISTS test_facts;");
  QR::get()->runDDLStatement("DROP TABLE IF EXISTS test_lookup;");

  QR::get()->runDDLStatement(
      "CREATE TABLE test_facts (id int, pt point, lookup_id int) WITH(fragment_size=3);");
  QR::get()->runDDLStatement("CREATE TABLE test_lookup (id int, poly POLYGON);");

  for (int i = 0; i < factsCount; i++) {
    std::string sql = "INSERT INTO test_facts VALUES(" + std::to_string(i) +
                      ", 'POINT (" + std::to_string(double(i) + 0.5) + " " +
                      std::to_string(double(i) + 0.5) + ")', NULL);";
    QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  }

  for (int i = 0; i < lookupCount; i++) {
    std::string sql = "INSERT INTO test_lookup VALUES(" + std::to_string(i) +
                      ", 'POLYGON((" + std::to_string(i) + " " + std::to_string(i) +
                      ", " + std::to_string(i) + " " + std::to_string(i + 1) + ", " +
                      std::to_string(i + 1) + " " + std::to_string(i + 1) + ", " +
                      std::to_string(i + 1) + " " + std::to_string(i) + "))');";
    QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  }

  std::string sql =
      "UPDATE test_facts SET lookup_id = (SELECT test_lookup.id FROM test_lookup "
      "WHERE "
      "ST_CONTAINS(poly, pt))";
  QR::get()->runSQL(sql, ExecutorDeviceType::CPU);

  sql = "SELECT id, lookup_id FROM test_facts ORDER BY id;";
  auto results = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  ASSERT_EQ(static_cast<uint32_t>(factsCount), results->rowCount());

  auto INT_NULL_SENTINEL = inline_int_null_val(SQLTypeInfo(kINT, false));

  for (int i = 0; i < factsCount; i++) {
    const auto select_crt_row = results->getNextRow(true, false);
    auto id = getIntValue(select_crt_row[0]);
    auto lookupId = getIntValue(select_crt_row[1]);

    if (id < lookupCount) {
      ASSERT_EQ(lookupId, id);
    } else {
      ASSERT_EQ(lookupId, INT_NULL_SENTINEL);
    }
  }
}

TEST(Update, CorrelatedWithInnerDuplicatesFails) {
  int factsCount = 13;
  int lookupCount = 5;

  setupTest("int", factsCount, lookupCount);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(5, 0); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(6, 1); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(7, 2); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(8, 3); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(9, 4); ", ExecutorDeviceType::CPU);

  std::string sql =
      "UPDATE test_facts SET lookup_id = (SELECT test_lookup.id FROM test_lookup WHERE "
      "test_lookup.val = test_facts.val)";
  checkSingleValueErrorCode(sql, ExecutorDeviceType::CPU);
}

TEST(Update, CorrelatedWithInnerDuplicatesAndMinId) {
  int factsCount = 13;
  int lookupCount = 5;

  setupTest("int", factsCount, lookupCount);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(5, 0); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(6, 1); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(7, 2); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(8, 3); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(9, 4); ", ExecutorDeviceType::CPU);

  std::string sql =
      "UPDATE test_facts SET lookup_id = (SELECT MIN(test_lookup.id) FROM test_lookup "
      "WHERE "
      "test_lookup.val = test_facts.val)";
  QR::get()->runSQL(sql, ExecutorDeviceType::CPU);

  sql = "SELECT id, val, lookup_id FROM test_facts";
  auto results = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  ASSERT_EQ(static_cast<uint32_t>(factsCount), results->rowCount());

  auto INT_NULL_SENTINEL = inline_int_null_val(SQLTypeInfo(kINT, false));

  for (int i = 0; i < factsCount; i++) {
    const auto select_crt_row = results->getNextRow(true, false);
    auto id = getIntValue(select_crt_row[0]);
    auto val = getIntValue(select_crt_row[1]);
    auto lookupId = getIntValue(select_crt_row[2]);

    ASSERT_EQ(id, val);

    if (id < lookupCount) {
      ASSERT_EQ(lookupId, id);
    } else {
      ASSERT_EQ(lookupId, INT_NULL_SENTINEL);
    }
  }
}

TEST(Update, DISABLED_CorrelatedWithInnerDuplicatesDescIdOrder) {
  // this test is disabled, because the inner ordering does not work
  int factsCount = 13;
  int lookupCount = 5;

  setupTest("int", factsCount, lookupCount);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(5, 0); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(6, 1); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(7, 2); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(8, 3); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(9, 4); ", ExecutorDeviceType::CPU);

  std::string sql =
      "UPDATE test_facts SET lookup_id = (SELECT MIN(test_lookup.id) FROM test_lookup "
      "WHERE "
      "test_lookup.val = test_facts.val ORDER BY test_lookup.id DeSC LIMIT 1)";
  QR::get()->runSQL(sql, ExecutorDeviceType::CPU);

  sql = "SELECT id, val, lookup_id FROM test_facts";
  auto results = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  ASSERT_EQ(static_cast<uint32_t>(factsCount), results->rowCount());

  auto INT_NULL_SENTINEL = inline_int_null_val(SQLTypeInfo(kINT, false));

  for (int i = 0; i < factsCount; i++) {
    const auto select_crt_row = results->getNextRow(true, false);
    auto id = getIntValue(select_crt_row[0]);
    auto val = getIntValue(select_crt_row[1]);
    auto lookupId = getIntValue(select_crt_row[2]);

    ASSERT_EQ(id, val);

    if (id < lookupCount) {
      ASSERT_EQ(lookupId, id);
    } else {
      ASSERT_EQ(lookupId, INT_NULL_SENTINEL);
    }
  }
}

TEST(Update, CorrelatedWithInnerDuplicatesAndMaxId) {
  int factsCount = 13;
  int lookupCount = 5;

  setupTest("int", factsCount, lookupCount);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(5, 0); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(6, 1); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(7, 2); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(8, 3); ", ExecutorDeviceType::CPU);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(9, 4); ", ExecutorDeviceType::CPU);

  std::string sql =
      "UPDATE test_facts SET lookup_id = (SELECT MAX(test_lookup.id) FROM test_lookup "
      "WHERE "
      "test_lookup.val = test_facts.val)";
  QR::get()->runSQL(sql, ExecutorDeviceType::CPU);

  sql = "SELECT id, val, lookup_id FROM test_facts";
  auto results = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  ASSERT_EQ(static_cast<uint32_t>(factsCount), results->rowCount());

  auto INT_NULL_SENTINEL = inline_int_null_val(SQLTypeInfo(kINT, false));

  for (int i = 0; i < factsCount; i++) {
    const auto select_crt_row = results->getNextRow(true, false);
    auto id = getIntValue(select_crt_row[0]);
    auto val = getIntValue(select_crt_row[1]);
    auto lookupId = getIntValue(select_crt_row[2]);

    ASSERT_EQ(id, val);

    if (id < lookupCount) {
      ASSERT_EQ(lookupId, id + 5);
    } else {
      ASSERT_EQ(lookupId, INT_NULL_SENTINEL);
    }
  }
}

TEST(Update, NonCorrelatedAllowed) {
  int factsCount = 13;
  int lookupCount = 5;
  setupTest("int", factsCount, lookupCount);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(5, 1); ", ExecutorDeviceType::CPU);

  {
    std::string sql =
        "UPDATE test_facts SET lookup_id = (SELECT test_lookup.id FROM test_lookup WHERE "
        "test_lookup.val = 0);";
    ASSERT_NO_THROW(QR::get()->runSQL(sql, ExecutorDeviceType::CPU));
    sql = "SELECT id, val, lookup_id from test_facts ORDER BY id;";
    auto results = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
    ASSERT_EQ(static_cast<uint32_t>(factsCount), results->rowCount());

    for (int i = 0; i < factsCount; i++) {
      const auto select_crt_row = results->getNextRow(true, false);
      auto id = getIntValue(select_crt_row[0]);
      auto val = getIntValue(select_crt_row[1]);
      auto lookupId = getIntValue(select_crt_row[2]);
      ASSERT_EQ(id, val);
      ASSERT_EQ(lookupId, 0);
    }
  }

  {
    std::string sql =
        "UPDATE test_facts SET lookup_id = (SELECT test_lookup.id FROM test_lookup WHERE "
        "test_lookup.val = 1 ORDER BY test_lookup.id ASC "
        "LIMIT 1);";
    ASSERT_NO_THROW(QR::get()->runSQL(sql, ExecutorDeviceType::CPU));
    sql = "SELECT id, val, lookup_id from test_facts ORDER BY id;";
    auto results = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
    ASSERT_EQ(static_cast<uint32_t>(factsCount), results->rowCount());

    for (int i = 0; i < factsCount; i++) {
      const auto select_crt_row = results->getNextRow(true, false);
      auto id = getIntValue(select_crt_row[0]);
      auto val = getIntValue(select_crt_row[1]);
      auto lookupId = getIntValue(select_crt_row[2]);
      ASSERT_EQ(id, val);
      ASSERT_EQ(lookupId, 1);
    }
  }

  {
    std::string sql =
        "UPDATE test_facts SET lookup_id = (SELECT test_lookup.id FROM test_lookup WHERE "
        "test_lookup.val = 1 ORDER BY test_lookup.id DESC "
        "LIMIT 1);";
    ASSERT_NO_THROW(QR::get()->runSQL(sql, ExecutorDeviceType::CPU));
    sql = "SELECT id, val, lookup_id from test_facts ORDER BY id;";
    auto results = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
    ASSERT_EQ(static_cast<uint32_t>(factsCount), results->rowCount());

    for (int i = 0; i < factsCount; i++) {
      const auto select_crt_row = results->getNextRow(true, false);
      auto id = getIntValue(select_crt_row[0]);
      auto val = getIntValue(select_crt_row[1]);
      auto lookupId = getIntValue(select_crt_row[2]);
      ASSERT_EQ(id, val);
      ASSERT_EQ(lookupId, 5);
    }
  }
}

TEST(Update, DISABLED_NonCorrelatedAllowed2) {
  int factsCount = 13;
  int lookupCount = 5;
  setupTest("int", factsCount, lookupCount);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(5, 1); ", ExecutorDeviceType::CPU);

  {
    std::string sql =
        "UPDATE test_facts SET lookup_id = (SELECT test_lookup.id FROM test_lookup WHERE "
        "test_lookup.val = 0 ORDER BY test_lookup.id ASC "
        "LIMIT 1 OFFSET 1 );";
    ASSERT_NO_THROW(QR::get()->runSQL(sql, ExecutorDeviceType::CPU));
    sql = "SELECT id, val, lookup_id from test_facts ORDER BY id;";
    auto results = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
    ASSERT_EQ(static_cast<uint32_t>(factsCount), results->rowCount());

    for (int i = 0; i < factsCount; i++) {
      const auto select_crt_row = results->getNextRow(true, false);
      auto id = getIntValue(select_crt_row[0]);
      auto val = getIntValue(select_crt_row[1]);
      auto lookupId = getIntValue(select_crt_row[2]);
      ASSERT_EQ(id, val);
      ASSERT_EQ(lookupId, 5);
    }
  }
}

TEST(Delete, Correlated) {
  int factsCount = 13;
  int lookupCount = 5;
  setupTest("int", factsCount, lookupCount);

  std::string sql =
      "UPDATE test_facts SET lookup_id = (SELECT SAMPLE(test_lookup.id) FROM test_lookup "
      "WHERE "
      "test_lookup.val = test_facts.val );";
  ASSERT_NO_THROW(QR::get()->runSQL(sql, ExecutorDeviceType::CPU));

  sql =
      "DELETE FROM test_facts WHERE (SELECT test_lookup.id FROM test_lookup "
      "WHERE test_lookup.val = "
      "test_facts.val) < 100 AND (SELECT SAMPLE(test_lookup.val) FROM test_lookup WHERE "
      "test_lookup.id = test_facts.id) < 100;";
  ASSERT_ANY_THROW(QR::get()->runSQL(sql, ExecutorDeviceType::CPU));

  sql =
      "DELETE FROM test_facts WHERE (SELECT SAMPLE(test_lookup.id) FROM test_lookup "
      "WHERE "
      "test_lookup.val = "
      "test_facts.val) < 3;";
  QR::get()->runSQL(sql, ExecutorDeviceType::CPU);

  sql = "SELECT id, val, lookup_id FROM test_facts ORDER BY id";
  auto results = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  ASSERT_EQ(static_cast<uint32_t>(10), results->rowCount());

  auto INT_NULL_SENTINEL = inline_int_null_val(SQLTypeInfo(kINT, false));

  for (int i = 3; i < factsCount; i++) {
    const auto select_crt_row = results->getNextRow(true, false);
    auto id = getIntValue(select_crt_row[0]);
    auto val = getIntValue(select_crt_row[1]);
    auto lookupId = getIntValue(select_crt_row[2]);

    ASSERT_EQ(id, val);

    if (id < lookupCount) {
      ASSERT_EQ(lookupId, id);
    } else {
      ASSERT_EQ(lookupId, INT_NULL_SENTINEL);
    }
  }
}

TEST(Delete, DISABLED_NonCorrelatedAllowed) {
  int factsCount = 13;
  int lookupCount = 5;
  setupTest("int", factsCount, lookupCount);
  QR::get()->runSQL("INSERT INTO test_lookup VALUES(5, 0); ", ExecutorDeviceType::CPU);

  std::string sql =
      "DELETE FROM test_facts WHERE (SELECT test_lookup.id FROM test_lookup WHERE "
      "test_lookup.val = 0 "
      "LIMIT 1) < 100;";
  ASSERT_NO_THROW(QR::get()->runSQL(sql, ExecutorDeviceType::CPU));

  sql =
      "DELETE FROM test_facts WHERE (SELECT test_lookup.id FROM test_lookup WHERE "
      "test_lookup.val = 0 "
      "LIMIT 1 OFFSET 1 ) < 100;";
  ASSERT_NO_THROW(QR::get()->runSQL(sql, ExecutorDeviceType::CPU));

  sql =
      "DELETE FROM test_facts WHERE (SELECT test_lookup.id FROM test_lookup WHERE "
      "test_lookup.val = 1 "
      "ORDER BY test_lookup.id) < 100;";
  ASSERT_NO_THROW(QR::get()->runSQL(sql, ExecutorDeviceType::CPU));

  sql =
      "DELETE FROM test_facts WHERE (SELECT test_lookup.id FROM test_lookup WHERE "
      "test_lookup.val = 1 "
      "ORDER BY test_lookup.id LIMIT 1) < 100;";
  ASSERT_NO_THROW(QR::get()->runSQL(sql, ExecutorDeviceType::CPU));
}

TEST(Select, Exists_NoJoinCorrelation) {
  int factsCount = 13;
  int lookupCount = 5;
  setupTest("int", factsCount, lookupCount);

  std::string sql =
      "SELECT fact.id, fact.val FROM test_facts fact WHERE EXISTS "
      "(SELECT 1 FROM test_lookup l);";
  auto results1 = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  uint32_t numResultRows = results1->rowCount();
  ASSERT_EQ(static_cast<uint32_t>(factsCount), numResultRows);

  sql =
      "SELECT fact.id, fact.val FROM test_facts fact WHERE NOT EXISTS "
      "(SELECT 1 FROM test_lookup l);";
  auto results2 = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  numResultRows = results2->rowCount();
  ASSERT_EQ(static_cast<uint32_t>(0), numResultRows);

  sql =
      "SELECT fact.id, fact.val FROM test_facts fact WHERE EXISTS "
      "(SELECT * FROM test_lookup l where l.val > 10000);";
  auto results3 = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  numResultRows = results3->rowCount();
  ASSERT_EQ(static_cast<uint32_t>(0), numResultRows);

  sql =
      "SELECT fact.id, fact.val FROM test_facts fact WHERE NOT EXISTS "
      "(SELECT * FROM test_lookup l where l.val > 10000);";
  auto results4 = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  numResultRows = results4->rowCount();
  ASSERT_EQ(static_cast<uint32_t>(factsCount), numResultRows);
}

TEST(Select, JoinCorrelation) {
  int factsCount = 13;
  int lookupCount = 5;
  setupTest("int", factsCount, lookupCount);

  // single join-correlation with filter predicates
  std::string sql =
      "SELECT fact.id, fact.val FROM test_facts fact WHERE EXISTS "
      "(SELECT l.id FROM test_lookup l WHERE l.id = fact.id AND l.val > 3);";
  auto results1 = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  uint32_t numResultRows = results1->rowCount();
  ASSERT_EQ(static_cast<uint32_t>(1), numResultRows);
  const auto select_crt_row = results1->getNextRow(true, false);
  auto id = getIntValue(select_crt_row[0]);
  auto val = getIntValue(select_crt_row[1]);
  ASSERT_EQ(id, 4);
  ASSERT_EQ(val, 4);

  sql =
      "SELECT fact.id, fact.val FROM test_facts fact WHERE NOT EXISTS "
      "(SELECT l.id FROM test_lookup l WHERE l.id = fact.id AND l.val > 3);";
  auto results2 = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  numResultRows = results2->rowCount();
  ASSERT_EQ(static_cast<uint32_t>(12), numResultRows);
  bool correct = true;
  for (uint32_t i = 0; i < numResultRows; i++) {
    const auto select_crt_row = results2->getNextRow(true, false);
    auto id = getIntValue(select_crt_row[0]);
    auto val = getIntValue(select_crt_row[1]);
    if (id == 4 && val == 4) {
      correct = false;
    }
  }
  ASSERT_EQ(correct, true);

  sql =
      "SELECT fact.id, fact.val FROM test_facts fact WHERE EXISTS "
      "(SELECT l.id FROM test_lookup l WHERE l.id <> fact.id AND l.val > 3);";
  auto results3 = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  numResultRows = results3->rowCount();
  ASSERT_EQ(static_cast<uint32_t>(12), numResultRows);
  correct = true;
  for (uint32_t i = 0; i < numResultRows; i++) {
    const auto select_crt_row = results3->getNextRow(true, false);
    auto id = getIntValue(select_crt_row[0]);
    auto val = getIntValue(select_crt_row[1]);
    if (id == 4 && val == 4) {
      correct = false;
    }
  }
  ASSERT_EQ(correct, true);

  // asterisks in SELECT clause of inner query
  sql =
      "SELECT fact.id, fact.val FROM test_facts fact WHERE EXISTS "
      "(SELECT l.id FROM test_lookup l WHERE l.id = fact.id AND l.val > 3);";
  auto results5 = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  numResultRows = results5->rowCount();
  ASSERT_EQ(static_cast<uint32_t>(1), numResultRows);
  const auto select_crt_row5 = results5->getNextRow(true, false);
  id = getIntValue(select_crt_row5[0]);
  val = getIntValue(select_crt_row5[1]);
  ASSERT_EQ(id, 4);
  ASSERT_EQ(val, 4);

  sql =
      "SELECT fact.id, fact.val FROM test_facts fact WHERE NOT EXISTS "
      "(SELECT l.id FROM test_lookup l WHERE l.id <> fact.id AND l.val > 3);";
  auto results6 = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  numResultRows = results6->rowCount();
  ASSERT_EQ(static_cast<uint32_t>(1), numResultRows);
  const auto select_crt_row6 = results6->getNextRow(true, false);
  id = getIntValue(select_crt_row6[0]);
  val = getIntValue(select_crt_row6[1]);
  ASSERT_EQ(id, 4);
  ASSERT_EQ(val, 4);

  sql =
      "SELECT fact.id, fact.val FROM test_facts fact WHERE NOT EXISTS "
      "(SELECT l.id FROM test_lookup l WHERE l.id <> fact.id AND l.val > 3);";
  auto results4 = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  numResultRows = results4->rowCount();
  ASSERT_EQ(static_cast<uint32_t>(1), numResultRows);
  const auto select_crt_row4 = results4->getNextRow(true, false);
  id = getIntValue(select_crt_row4[0]);
  val = getIntValue(select_crt_row4[1]);
  ASSERT_EQ(id, 4);
  ASSERT_EQ(val, 4);
}

TEST(Select, InSubqueryThreeValuedLogic) {
  auto qr = QR::get();
  const auto cpu = ExecutorDeviceType::CPU;
  auto drop_tables = [&] {
    qr->runDDLStatement("DROP TABLE IF EXISTS in_rhs;");
    qr->runDDLStatement("DROP TABLE IF EXISTS in_probe;");
  };
  drop_tables();
  ScopeGuard cleanup = drop_tables;
  qr->runDDLStatement(
      "CREATE TABLE in_probe (id INT NOT NULL, b BIGINT, s TEXT, mark INT);");
  qr->runDDLStatement("CREATE TABLE in_rhs (id INT, b BIGINT, s TEXT);");
  qr->runSQL(
      "INSERT INTO in_probe VALUES (1, 1, 'a', 0), (2, 2, 'b', 0), (3, NULL, NULL, 0);",
      cpu);
  auto count = [&](const std::string& pred) {
    auto rs = qr->runSQL("SELECT COUNT(*) FROM in_probe WHERE " + pred, cpu);
    return getIntValue(rs->getNextRow(true, true).at(0));
  };
  EXPECT_EQ(0, count("b IN (SELECT b FROM in_rhs)"));
  EXPECT_EQ(3, count("b NOT IN (SELECT b FROM in_rhs)"));
  qr->runSQL("INSERT INTO in_rhs VALUES (1, 1, 'a'), (NULL, 100000000000, NULL);", cpu);
  EXPECT_EQ(1, count("b NOT IN (SELECT b FROM in_rhs)"));
  EXPECT_EQ(0, count("b NOT IN (SELECT id FROM in_rhs)"));
  EXPECT_EQ(0, count("id NOT IN (SELECT /*+ columnar_output */ id FROM in_rhs)"));
  {
    ScopeGuard restore_layout = [previous = g_enable_columnar_output] {
      g_enable_columnar_output = previous;
    };
    g_enable_columnar_output = true;
    EXPECT_EQ(1, count("id IN (SELECT id FROM in_rhs)"));
  }
  EXPECT_EQ(0, count("s NOT IN (SELECT s FROM in_rhs)"));
  EXPECT_EQ(0, count("s NOT IN (SELECT s FROM in_probe WHERE id <> 2)"));
  EXPECT_EQ(1, count("id IN (1, NULL)"));
  EXPECT_EQ(0, count("id NOT IN (1, 7, 8, 9, NULL)"));
  EXPECT_EQ(1, count("b IN (1, NULL)"));
  EXPECT_EQ(0, count("s NOT IN ('a', NULL)"));
  EXPECT_EQ(1, count("s NOT IN ('a', '', 'missing1', 'missing2')"));
  EXPECT_EQ(0, count("s NOT IN ('a', NULL, 'missing1', 'missing2')"));
  EXPECT_EQ(2, count("s NOT IN ('missing1', 'missing2', 'missing3', 'missing4')"));
  EXPECT_EQ(1, count("(s IN ('missing1', 'missing2', 'missing3', 'missing4')) IS NULL"));

  // Exercise the non-hoisted integer-set code path, not the tiny literal list.
  ScopeGuard restore = [previous = g_in_clause_num_elem_skip_bitmap] {
    g_in_clause_num_elem_skip_bitmap = previous;
  };
  g_in_clause_num_elem_skip_bitmap = 0;
  {
    ScopeGuard restore_budget = [bits = g_bitmap_memory_limit,
                                 comparisons =
                                     g_watchdog_in_clause_max_num_elem_non_bitmap] {
      g_bitmap_memory_limit = bits;
      g_watchdog_in_clause_max_num_elem_non_bitmap = comparisons;
    };
    g_bitmap_memory_limit = 64;
    EXPECT_EQ(1, count("b NOT IN (SELECT b FROM in_rhs)"));
    g_watchdog_in_clause_max_num_elem_non_bitmap = 1;
    try {
      qr->runSQL("SELECT b NOT IN (SELECT b FROM in_rhs) FROM in_probe;", cpu);
      FAIL() << "expected a bounded comparison limit";
    } catch (const std::runtime_error& e) {
      EXPECT_NE(std::string(e.what()).find("comparison limit"), std::string::npos)
          << e.what();
    }
    try {
      qr->runSQL("UPDATE in_probe SET mark = 7 WHERE s LIKE '_';", cpu);
      FAIL() << "expected a bounded comparison limit for the non-hoisted set";
    } catch (const std::runtime_error& e) {
      EXPECT_NE(std::string(e.what()).find("comparison limit"), std::string::npos)
          << e.what();
    }
    EXPECT_EQ(0, count("mark <> 0"));
  }
  qr->runSQL("UPDATE in_probe SET mark = 1 WHERE id NOT IN (SELECT id FROM in_rhs);",
             cpu);
  EXPECT_EQ(0, count("mark <> 0"));
  qr->runSQL(
      "UPDATE in_probe SET mark = 3 WHERE s NOT IN "
      "(SELECT s FROM in_rhs WHERE s IS NOT NULL);",
      cpu);
  EXPECT_EQ(1, count("mark = 3 AND id = 2"));
  qr->runSQL("UPDATE in_probe SET mark = 1 WHERE s IN (SELECT s FROM in_rhs);", cpu);
  EXPECT_EQ(1, count("mark = 1 AND id = 1"));
  qr->runSQL("UPDATE in_probe SET mark = 2 WHERE s LIKE 'b%';", cpu);
  EXPECT_EQ(1, count("mark = 2 AND id = 2"));
  EXPECT_EQ(1, count("mark = 0 AND id = 3"));
}

TEST(Select, JoinCorrelation_withMultipleExists) {
  int factsCount = 13;
  int lookupCount = 5;
  setupTest("int", factsCount, lookupCount);

  // # EXISTS clause: 2
  std::string sql =
      "SELECT fact.id, fact.val FROM test_facts fact WHERE EXISTS"
      "(SELECT l.id FROM test_lookup l WHERE l.id = fact.id AND l.val > 3) AND EXISTS"
      "(SELECT l2.id FROM test_lookup l2 WHERE l2.id = fact.id AND l2.val > 3);";
  auto results1 = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  uint32_t numResultRows = results1->rowCount();
  ASSERT_EQ(static_cast<uint32_t>(1), numResultRows);
  const auto select_crt_row = results1->getNextRow(true, false);
  auto id = getIntValue(select_crt_row[0]);
  auto val = getIntValue(select_crt_row[1]);
  ASSERT_EQ(id, 4);
  ASSERT_EQ(val, 4);

  sql =
      "SELECT fact.id, fact.val FROM test_facts fact WHERE EXISTS"
      "(SELECT l.id FROM test_lookup l WHERE l.id = fact.id AND l.val > 3) AND NOT EXISTS"
      "(SELECT l2.id FROM test_lookup l2 WHERE l2.id = fact.id AND l2.val > 5);";
  auto results2 = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  numResultRows = results2->rowCount();
  ASSERT_EQ(static_cast<uint32_t>(1), numResultRows);
  const auto select_crt_row2 = results2->getNextRow(true, false);
  id = getIntValue(select_crt_row2[0]);
  val = getIntValue(select_crt_row2[1]);
  ASSERT_EQ(id, 4);
  ASSERT_EQ(val, 4);

  // # EXISTS clause: 3
  sql =
      "SELECT fact.id, fact.val FROM test_facts fact WHERE NOT EXISTS"
      "(SELECT l.id FROM test_lookup l WHERE l.id <> fact.id AND l.val > 5) AND EXISTS"
      "(SELECT l2.id FROM test_lookup l2 WHERE l2.id = fact.id AND l2.val > 3) AND EXISTS"
      "(SELECT l3.id FROM test_lookup l3 WHERE l3.id = fact.id AND l3.val > 3);";
  auto results3 = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  numResultRows = results3->rowCount();
  ASSERT_EQ(static_cast<uint32_t>(1), numResultRows);
  const auto select_crt_row3 = results3->getNextRow(true, false);
  id = getIntValue(select_crt_row3[0]);
  val = getIntValue(select_crt_row3[1]);
  ASSERT_EQ(id, 4);
  ASSERT_EQ(val, 4);

  sql =
      "SELECT fact.id, fact.val FROM test_facts fact WHERE NOT EXISTS"
      "(SELECT l.id FROM test_lookup l WHERE l.id <> fact.id AND l.val > 5) AND EXISTS"
      "(SELECT l2.id FROM test_lookup l2 WHERE l2.id = fact.id AND l2.val > 3) AND NOT "
      "EXISTS (SELECT l3.id FROM test_lookup l3 WHERE l3.id = fact.id AND l3.val > 3);";
  auto results4 = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  numResultRows = results4->rowCount();
  ASSERT_EQ(static_cast<uint32_t>(0), numResultRows);

  // asterisks in SELECT clause of inner query
  sql =
      "SELECT fact.id, fact.val FROM test_facts fact WHERE NOT EXISTS"
      "(SELECT * FROM test_lookup l WHERE l.id <> fact.id AND l.val > 5) AND EXISTS"
      "(SELECT * FROM test_lookup l2 WHERE l2.id = fact.id AND l2.val > 3) AND EXISTS"
      "(SELECT * FROM test_lookup l3 WHERE l3.id = fact.id AND l3.val > 3);";
  auto results5 = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  numResultRows = results5->rowCount();
  ASSERT_EQ(static_cast<uint32_t>(1), numResultRows);
  const auto select_crt_row5 = results5->getNextRow(true, false);
  id = getIntValue(select_crt_row5[0]);
  val = getIntValue(select_crt_row5[1]);
  ASSERT_EQ(id, 4);
  ASSERT_EQ(val, 4);

  sql =
      "SELECT fact.id, fact.val FROM test_facts fact WHERE NOT EXISTS"
      "(SELECT * FROM test_lookup l WHERE l.id <> fact.id AND l.val > 5) AND EXISTS"
      "(SELECT * FROM test_lookup l2 WHERE l2.id = fact.id AND l2.val > 3) AND NOT "
      "EXISTS (SELECT * FROM test_lookup l3 WHERE l3.id = fact.id AND l3.val > 3);";
  auto results6 = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  numResultRows = results6->rowCount();
  ASSERT_EQ(static_cast<uint32_t>(0), numResultRows);
}

TEST(Select, JoinCorrelation_InClause) {
  int factsCount = 13;
  int lookupCount = 5;
  setupTest("int", factsCount, lookupCount);

  std::string sql =
      "SELECT fact.id, fact.val FROM test_facts fact WHERE fact.val IN (SELECT l.val "
      "FROM test_lookup l WHERE fact.id = l.id) AND fact.val > 3;";
  auto results1 = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  uint32_t numResultRows = results1->rowCount();
  ASSERT_EQ(static_cast<uint32_t>(1), numResultRows);
  const auto select_crt_row = results1->getNextRow(true, false);
  auto id = getIntValue(select_crt_row[0]);
  auto val = getIntValue(select_crt_row[1]);
  ASSERT_EQ(id, 4);
  ASSERT_EQ(val, 4);

  sql =
      "SELECT fact.id, fact.val FROM test_facts fact WHERE fact.val IN (SELECT l.val "
      "FROM test_lookup l WHERE fact.id = l.id);";
  auto results2 = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  uint32_t numResultRows2 = results2->rowCount();
  ASSERT_EQ(static_cast<uint32_t>(lookupCount), numResultRows2);

  sql =
      "SELECT fact.id, fact.val FROM test_facts fact WHERE fact.val IN (SELECT l.val "
      "FROM test_lookup l WHERE fact.id <> l.id);";
  auto results3 = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  uint32_t numResultRows3 = results3->rowCount();
  ASSERT_EQ(static_cast<uint32_t>(0), numResultRows3);

  // a query having more than one correlated IN clauses
  sql =
      "SELECT fact.id, fact.val FROM test_facts fact WHERE fact.val IN (SELECT l.val "
      "FROM test_lookup l WHERE fact.id = l.id) AND fact.val > 1 AND fact.val IN (SELECT "
      "l2.val FROM test_lookup l2 WHERE fact.id = l2.id);";
  auto results4 = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  uint32_t numResultRows4 = results4->rowCount();
  ASSERT_EQ(static_cast<uint32_t>(3), numResultRows4);

  sql =
      "SELECT fact.id, fact.val FROM test_facts fact WHERE fact.val IN (SELECT l.val "
      "FROM test_lookup l WHERE fact.id = l.id) AND fact.val > 1 AND fact.val IN (SELECT "
      "l2.val FROM test_lookup l2 WHERE fact.id = l2.id) AND fact.id > 3;";
  auto results5 = QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  uint32_t numResultRows5 = results5->rowCount();
  ASSERT_EQ(static_cast<uint32_t>(1), numResultRows5);
  const auto select_crt_row5 = results5->getNextRow(true, false);
  id = getIntValue(select_crt_row5[0]);
  val = getIntValue(select_crt_row5[1]);
  ASSERT_EQ(id, 4);
  ASSERT_EQ(val, 4);
}

TEST(Select, ParallelInBitmapSharedBytes) {
  auto executor = QR::get()->getExecutor();
  const ScopeGuard restore = [executor,
                              enabled = g_enable_parallel_in_values_bitmap,
                              limit = g_bitmap_memory_limit] {
    g_enable_parallel_in_values_bitmap = enabled;
    g_bitmap_memory_limit = limit;
    executor->clearDevicesToUse();
  };
  executor->clearDevicesToUse();
  executor->mockDeviceIdSelectionLogicToOnlyUseSingleDevice();
  constexpr size_t bytes = 32768;
  // Each of eight disjoint ranges contributes one bit per byte, exactly once.
  std::vector<int64_t> values;
  for (const auto bit : {2, 0, 4, 6, 1, 7, 5, 3}) {
    for (size_t i = 0; i < bytes; ++i) {
      values.push_back(int64_t(8 * i + bit) - 17);
    }
  }
  values.insert(values.begin() + 3 * bytes, NULL_BIGINT);
  values.insert(values.begin() + 4 * bytes, -18);
  g_bitmap_memory_limit = bytes * 8;
  const auto co = CompilationOptions::defaults(ExecutorDeviceType::CPU);
  for (bool enabled : {false, true}) {
    g_enable_parallel_in_values_bitmap = enabled;
    ASSERT_FALSE(InValuesBitmap::shouldBuildInParallel(8));
    ASSERT_EQ(enabled, InValuesBitmap::shouldBuildInParallel(values.size()));
    InValuesBitmap bitmap(
        values, NULL_BIGINT, Data_Namespace::CPU_LEVEL, executor.get(), co, -18);
    ASSERT_TRUE(bitmap.hasNull());
    ASSERT_EQ(-17, bitmap.min_val_);
    ASSERT_EQ(int64_t(bytes * 8) - 18, bitmap.max_val_);
    const auto* data = bitmap.bitsets_per_devices_.at(0);
    for (size_t i = 0; i < bytes; ++i) {
      ASSERT_EQ(0xff, static_cast<uint8_t>(data[i])) << i;
    }
  }
}

TEST(Select, ParallelInBitmapPreservesMembershipAndNulls) {
  auto* qr = QR::get();
  const auto cpu = ExecutorDeviceType::CPU;
  const ScopeGuard restore = [qr,
                              enabled = g_enable_parallel_in_values_bitmap,
                              limit = g_bitmap_memory_limit,
                              retry = g_allow_cpu_retry,
                              step_retry = g_allow_query_step_cpu_retry] {
    g_enable_parallel_in_values_bitmap = enabled;
    g_bitmap_memory_limit = limit;
    g_allow_cpu_retry = retry;
    g_allow_query_step_cpu_retry = step_retry;
    qr->runDDLStatement("DROP TABLE IF EXISTS bitmap_probe;");
    qr->runDDLStatement("DROP TABLE IF EXISTS bitmap_rhs;");
  };
  g_allow_cpu_retry = g_allow_query_step_cpu_retry = false;
  qr->runDDLStatement("DROP TABLE IF EXISTS bitmap_probe;");
  qr->runDDLStatement("DROP TABLE IF EXISTS bitmap_rhs;");
  qr->runDDLStatement("CREATE TABLE bitmap_probe (id INT, x INT);");
  qr->runDDLStatement("CREATE TABLE bitmap_rhs (v INT);");
  qr->runSQL(
      "INSERT INTO bitmap_probe VALUES (0,-4),(1,-3),(2,-2),(3,-1),(4,0),"
      "(5,1),(6,2),(7,3),(8,4),(9,5),(10,NULL);",
      cpu);
  // Repeated IDs share the first byte. Leave a hole at 1 and set the ninth bit.
  TestHelpers::TempFile csv;
  for (int i = 0; i < 65536; ++i) {
    const int v = i % 8 - 4;
    csv << (v == 1 ? -4 : v) << '\n';
  }
  csv.close();
  qr->runDDLStatement("COPY bitmap_rhs FROM '" + csv.path() + "' WITH (header='false');");
  qr->runSQL("INSERT INTO bitmap_rhs VALUES (4),(NULL);", cpu);
  const auto query = [](bool with_null) {
    return std::string("SELECT x IN (SELECT v FROM bitmap_rhs") +
           (with_null ? "" : " WHERE v IS NOT NULL") + ") FROM bitmap_probe ORDER BY id;";
  };
  g_bitmap_memory_limit = 9;
  for (const auto dt : {cpu, ExecutorDeviceType::GPU}) {
    if (skip_tests_on_gpu(dt)) {
      continue;
    }
    for (bool enabled : {false, true}) {
      g_enable_parallel_in_values_bitmap = enabled;
      for (bool with_null : {false, true}) {
        SCOPED_TRACE(::testing::Message()
                     << int(dt) << "/" << enabled << "/" << with_null);
        auto result = qr->runSQL(query(with_null), dt);
        ASSERT_EQ(11u, result->rowCount());
        for (int i = 0; i < 11; ++i) {
          const bool match = i < 9 && i != 5;
          const auto expected =
              match ? 1 : (i == 10 || with_null ? inline_int_null_value<int8_t>() : 0);
          EXPECT_EQ(expected, getIntValue(result->getNextRow(true, false).at(0))) << i;
        }
      }
    }
  }
  g_enable_parallel_in_values_bitmap = true;
  g_bitmap_memory_limit = 8;
  try {
    qr->runSQL(query(true), cpu);
    FAIL() << "Expected the nine-bit set to exceed the bitmap budget";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("comparison limit"), std::string::npos)
        << e.what();
  }
}

TEST(Select, Very_Large_In) {
  const auto file_path =
      boost::filesystem::path("../../Tests/Import/datafiles/very_large_in.csv");
  if (boost::filesystem::exists(file_path)) {
    boost::filesystem::remove(file_path);
  }
  std::ofstream file_out(file_path.string());
  // 100K unique integer
  for (int i = 1; i <= 100000; i++) {
    if (file_out.is_open()) {
      const auto val = ::toString(i);
      file_out << val << ",\'" << val << "\'\n";
    }
  }
  file_out.close();
  auto drop_table = []() { QR::get()->runDDLStatement("DROP TABLE IF EXISTS T_100K;"); };
  auto create_table = []() {
    QR::get()->runDDLStatement(
        "CREATE TABLE T_100K (x int not null, y text encoding dict);");
  };
  auto import_table = []() {
    std::string import_stmt{
        "COPY T_100K FROM "
        "'../../Tests/Import/datafiles/very_large_in.csv' WITH "
        "(header='false')"};
    QR::get()->runDDLStatement(import_stmt);
  };

  drop_table();
  create_table();
  import_table();

  std::string q1 =
      "SELECT COUNT(1) FROM T_100K WHERE rowid IN (SELECT MAX(F.rowid) FROM T_100K F "
      "INNER JOIN (SELECT x FROM T_100K) F1 ON F.x = F1.x GROUP BY F.x);";
  auto result = QR::get()->runSQL(q1, ExecutorDeviceType::CPU);
  const auto crt_row = result->getNextRow(true, false);
  auto res_val = getIntValue(crt_row[0]);
  EXPECT_EQ(100000, res_val);

  std::string update_q1 =
      "UPDATE T_100K SET x = 100001 WHERE rowid IN (SELECT MAX(F.rowid) FROM T_100K "
      "F INNER JOIN (SELECT x FROM T_100K) F1 ON F.x = F1.x GROUP BY F.x);";
  // since IN-clause is decorrelated and evaluated as our hash-join,
  // so we should not get the exception regarding IN-clause
  EXPECT_NO_THROW(QR::get()->runSQL(update_q1, ExecutorDeviceType::CPU));
  std::string query2 = "SELECT COUNT(1) FROM T_100K WHERE x = 100001;";
  auto result2 = QR::get()->runSQL(query2, ExecutorDeviceType::CPU);
  const auto crt_row2 = result2->getNextRow(true, false);
  auto res_val2 = getIntValue(crt_row2[0]);
  EXPECT_EQ(100000, res_val2);

  drop_table();
  create_table();
  import_table();

  std::string update_q2 =
      "UPDATE T_100K SET y = '100001' WHERE rowid IN (SELECT MAX(F.rowid) FROM T_100K "
      "F INNER JOIN (SELECT x FROM T_100K) F1 ON F.x = F1.x GROUP BY F.x);";
  EXPECT_NO_THROW(QR::get()->runSQL(update_q2, ExecutorDeviceType::CPU));
  std::string query3 = "SELECT COUNT(1) FROM T_100K WHERE y = '100001';";
  auto result3 = QR::get()->runSQL(query3, ExecutorDeviceType::CPU);
  const auto crt_row3 = result3->getNextRow(true, false);
  auto res_val3 = getIntValue(crt_row3[0]);
  EXPECT_EQ(100000, res_val3);

  drop_table();
  create_table();
  import_table();

  std::string update_q3 =
      "UPDATE T_100K SET x = 200000, y = '2000000' WHERE rowid IN (SELECT MAX(F.rowid) "
      "FROM T_100K "
      "F INNER JOIN (SELECT x FROM T_100K) F1 ON F.x = F1.x GROUP BY F.x);";
  EXPECT_NO_THROW(QR::get()->runSQL(update_q3, ExecutorDeviceType::CPU));
  std::string query4 = "SELECT COUNT(1) FROM T_100K WHERE y = '2000000';";
  auto result4 = QR::get()->runSQL(query4, ExecutorDeviceType::CPU);
  const auto crt_row4 = result4->getNextRow(true, false);
  auto res_val4 = getIntValue(crt_row4[0]);
  EXPECT_EQ(100000, res_val4);

  QR::get()->runDDLStatement("DROP TABLE IF EXISTS INT_100K;");
  boost::filesystem::remove(file_path);
}

TEST(Select, InExpr_As_Child_Operand_Of_OR_Operator) {
  int factsCount = 13;
  int lookupCount = 5;
  setupTest("int", factsCount, lookupCount);

  auto check_query = [](const std::string& query, bool expected) {
    auto root_node = QR::get()->getRootNodeFromParsedQuery(query);
    auto has_in_expr = SQLOperatorDetector::detect(root_node.get(), SQLOps::kIN);
    EXPECT_EQ(has_in_expr, expected);
  };

  auto q1 =
      "WITH TT1 AS (SELECT val AS key0 FROM test_facts) SELECT val FROM test_facts WHERE "
      "val IN (SELECT key0 FROM TT1);";

  auto q2 =
      "WITH TT1 AS (SELECT val AS key0 FROM test_facts) SELECT val FROM test_facts WHERE "
      "(val IN (SELECT key0 FROM TT1) OR val IS NULL);";

  auto q3 =
      "WITH TT1 AS (SELECT val AS key0 FROM test_facts) SELECT val FROM test_facts GROUP "
      "BY val HAVING val IN (SELECT key0 FROM TT1);";

  auto q4 =
      "WITH TT1 AS (SELECT val AS key0 FROM test_facts) SELECT val FROM test_facts GROUP "
      "BY val HAVING (val IN (SELECT key0 FROM TT1) OR val IS NULL);";

  check_query(q1, false);
  check_query(q2, true);
  check_query(q3, false);
  check_query(q4, true);
}

TEST(Select, NestedCorrelatedInWithOuterLevelReference) {
  auto drop_table = []() {
    for (std::string tbl : {"test_decor1", "test_decor2", "test_decor3"}) {
      QR::get()->runDDLStatement("DROP TABLE IF EXISTS " + tbl + ";");
    }
  };
  ScopeGuard drop_tbls = [drop_table] { drop_table(); };
  drop_table();
  QR::get()->runDDLStatement("CREATE TABLE test_decor1 (a int, b int, c int);");
  QR::get()->runDDLStatement("CREATE TABLE test_decor2 (d int, e int, f int);");
  QR::get()->runDDLStatement("CREATE TABLE test_decor3 (g int, h int, i int);");

  // Previously we could not decorrelate this nested correlated IN (the
  // innermost subquery references test_decor1.c two levels out), so the
  // planner left a $cor in the plan and threw "Unable to decorrelate one of
  // the correlated subqueries". A more recent version of the Calcite
  // decorrelater handles this.
  EXPECT_NO_THROW(QR::get()->runSQL(
      "select COUNT(c) from test_decor1 where b > 0 and a in (select d from test_decor2 "
      "where e > 0 and c in (select i from test_decor3));",
      ExecutorDeviceType::CPU));
  EXPECT_NO_THROW(
      QR::get()->runSQL("select COUNT(c) from test_decor1 where b > 0 and a in (select d "
                        "from test_decor2 where c in (select i from test_decor3));",
                        ExecutorDeviceType::CPU));
  ScopeGuard reset_flag = [orig = g_enable_watchdog]() { g_enable_watchdog = orig; };
  std::string const q3 =
      "select COUNT(c) from test_decor1 where b > 0 and a in (select d AS dd from "
      "test_decor2 where c in (select i from test_decor3));";
  for (bool watchdog : {false, true}) {
    g_enable_watchdog = watchdog;
    if (watchdog) {
      EXPECT_ANY_THROW(QR::get()->runSQL(q3, ExecutorDeviceType::CPU));
    } else {
      EXPECT_NO_THROW(QR::get()->runSQL(q3, ExecutorDeviceType::CPU));
    }
  }
}

// Verifies correctness of the nested correlated IN that the Calcite
// decorrelator upgrade newly supports. The query
//   COUNT(c) WHERE b>0 AND a IN (SELECT d FROM t2 WHERE e>0 AND c IN (SELECT i FROM t3))
// is provably equivalent to the flattened form
//   COUNT(c) WHERE b>0 AND c IN (SELECT i FROM t3) AND a IN (SELECT d FROM t2 WHERE e>0)
// because the innermost "c IN (...)" depends only on the outer row's c, so it factors
// out. We assert the decorrelated result matches that flattened reference on populated
// data.
TEST(Select, NestedCorrelatedInDecorrelation) {
  auto drop_table = []() {
    for (std::string tbl : {"test_decor1", "test_decor2", "test_decor3"}) {
      QR::get()->runDDLStatement("DROP TABLE IF EXISTS " + tbl + ";");
    }
  };
  ScopeGuard drop_tbls = [drop_table] { drop_table(); };
  drop_table();
  QR::get()->runDDLStatement("CREATE TABLE test_decor1 (a int, b int, c int);");
  QR::get()->runDDLStatement("CREATE TABLE test_decor2 (d int, e int, f int);");
  QR::get()->runDDLStatement("CREATE TABLE test_decor3 (g int, h int, i int);");

  auto insert = [](std::string const& sql) {
    QR::get()->runSQL(sql, ExecutorDeviceType::CPU);
  };
  // test_decor3.i = {100, 200}
  insert("INSERT INTO test_decor3 VALUES(0, 0, 100);");
  insert("INSERT INTO test_decor3 VALUES(0, 0, 200);");
  // {d : test_decor2.e > 0} = {10, 20}
  insert("INSERT INTO test_decor2 VALUES(10, 1, 0);");
  insert("INSERT INTO test_decor2 VALUES(20, 1, 0);");
  insert("INSERT INTO test_decor2 VALUES(30, 0, 0);");  // e=0 -> excluded
  // outer rows: 3 qualify (b>0, c in {100,200}, a in {10,20}), 3 do not
  insert("INSERT INTO test_decor1 VALUES(10, 1, 100);");  // qualifies
  insert("INSERT INTO test_decor1 VALUES(20, 1, 200);");  // qualifies
  insert("INSERT INTO test_decor1 VALUES(30, 1, 100);");  // a not in {10,20}
  insert("INSERT INTO test_decor1 VALUES(10, 1, 999);");  // c not in {100,200}
  insert("INSERT INTO test_decor1 VALUES(10, 0, 100);");  // b not > 0
  insert("INSERT INTO test_decor1 VALUES(20, 2, 200);");  // qualifies

  std::string const correlated =
      "select COUNT(c) from test_decor1 where b > 0 and a in (select d from test_decor2 "
      "where e > 0 and c in (select i from test_decor3));";
  std::string const reference =
      "select COUNT(c) from test_decor1 where b > 0 and c in (select i from test_decor3) "
      "and a in (select d from test_decor2 where e > 0);";

  auto corr = QR::get()->runSQL(correlated, ExecutorDeviceType::CPU);
  auto ref = QR::get()->runSQL(reference, ExecutorDeviceType::CPU);
  auto corr_count = getIntValue(corr->getNextRow(true, true)[0]);
  auto ref_count = getIntValue(ref->getNextRow(true, true)[0]);
  EXPECT_EQ(ref_count, int64_t(3)) << "flattened reference query should qualify 3 rows";
  EXPECT_EQ(corr_count, int64_t(3)) << "3 outer rows should qualify";
}

TEST(Select, NestedCorrelatedInWithScalarSum) {
  auto* qr = QR::get();
  const auto drop = [&] {
    qr->runDDLStatement("DROP TABLE IF EXISTS sum_width_f;");
    qr->runDDLStatement("DROP TABLE IF EXISTS sum_width_d;");
  };
  drop();
  ScopeGuard cleanup = drop;
  qr->runDDLStatement(
      "CREATE TABLE sum_width_d (k INTEGER NOT NULL, name TEXT, grp INTEGER, "
      "v INTEGER, u INTEGER, CONSTRAINT sum_width_pk PRIMARY KEY (k), "
      "CONSTRAINT sum_width_uq UNIQUE (u));");
  qr->runDDLStatement(
      "CREATE TABLE sum_width_f (id INTEGER NOT NULL, d1_k INTEGER NOT NULL, "
      "a INTEGER, b INTEGER, v INTEGER, s TEXT, "
      "CONSTRAINT sum_width_fk FOREIGN KEY (d1_k) REFERENCES sum_width_d(k));");
  const auto cpu = ExecutorDeviceType::CPU;
  qr->runSQL(
      "INSERT INTO sum_width_d VALUES (1,'a',6,4,22),(2,'c',2,3,25),"
      "(3,'d',2,0,17),(4,'d',NULL,5,NULL),(5,'a',1,NULL,NULL),"
      "(6,'a',4,4,NULL),(7,'d',NULL,4,6),(8,'c',2,0,30);",
      cpu);
  qr->runSQL(
      "INSERT INTO sum_width_f VALUES (1,4,4,1,5,NULL),(2,3,2,4,NULL,'b'),"
      "(3,7,6,0,NULL,NULL),(4,4,2,5,4,'d'),(5,1,1,4,5,'c');",
      cpu);
  for (auto dt : {cpu, ExecutorDeviceType::GPU}) {
    if (skip_tests_on_gpu(dt)) {
      continue;
    }
    auto rows = qr->runSQL(
        "SELECT d.name FROM sum_width_d d WHERE d.k IN "
        "(SELECT f.d1_k FROM sum_width_f f WHERE f.v = "
        "(SELECT SUM(g.a) FROM sum_width_f g WHERE g.a = f.a)) ORDER BY d.name;",
        dt);
    ASSERT_EQ(1u, rows->rowCount());
    const auto row = rows->getNextRow(true, false);
    ASSERT_EQ(1u, row.size());
    EXPECT_EQ("d", boost::get<std::string>(TestHelpers::v<NullableString>(row[0])));
  }
}

TEST(Select, BaselineMixedIntegerProbeIsLossless) {
  auto* qr = QR::get();
  const auto drop = [&] {
    qr->runDDLStatement("DROP TABLE IF EXISTS probe_width_n;");
    qr->runDDLStatement("DROP TABLE IF EXISTS probe_width_w;");
  };
  drop();
  ScopeGuard cleanup = drop;
  qr->runDDLStatement("CREATE TABLE probe_width_n (id INT, k INT, tag INT);");
  qr->runDDLStatement("CREATE TABLE probe_width_w (id INT, k BIGINT, tag INT);");
  const auto cpu = ExecutorDeviceType::CPU;
  qr->runSQL(
      "INSERT INTO probe_width_n VALUES (1,2,7),(2,2,7),(3,NULL,NULL),"
      "(4,-1,9);",
      cpu);
  // Two values alias narrow keys in their low bits. The narrow NULL sentinel is
  // also an ordinary, non-NULL value in the wide column. Row 16 matches only k.
  qr->runSQL(
      "INSERT INTO probe_width_w VALUES (10,2,7),(11,4294967298,7),(12,NULL,NULL),"
      "(13,-2147483648,NULL),(14,-1,9),(15,4294967295,9),(16,2,9);",
      cpu);
  auto boundary =
      qr->runSQL("SELECT k FROM probe_width_w WHERE id = 13 AND k IS NOT NULL;", cpu);
  ASSERT_EQ(1u, boundary->rowCount());
  ASSERT_EQ(-2147483648LL, getIntValue(boundary->getNextRow(false, false).at(0)));
  ScopeGuard restore = [old = g_trivial_loop_join_threshold] {
    g_trivial_loop_join_threshold = old;
  };
  g_trivial_loop_join_threshold = 1;
  for (auto dt : {cpu, ExecutorDeviceType::GPU}) {
    if (skip_tests_on_gpu(dt)) {
      continue;
    }
    for (const std::string from : {"probe_width_w w JOIN probe_width_n n",
                                   "probe_width_n n JOIN probe_width_w w"}) {
      for (const bool null_safe : {false, true}) {
        const auto op = null_safe ? " IS NOT DISTINCT FROM " : " = ";
        const auto sql =
            "SELECT /*+ force_baseline_hash_join, table_reordering_off */ "
            "n.id * 100 + w.id AS pair FROM " +
            from + " ON w.k" + op + "n.k AND w.tag" + op + "n.tag ORDER BY pair;";
        SCOPED_TRACE(sql);
        auto rows = qr->runSQL(sql, dt, true, false);
        std::vector<int64_t> actual;
        for (size_t i = 0; i < rows->rowCount(); ++i) {
          actual.push_back(getIntValue(rows->getNextRow(false, false).at(0)));
        }
        const std::vector<int64_t> expected =
            null_safe ? std::vector<int64_t>{110, 210, 312, 414}
                      : std::vector<int64_t>{110, 210, 414};
        EXPECT_EQ(expected, actual);
      }
    }
  }
}

TEST(Select, InClauseHavingInvalidInnerCol) {
  auto drop_table = []() {
    for (std::string tbl : {"qe_1333_1", "qe_1333_2"}) {
      QR::get()->runDDLStatement("DROP TABLE IF EXISTS " + tbl + ";");
    }
  };
  ScopeGuard drop_tbls = [drop_table] { drop_table(); };
  drop_table();
  QR::get()->runDDLStatement("CREATE TABLE qe_1333_1 (a text encoding dict(32));");
  QR::get()->runDDLStatement("CREATE TABLE qe_1333_2 (s text encoding dict(32));");

  try {
    QR::get()->runSQL(
        "SELECT MAX(c) AS max_c FROM (SELECT COUNT(*) AS c FROM qe_1333_1 WHERE a IN "
        "(SELECT a FROM qe_1333_2 WHERE s = 'yes') GROUP BY a) LIMIT 5;",
        ExecutorDeviceType::CPU);
  } catch (std::exception const& e) {
    std::string const expected_err_msg{
        "Detected an invalid IN clause: table \"qe_1333_2\" does not have a column named "
        "\"a\""};
    EXPECT_TRUE(expected_err_msg.compare(e.what()) == 0);
  }
}

int main(int argc, char* argv[]) {
  testing::InitGoogleTest(&argc, argv);
  TestHelpers::init_logger_stderr_only(argc, argv);

  QR::init(BASE_PATH);

  int err{0};
  try {
    err = RUN_ALL_TESTS();
  } catch (const std::exception& e) {
    LOG(ERROR) << e.what();
  }
  QR::reset();
  return err;
}
