/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file ExplainTest.cpp
 * @brief Test suite for EXPLAIN commands
 */

#include <gtest/gtest.h>

#include "DBHandlerTestHelpers.h"
#include "Shared/SysDefinitions.h"
#include "Shared/scope.h"
#include "TestHelpers.h"

#ifndef BASE_PATH
#define BASE_PATH "./tmp"
#endif

class ExplainTest : public DBHandlerTestFixture {
 public:
  void SetUp() override {
    DBHandlerTestFixture::SetUp();
    sql("drop table if exists table_trivial;");
    sql("create table table_trivial (c1 integer);");
  }

  void TearDown() override {
    sql("drop table if exists table_trivial;");
    DBHandlerTestFixture::TearDown();
  }

 private:
};

TEST_F(ExplainTest, ExplainCmds) {
  // Basic tests to simply validate that EXPLAIN can be run
  //   and successfully accomplish simple parsing

  // TODO: verify output as well ?

  // EXPLAIN
  ASSERT_NO_THROW(sql("EXPLAIN SELECT COUNT(*) FROM table_trivial;"));

  // EXPLAIN OPTIMIZED
  ASSERT_NO_THROW(sql("EXPLAIN OPTIMIZED SELECT COUNT(*) FROM table_trivial;"));

  // EXPLAIN CALCITE
  ASSERT_NO_THROW(sql("EXPLAIN CALCITE SELECT COUNT(*) FROM table_trivial;"));

  // EXPLAIN PLAN
  ASSERT_NO_THROW(sql("EXPLAIN PLAN SELECT COUNT(*) FROM table_trivial;"));

  // After the "EXPLAIN PLAN" is stripped off the input and
  //   the remainder sent to Calcite it should throw an exception
  //   because "nonexistant_table_name" does not exist
  EXPECT_THROW(sql("EXPLAIN PLAN SELECT COUNT(*) FROM nonexistant_table_name;"),
               TDBException);
}

using OuterJoinHavingPlanTest = DBHandlerTestFixture;

TEST_F(OuterJoinHavingPlanTest, CountOfNullableRightArgumentIgnoresMisses) {
  const auto old_rewrites = system_parameters_.enable_experimental_query_rewrites;
  ScopeGuard restore = [&] {
    system_parameters_.enable_experimental_query_rewrites = old_rewrites;
    sql("DROP TABLE IF EXISTS having_right;");
    sql("DROP TABLE IF EXISTS having_left;");
  };
  sql("CREATE TABLE having_left (id INT, k INT);");
  sql("CREATE TABLE having_right (id INT, v INT);");
  sql("INSERT INTO having_left VALUES (1,10), (2,10), (3,20), (4,20), (5,30), (6,40);");
  sql("INSERT INTO having_right VALUES (1,6), (1,6), (1,NULL), (3,NULL), (5,-3);");
  const std::string from = " FROM having_left l LEFT JOIN having_right r ON l.id=r.id ";
  const std::string grouped = from + "GROUP BY l.k HAVING SUM(r.v)>0 ORDER BY l.k;";
  for (const bool enabled : {false, true}) {
    SCOPED_TRACE(enabled);
    system_parameters_.enable_experimental_query_rewrites = enabled;
    const auto check = [&](const std::string& query,
                           const bool can_reduce,
                           const ExpectedResult& expected) {
      SCOPED_TRACE(query);
      TQueryResult result;
      sql(result, "EXPLAIN CALCITE " + query);
      const auto& plan = result.row_set.columns.at(0).data.str_col.at(0);
      ASSERT_NE(std::string::npos,
                plan.find(enabled && can_reduce ? "joinType=[inner]" : "joinType=[left]"))
          << plan;
      sqlAndCompareResult(query, expected);
    };
    check("SELECT l.k, SUM(r.v), COUNT(r.v)" + grouped, true, {{i(10), i(12), i(2)}});
    check("SELECT l.k, SUM(r.v), COUNT(DISTINCT r.v)" + grouped,
          true,
          {{i(10), i(12), i(1)}});
    check("SELECT l.k, SUM(r.v), COUNT(*)" + grouped, false, {{i(10), i(12), i(4)}});
    check("SELECT l.k, SUM(r.v), SUM(l.id)" + grouped, false, {{i(10), i(12), i(5)}});
    check("SELECT l.k, SUM(r.v), COUNT(l.id)" + grouped, false, {{i(10), i(12), i(4)}});
    // A zero COUNT alone must not reject an entirely unmatched group.
    check("SELECT l.k, SUM(r.v), COUNT(r.v)" + from +
              "GROUP BY l.k HAVING COUNT(r.v)=0 ORDER BY l.k;",
          false,
          {{i(20), Null, i(0)}, {i(40), Null, i(0)}});
    sqlAndCompareResult(
        "SELECT SUM(r.v), COUNT(r.v)" + from + "WHERE l.k=99 HAVING SUM(r.v)>0;", {});
    sqlAndCompareResult(
        "SELECT SUM(r.v), COUNT(r.v)" + from + "WHERE l.k=99 HAVING COUNT(r.v)=0;",
        {{Null, i(0)}});
  }
}

int main(int argc, char** argv) {
  TestHelpers::init_logger_stderr_only(argc, argv);
  testing::InitGoogleTest(&argc, argv);
  DBHandlerTestFixture::initTestArgs(argc, argv);

  int err{0};
  try {
    testing::AddGlobalTestEnvironment(new DBHandlerTestEnvironment);
    err = RUN_ALL_TESTS();
  } catch (const std::exception& e) {
    LOG(ERROR) << e.what();
  }
  return err;
}
