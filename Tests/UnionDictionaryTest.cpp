/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <optional>
#include <string>
#include <vector>

#include "QueryRunner/QueryRunner.h"
#include "Shared/scope.h"
#include "Tests/TestHelpers.h"

extern bool g_enable_union;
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

INSTANTIATE_TEST_SUITE_P(Output,
                         UnionDictionaryTest,
                         ::testing::Bool(),
                         [](const auto& p) { return p.param ? "Columnar" : "Rowwise"; });
}  // namespace

int main(int argc, char** argv) {
  TestHelpers::init_logger_stderr_only(argc, argv);
  ::testing::InitGoogleTest(&argc, argv);
  QR::init(BASE_PATH);
  const auto status = RUN_ALL_TESTS();
  QR::reset();
  return status;
}
