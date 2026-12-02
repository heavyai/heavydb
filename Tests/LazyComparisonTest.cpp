/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "QueryRunner/QueryRunner.h"
#include "Tests/TestHelpers.h"

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

extern bool g_enable_deferred_lazy_fetch;

namespace {
using QR = QueryRunner::QueryRunner;
using Rows = std::vector<std::vector<std::optional<int64_t>>>;
constexpr auto null = std::nullopt;

class LazyComparisonTest : public ::testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    g_enable_deferred_lazy_fetch = GetParam();
    QR::get()->runDDLStatement("DROP TABLE IF EXISTS lazy_cmp;");
    QR::get()->runDDLStatement("CREATE TABLE lazy_cmp(x INT, y INT, payload INT);");
    QR::get()->runSQL(
        "INSERT INTO lazy_cmp VALUES (-7,9,41),(5,5,42),"
        "(12,NULL,43),(NULL,2,44),(20,3,45),(8,9,46);",
        ExecutorDeviceType::CPU);
  }
  void TearDown() override {
    g_enable_deferred_lazy_fetch = saved_;
    QR::get()->runDDLStatement("DROP TABLE lazy_cmp;");
  }

  void check(const std::string& targets,
             Rows expected,
             std::optional<bool> last_target_lazy = std::nullopt) {
    auto result = QR::get()->runSQL("SELECT " + targets + " FROM lazy_cmp;",
                                    ExecutorDeviceType::CPU);
    Rows actual;
    for (size_t i = 0; i < result->rowCount(); ++i) {
      const auto row = result->getNextRow(false, false);
      ASSERT_EQ(expected.front().size(), row.size());
      auto& values = actual.emplace_back();
      for (size_t j = 0; j < row.size(); ++j) {
        if (TestHelpers::is_null_tv(row[j], result->getColType(j))) {
          values.emplace_back(null);
        } else {
          values.emplace_back(TestHelpers::v<int64_t>(row[j]));
        }
      }
    }
    std::sort(actual.begin(), actual.end());
    std::sort(expected.begin(), expected.end());
    EXPECT_EQ(expected, actual);
    if (last_target_lazy.has_value()) {
      const auto& fetch = result->getLazyFetchInfo();
      ASSERT_EQ(expected.front().size(), fetch.size());
      EXPECT_EQ(*last_target_lazy, fetch.back().is_lazily_fetched);
    }
  }

 private:
  const bool saved_ = g_enable_deferred_lazy_fetch;
};

TEST_P(LazyComparisonTest, CaseAfterProjectedOperand) {
  check("x, CASE WHEN x > 5 THEN 1 ELSE 0 END",
        {{-7, 0}, {5, 0}, {12, 1}, {null, 0}, {20, 1}, {8, 1}});
}

TEST_P(LazyComparisonTest, NullableComparisonAfterBothOperands) {
  // Retrying without lazy fetch also decodes the unrelated payload. The prepass
  // can keep that target lazy without replacing an operand value with its row id.
  check("x, y, x > y, payload",
        {{-7, 9, 0, 41},
         {5, 5, 0, 42},
         {12, null, null, 43},
         {null, 2, null, 44},
         {20, 3, 1, 45},
         {8, 9, 0, 46}},
        GetParam());
}

TEST_P(LazyComparisonTest, ComparisonBeforeProjectedOperands) {
  check("x > y, x, y, payload",
        {{0, -7, 9, 41},
         {0, 5, 5, 42},
         {null, 12, null, 43},
         {null, null, 2, 44},
         {1, 20, 3, 45},
         {0, 8, 9, 46}},
        true);
}

INSTANTIATE_TEST_SUITE_P(FetchPolicy,
                         LazyComparisonTest,
                         ::testing::Bool(),
                         [](const auto& info) {
                           return info.param ? "Deferred" : "Baseline";
                         });
}  // namespace

int main(int argc, char** argv) {
  TestHelpers::init_logger_stderr_only(argc, argv);
  ::testing::InitGoogleTest(&argc, argv);
  QR::init(BASE_PATH);
  const int status = RUN_ALL_TESTS();
  QR::reset();
  return status;
}
