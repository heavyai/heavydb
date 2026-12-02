/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "QueryRunner/QueryRunner.h"
#include "Shared/ScalableDecimalOps.h"
#include "Shared/scope.h"

#include <gtest/gtest.h>
#include <rapidjson/document.h>
#include <array>
#include <set>
#include <type_traits>

namespace result_set {
struct FinalizedDecimalTarget;
}

extern bool g_allow_cpu_retry;
extern bool g_allow_query_step_cpu_retry;
extern bool g_use_query_resultset_cache;
extern bool g_enable_result_reduction_pipeline;

namespace {
using QR = QueryRunner::QueryRunner;

template <typename T>
T v(const TargetValue& cell) {
  return boost::get<T>(boost::get<ScalarTargetValue>(cell));
}

const std::string product_12 =
    "CAST(price AS DECIMAL(18,6)) * CAST(tax AS DECIMAL(18,6))";

#define REQUIRE_SCALABLE_DECIMAL_OPS()                                     \
  do {                                                                     \
    if (!g_enable_scalable_decimal_ops) {                                  \
      GTEST_SKIP() << "Requires --enable-scalable-decimal-ops at startup"; \
    }                                                                      \
  } while (false)

// The 20-digit oracle must not pass through double or a one-word result.
void expectCoefficient(const TargetValue& value,
                       const SQLTypeInfo& ti,
                       const uint64_t lo,
                       const uint64_t hi = 0,
                       const bool is_null = false,
                       const bool needs_wide = false) {
  boost::apply_visitor(
      [&](const auto& cell) {
        using Cell = std::decay_t<decltype(cell)>;
        if constexpr (std::is_same_v<Cell, result_set::FinalizedDecimalTarget>) {
          EXPECT_EQ(ti.get_scale(), cell.scale);
          ASSERT_EQ(!is_null, cell.coefficient.has_value());
          if (!is_null) {
            EXPECT_EQ(lo, cell.coefficient->words[0]);
            EXPECT_EQ(hi, cell.coefficient->words[1]);
          }
        } else if constexpr (std::is_same_v<Cell, ScalarTargetValue>) {
          ASSERT_FALSE(needs_wide) << "the exact coefficient exceeds int64";
          const auto* raw = boost::get<int64_t>(&cell);
          ASSERT_NE(nullptr, raw) << "expected an unscaled integer";
          if (is_null) {
            EXPECT_EQ(inline_int_null_val(ti), *raw);
          } else {
            EXPECT_EQ(lo, static_cast<uint64_t>(*raw));
            EXPECT_EQ(hi, *raw < 0 ? UINT64_MAX : UINT64_C(0));
          }
        } else {
          FAIL() << "unexpected raw DECIMAL result alternative";
        }
      },
      value);
}

class DecimalProduct : public ::testing::TestWithParam<ExecutorDeviceType> {
 protected:
  void SetUp() override {
    RecordProperty("scalable_decimal_ops", g_enable_scalable_decimal_ops ? "on" : "off");
    if (GetParam() == ExecutorDeviceType::GPU && !QR::get()->gpusPresent()) {
      GTEST_SKIP() << "Requires CUDA";
    }
    g_allow_cpu_retry = g_allow_query_step_cpu_retry = g_use_query_resultset_cache =
        false;
    ddl("DROP TABLE IF EXISTS decimal_product_review;");
  }
  void TearDown() override {
    g_allow_cpu_retry = retry_;
    g_allow_query_step_cpu_retry = step_retry_;
    g_use_query_resultset_cache = recycle_;
    if (!IsSkipped()) {
      ddl("DROP TABLE IF EXISTS decimal_product_review;");
    }
  }
  void ddl(const std::string& query) { QR::get()->runDDLStatement(query); }
  void insert(const std::string& rows) {
    QR::get()->runSQL("INSERT INTO decimal_product_review VALUES " + rows + ";",
                      ExecutorDeviceType::CPU);
  }
  ResultSetPtr query(const std::string& select) {
    return QR::get()->runSQL(select, GetParam());
  }
  void expectInputs(int64_t count, const std::string& column) {
    auto r = query("SELECT COUNT(*), COUNT(" + column + ") FROM decimal_product_review;");
    const auto row = r->getNextRow(false, false);
    ASSERT_EQ(size_t(2), row.size());
    ASSERT_EQ(count, v<int64_t>(row[0]));
    ASSERT_EQ(count, v<int64_t>(row[1]));
  }

 private:
  const bool retry_ = g_allow_cpu_retry;
  const bool step_retry_ = g_allow_query_step_cpu_retry;
  const bool recycle_ = g_use_query_resultset_cache;
};

TEST_P(DecimalProduct, ExtremaObserveOnlyTheWinningTripleAtTheRequestedScale) {
  REQUIRE_SCALABLE_DECIMAL_OPS();
  ddl("CREATE TABLE decimal_product_review "
      "(x DECIMAL(18,10), y DECIMAL(18,10)) WITH (fragment_size=1);");
  insert(
      "(-10000.0000000000,10000.0000000000),"
      "(NULL,NULL),(1.0000000000,-1.0000000000)");
  const bool saved = g_enable_result_reduction_pipeline;
  ScopeGuard restore = [&] { g_enable_result_reduction_pipeline = saved; };
  for (bool pipeline : {false, true}) {
    SCOPED_TRACE(pipeline);
    g_enable_result_reduction_pipeline = pipeline;
    // At scale 30 the large coefficients are +/-10^42. They must not be
    // finalized while competing with +/-10^30. When a large one wins,
    // the requested scale-2 result fits: 10^12 dollars = 10^14 cents.
    const auto r = query(
        "SELECT MAX(x*x*x), MIN(y*y*y), CAST(MIN(x*x*x) AS DECIMAL(18,2)), "
        "CAST(MAX(y*y*y) AS DECIMAL(18,2)), COUNT(*), COUNT(x) FROM "
        "decimal_product_review;");
    const auto row = r->getNextRow(false, false);
    ASSERT_EQ(6u, row.size());
    for (size_t i = 0; i < 4; ++i) {
      const auto type = r->getColType(i);
      ASSERT_TRUE(type.is_decimal()) << type.to_string();
      EXPECT_EQ(i < 2 ? 38 : 18, type.get_precision());
      EXPECT_EQ(i < 2 ? 30 : 2, type.get_scale());
    }
    expectCoefficient(row[0],
                      r->getColType(0),
                      UINT64_C(5076944270305263616),
                      UINT64_C(54210108624),
                      false,
                      true);
    expectCoefficient(row[1],
                      r->getColType(1),
                      UINT64_C(13369799803404288000),
                      UINT64_C(18446744019499442991),
                      false,
                      true);
    expectCoefficient(row[2],
                      r->getColType(2),
                      static_cast<uint64_t>(-INT64_C(100000000000000)),
                      UINT64_MAX);
    expectCoefficient(row[3], r->getColType(3), UINT64_C(100000000000000));
    EXPECT_EQ(int64_t(3), v<int64_t>(row[4]));
    EXPECT_EQ(int64_t(2), v<int64_t>(row[5]));
    EXPECT_TRUE(r->getNextRow(false, false).empty());
  }
}

TEST_P(DecimalProduct, EqualProductsHaveOneDistinctValue) {
  ddl("CREATE TABLE decimal_product_review (a DECIMAL(15,2), b DECIMAL(15,3)) "
      "WITH (fragment_size=1);");
  insert("(2.00,0.150)");
  insert("(3.00,0.100)");
  ASSERT_NO_FATAL_FAILURE(expectInputs(2, "b"));
  const auto result = query("SELECT a*b FROM decimal_product_review;");
  ASSERT_EQ(GetParam(), result->getDeviceType());
  const auto ti = result->getColType(0);
  ASSERT_TRUE(ti.is_decimal()) << ti.to_string();
  EXPECT_EQ(30, ti.get_dimension());
  EXPECT_EQ(5, ti.get_scale());
  const auto layout = g_enable_scalable_decimal_ops ? WideDecimalLayout::Value128
                                                    : WideDecimalLayout::None;
  ASSERT_EQ(layout, result->getTargetInfos().at(0).wide_decimal_layout);
  EXPECT_EQ(g_enable_scalable_decimal_ops ? 3u : 1u,
            result->getQueryMemDesc().getColSlotContext().getSlotsForCol(0).size());
  ASSERT_EQ(size_t(2), result->rowCount());
  for (size_t i = 0; i < 2; ++i) {
    const auto row = result->getNextRow(false, false);
    ASSERT_EQ(size_t(1), row.size());
    expectCoefficient(row[0], ti, 30000, 0, false, g_enable_scalable_decimal_ops);
  }
  const std::string distinct_sql =
      "SELECT COUNT(DISTINCT a*b) FROM decimal_product_review;";
  const auto json =
      QR::get()->getCalcitePlan(distinct_sql, false, true, false)->getExplanation();
  rapidjson::Document plan;
  plan.Parse(json.c_str());
  ASSERT_FALSE(plan.HasParseError());
  ASSERT_TRUE(plan.IsObject() && plan.HasMember("rels") && plan["rels"].IsArray());
  ASSERT_FALSE(plan["rels"].Empty());
  std::set<std::string> keys;
  for (const auto& rel : plan["rels"].GetArray()) {
    if (rel.HasMember("exprs") && rel["exprs"].IsArray()) {
      for (const auto& expr : rel["exprs"].GetArray()) {
        if (expr.IsObject() && expr.HasMember("op") && expr["op"].IsString()) {
          std::string op = expr["op"].GetString();
          if (op.rfind("$DECIMAL_PRODUCT_KEY_", 0) == 0) {
            keys.insert(op);
          }
        }
      }
    }
  }
  const std::set<std::string> wide_keys{"$DECIMAL_PRODUCT_KEY_0",
                                        "$DECIMAL_PRODUCT_KEY_1",
                                        "$DECIMAL_PRODUCT_KEY_2",
                                        "$DECIMAL_PRODUCT_KEY_3"};
  EXPECT_EQ(g_enable_scalable_decimal_ops ? wide_keys : std::set<std::string>{}, keys)
      << json;
  const auto distinct = query(distinct_sql);
  ASSERT_EQ(size_t(1), distinct->rowCount());
  EXPECT_EQ(INT64_C(1), v<int64_t>(distinct->getNextRow(false, false).at(0)));
  const auto mixed = query(
      "SELECT CAST(a AS DOUBLE)*b, a*CAST(b AS FLOAT) FROM decimal_product_review;");
  EXPECT_EQ(kDOUBLE, mixed->getColType(0).get_type());
  EXPECT_EQ(kFLOAT, mixed->getColType(1).get_type());
}

TEST_P(DecimalProduct, ExactMaximumAndCountOfEqualProducts) {
  ddl("CREATE TABLE decimal_product_review (a DECIMAL(15,2), b DECIMAL(15,3)) "
      "WITH (fragment_size=1);");
  insert("(2.00,0.150),(3.00,0.100)");
  const auto result = query("SELECT MAX(a*b), COUNT(*) FROM decimal_product_review;");
  const auto ti = result->getColType(0);
  ASSERT_TRUE(ti.is_decimal()) << ti.to_string();
  ASSERT_EQ(30, ti.get_precision());
  ASSERT_EQ(5, ti.get_scale());
  EXPECT_EQ(
      g_enable_scalable_decimal_ops ? WideDecimalLayout::Max256 : WideDecimalLayout::None,
      result->getTargetInfos().at(0).wide_decimal_layout);
  const auto row = result->getNextRow(false, false);
  ASSERT_EQ(2u, row.size());
  expectCoefficient(row[0], ti, 30000, 0, false, g_enable_scalable_decimal_ops);
  EXPECT_EQ(2, v<int64_t>(row[1]));
  EXPECT_TRUE(result->getNextRow(false, false).empty());

  const auto distinct =
      query("SELECT MIN(DISTINCT a*b), MAX(DISTINCT a*b) FROM decimal_product_review;");
  const auto unique_row = distinct->getNextRow(false, false);
  ASSERT_EQ(2u, unique_row.size());
  for (size_t i = 0; i < unique_row.size(); ++i) {
    ASSERT_TRUE(distinct->getColType(i).is_decimal());
    expectCoefficient(unique_row[i],
                      distinct->getColType(i),
                      30000,
                      0,
                      false,
                      g_enable_scalable_decimal_ops);
  }

  const auto mixed = query(
      "SELECT MIN(CAST(a AS FLOAT)*b), MAX(a*CAST(b AS DOUBLE)) "
      "FROM decimal_product_review;");
  ASSERT_EQ(kFLOAT, mixed->getColType(0).get_type());
  ASSERT_EQ(kDOUBLE, mixed->getColType(1).get_type());
  const auto approximate = mixed->getNextRow(false, false);
  ASSERT_EQ(2u, approximate.size());
  EXPECT_FLOAT_EQ(0.3f, v<float>(approximate[0]));
  EXPECT_DOUBLE_EQ(0.3, v<double>(approximate[1]));
}

TEST_P(DecimalProduct, OrderProductsByExactCoefficientOrFollowingKey) {
  REQUIRE_SCALABLE_DECIMAL_OPS();
  ddl("CREATE TABLE decimal_product_review (id INT NOT NULL, a DECIMAL(18,6), "
      "b DECIMAL(18,6)) WITH (fragment_size=2);");
  // In unscaled units: (2^32-1)*(2^32+1), zero, NULL, -2^64, +2^64.
  // The two largest coefficients are one unit apart but round to the same DOUBLE.
  insert(
      "(5,4294.967295,4294.967297),(4,0.000000,4294.967296),"
      "(2,NULL,4294.967296),(3,-4294.967296,4294.967296),"
      "(1,4294.967296,4294.967296)");
  const auto check = [&](const std::string& order, const std::vector<int64_t>& ids) {
    SCOPED_TRACE(order);
    const auto result = query(
        "SELECT a*b AS product, id FROM decimal_product_review "
        "ORDER BY " +
        order + ";");
    ASSERT_EQ(GetParam(), result->getDeviceType());
    ASSERT_EQ(2u, result->getTargetInfos().size());
    ASSERT_EQ(WideDecimalLayout::Value128,
              result->getTargetInfos()[0].wide_decimal_layout);
    EXPECT_FALSE(result->getQueryMemDesc().useStreamingTopN());
    const auto ti = result->getColType(0);
    ASSERT_TRUE(ti.is_decimal());
    EXPECT_EQ(36, ti.get_dimension());
    EXPECT_EQ(12, ti.get_scale());
    ASSERT_EQ(ids.size(), result->rowCount());
    for (const auto id : ids) {
      const auto row = result->getNextRow(false, false);
      ASSERT_EQ(2u, row.size());
      ASSERT_EQ(id, v<int64_t>(row[1]));
      const uint64_t lo = id == 5 ? UINT64_MAX : 0;
      const uint64_t hi = id == 3 ? UINT64_MAX : id == 1 ? 1 : 0;
      expectCoefficient(row[0], ti, lo, hi, id == 2, true);
    }
    EXPECT_TRUE(result->getNextRow(false, false).empty());
  };
  ASSERT_NO_FATAL_FAILURE(check("product ASC NULLS FIRST", {2, 3, 4, 5, 1}));
  ASSERT_NO_FATAL_FAILURE(check("product DESC NULLS LAST LIMIT 2", {1, 5}));
  ASSERT_NO_FATAL_FAILURE(check("id ASC LIMIT 4", {1, 2, 3, 4}));
}

TEST_P(DecimalProduct, ProductExtremaDistinguishSignedNeighborsAcrossFragments) {
  REQUIRE_SCALABLE_DECIMAL_OPS();
  ddl("CREATE TABLE decimal_product_review (g INT NOT NULL, a DECIMAL(18,6), "
      "b DECIMAL(18,6)) WITH (fragment_size=2);");
  // P=2^64 and Q=P-1=(2^32-1)*(2^32+1) in unscaled units. Each sign
  // has two distinct SQL values but only one double presentation.
  ASSERT_EQ(std::stod("18446744.073709551615"), std::stod("18446744.073709551616"));
  ASSERT_EQ(std::stod("-18446744.073709551615"), std::stod("-18446744.073709551616"));
  insert(
      "(1,4294.967295,4294.967297),(3,-4294.967296,4294.967296),"
      "(2,4294.967296,4294.967296),(4,-4294.967295,4294.967297),"
      "(1,NULL,4294.967296),(5,NULL,4294.967296),"
      "(1,4294.967296,4294.967296),(3,-4294.967295,4294.967297),"
      "(5,4294.967296,NULL)");
  const auto td = QR::get()->getCatalog()->getMetadataForTable("decimal_product_review");
  ASSERT_TRUE(td && td->fragmenter);
  ASSERT_GE(td->fragmenter->getNumFragments(), size_t(5));
  const auto check_type = [](const SQLTypeInfo& type) {
    ASSERT_TRUE(type.is_decimal()) << type.to_string();
    EXPECT_EQ(36, type.get_precision());
    EXPECT_EQ(12, type.get_scale());
    EXPECT_FALSE(type.get_notnull());
  };
  const auto global =
      query("SELECT MIN(a*b),COUNT(*),MAX(a*b) FROM decimal_product_review;");
  ASSERT_NO_FATAL_FAILURE(check_type(global->getColType(0)));
  ASSERT_NO_FATAL_FAILURE(check_type(global->getColType(2)));
  const auto extrema = global->getNextRow(false, false);
  ASSERT_EQ(3u, extrema.size());
  expectCoefficient(extrema[0], global->getColType(0), 0, UINT64_MAX, false, true);
  EXPECT_EQ(9, v<int64_t>(extrema[1]));
  expectCoefficient(extrema[2], global->getColType(2), 0, 1, false, true);
  EXPECT_TRUE(global->getNextRow(false, false).empty());

  struct Expected {
    int64_t group, count;
    uint64_t min_lo, min_hi, max_lo, max_hi;
  };
  // DESC minimum sorts P before Q and -Q before -P. Ordering only by
  // their doubles would give the opposite order from the secondary group key.
  const Expected expected[] = {{2, 1, 0, 1, 0, 1},
                               {1, 3, UINT64_MAX, 0, 0, 1},
                               {4, 1, 1, UINT64_MAX, 1, UINT64_MAX},
                               {3, 2, 0, UINT64_MAX, 1, UINT64_MAX},
                               {5, 2, 0, 0, 0, 0}};
  const ScopeGuard restore = [saved = g_enable_result_reduction_pipeline] {
    g_enable_result_reduction_pipeline = saved;
  };
  for (const bool pipeline : {false, true}) {
    SCOPED_TRACE(pipeline);
    g_enable_result_reduction_pipeline = pipeline;
    const auto r = query(
        "SELECT MIN(a*b) AS m, g, COUNT(*), MAX(a*b) "
        "FROM decimal_product_review GROUP BY g ORDER BY m DESC NULLS LAST,g;");
    ASSERT_NO_FATAL_FAILURE(check_type(r->getColType(0)));
    ASSERT_NO_FATAL_FAILURE(check_type(r->getColType(3)));
    for (const auto& e : expected) {
      const auto row = r->getNextRow(false, false);
      ASSERT_EQ(4u, row.size());
      ASSERT_EQ(e.group, v<int64_t>(row[1]));
      EXPECT_EQ(e.count, v<int64_t>(row[2]));
      expectCoefficient(row[0], r->getColType(0), e.min_lo, e.min_hi, e.group == 5, true);
      expectCoefficient(row[3], r->getColType(3), e.max_lo, e.max_hi, e.group == 5, true);
    }
    EXPECT_TRUE(r->getNextRow(false, false).empty());
  }
}

TEST_P(DecimalProduct, SignedProductAggregatesRespectStartupMode) {
  ddl("CREATE TABLE decimal_product_review (g INT NOT NULL, a DECIMAL(15,2), "
      "b DECIMAL(15,3)) WITH (fragment_size=1);");
  // All unscaled products fit a signed word, including before aggregation.
  insert("(1,-2.00,.150),(2,NULL,.100),(3,-1.25,.100),(1,3.00,.100)");
  const std::string aggs = "SUM(a*b),MIN(a*b),MAX(a*b),COUNT(*)";
  const std::string from = " FROM decimal_product_review";
  const auto check_types = [&](const ResultSetPtr& r, size_t first) {
    const WideDecimalLayout wide[] = {
        WideDecimalLayout::Sum256, WideDecimalLayout::Min256, WideDecimalLayout::Max256};
    for (size_t i = 0; i < 3; ++i) {
      const auto t = r->getColType(first + i);
      ASSERT_TRUE(t.is_decimal()) << t.to_string();
      EXPECT_EQ(5, t.get_scale());
      EXPECT_EQ(g_enable_scalable_decimal_ops && i == 0 ? 38 : 30, t.get_precision());
      EXPECT_EQ(g_enable_scalable_decimal_ops ? wide[i] : WideDecimalLayout::None,
                r->getTargetInfos().at(first + i).wide_decimal_layout);
    }
  };
  const auto check_values = [&](const ResultSetPtr& r,
                                const std::vector<TargetValue>& row,
                                size_t first,
                                std::array<int64_t, 3> expected,
                                bool null,
                                int64_t count) {
    for (size_t i = 0; i < expected.size(); ++i) {
      const auto x = expected[i];
      expectCoefficient(row.at(first + i),
                        r->getColType(first + i),
                        static_cast<uint64_t>(x),
                        x < 0 ? UINT64_MAX : 0,
                        null,
                        g_enable_scalable_decimal_ops);
    }
    EXPECT_EQ(count, v<int64_t>(row.at(first + 3)));
  };
  const auto global = query("SELECT " + aggs + from + ";");
  ASSERT_NO_FATAL_FAILURE(check_types(global, 0));
  const auto row = global->getNextRow(false, false);
  ASSERT_EQ(4u, row.size());
  check_values(global, row, 0, {-12500, -30000, 30000}, false, 4);
  EXPECT_TRUE(global->getNextRow(false, false).empty());

  const auto grouped = query("SELECT g," + aggs + from + " GROUP BY g;");
  ASSERT_NO_FATAL_FAILURE(check_types(grouped, 1));
  std::set<int64_t> groups;
  for (int i = 0; i < 3; ++i) {
    const auto group = grouped->getNextRow(false, false);
    ASSERT_EQ(5u, group.size());
    const auto key = v<int64_t>(group[0]);
    ASSERT_TRUE(key >= 1 && key <= 3 && groups.insert(key).second);
    if (key == 1) {
      check_values(grouped, group, 1, {0, -30000, 30000}, false, 2);
    } else if (key == 2) {
      check_values(grouped, group, 1, {0, 0, 0}, true, 1);
    } else {
      check_values(grouped, group, 1, {-12500, -12500, -12500}, false, 1);
    }
  }
  EXPECT_TRUE(grouped->getNextRow(false, false).empty());
}

TEST_P(DecimalProduct, SmallDecimalExtremaKeepSingleSlot) {
  ddl("CREATE TABLE decimal_product_review (a DECIMAL(9,2), b DECIMAL(9,2));");
  insert("(-2.00,0.15),(3.00,0.10),(NULL,0.15)");
  const auto result =
      query("SELECT MIN(a*b), MAX(a*b), SUM(a) FROM decimal_product_review;");
  ASSERT_EQ(3u, result->getTargetInfos().size());
  const auto& slots = result->getQueryMemDesc().getColSlotContext();
  for (size_t i = 0; i < 3; ++i) {
    ASSERT_EQ(WideDecimalLayout::None, result->getTargetInfos()[i].wide_decimal_layout);
    ASSERT_EQ(1u, slots.getSlotsForCol(i).size());
    ASSERT_TRUE(result->getColType(i).is_decimal());
    EXPECT_EQ(i == 2 ? 2 : 4, result->getColType(i).get_scale());
  }
  const auto row = result->getNextRow(false, false);
  ASSERT_EQ(3u, row.size());
  EXPECT_EQ(-3000, v<int64_t>(row[0]));
  EXPECT_EQ(3000, v<int64_t>(row[1]));
  EXPECT_EQ(100, v<int64_t>(row[2]));
}

TEST_P(DecimalProduct, ProductExtremaHonorPerInputCasts) {
  ddl("CREATE TABLE decimal_product_review (a DECIMAL(18,6), b DECIMAL(18,6)) "
      "WITH (fragment_size=1);");
  const auto empty =
      query("SELECT MAX(a*b),COUNT(*),MIN(a*b) FROM decimal_product_review;");
  const auto empty_row = empty->getNextRow(false, false);
  ASSERT_EQ(3u, empty_row.size());
  for (const auto i : {0u, 2u}) {
    const auto t = empty->getColType(i);
    ASSERT_TRUE(t.is_decimal());
    EXPECT_EQ(36, t.get_precision());
    EXPECT_EQ(12, t.get_scale());
    EXPECT_FALSE(t.get_notnull());
    expectCoefficient(empty_row[i], t, 0, 0, true, g_enable_scalable_decimal_ops);
  }
  EXPECT_EQ(0, v<int64_t>(empty_row[1]));
  EXPECT_TRUE(empty->getNextRow(false, false).empty());

  // Both modes round signed half cents. Only the scalable input exceeds int64.
  insert(g_enable_scalable_decimal_ops
             ? "(98765432.125000,1.000000),(NULL,1.000000),(-98765432.125000,1.000000)"
             : "(12.125000,1.000000),(NULL,1.000000),(-12.125000,1.000000)");
  const auto result = query(
      "SELECT MIN(CAST(a*b AS DECIMAL(18,2))), COUNT(*), "
      "MAX(CAST(a*b AS DECIMAL(18,2))) FROM decimal_product_review;");
  const auto row = result->getNextRow(false, false);
  ASSERT_EQ(3u, row.size());
  for (const auto i : {0u, 2u}) {
    const auto t = result->getColType(i);
    ASSERT_TRUE(t.is_decimal());
    EXPECT_EQ(18, t.get_precision());
    EXPECT_EQ(2, t.get_scale());
    const int64_t cents = g_enable_scalable_decimal_ops ? INT64_C(9876543213) : 1213;
    expectCoefficient(
        row[i], t, static_cast<uint64_t>(i ? cents : -cents), i ? 0 : UINT64_MAX);
  }
  EXPECT_EQ(3, v<int64_t>(row[1]));
  EXPECT_TRUE(result->getNextRow(false, false).empty());
}

TEST_P(DecimalProduct, GroupedChargeKeepsScale) {
  ddl("CREATE TABLE decimal_product_review (g INT, price DECIMAL(15,2), "
      "disc DECIMAL(15,2), tax DECIMAL(15,2)) WITH (fragment_size=1);");
  insert("(1,14.38,.01,.06),(1,14.68,.02,.05),(2,NULL,.01,.06)");
  const auto result = query(
      "SELECT g,SUM(price*(1-disc)*(1+tax)) FROM decimal_product_review GROUP BY g;");
  const auto ti = result->getColType(1);
  ASSERT_TRUE(ti.is_decimal()) << ti.to_string();
  EXPECT_EQ(6, ti.get_scale());
  ASSERT_EQ(size_t(2), result->rowCount());
  std::set<int64_t> groups;
  for (size_t i = 0; i < 2; ++i) {
    const auto row = result->getNextRow(false, false);
    ASSERT_EQ(size_t(2), row.size());
    const auto g = v<int64_t>(row[0]);
    ASSERT_TRUE(groups.insert(g).second);
    ASSERT_TRUE(g == 1 || g == 2);
    expectCoefficient(row[1], ti, 30196092, 0, g == 2);
  }
  const auto q = query(
      "SELECT SUM(price*(1-disc)*(1+tax)) "
      "FROM decimal_product_review WHERE g=1;");
  EXPECT_EQ(30.196092, v<double>(q->getNextRow(true, true).at(0)));
}

TEST_P(DecimalProduct, ScalarCountBeforeWideSumKeepsHiddenGroupKey) {
  ddl("CREATE TABLE decimal_product_review (g INT NOT NULL, a DECIMAL(15,2), "
      "b DECIMAL(15,3)) WITH (fragment_size=2);");
  insert("(1,2.00,.150),(2,NULL,.100),(1,3.00,.100)");
  const auto result =
      query("SELECT COUNT(*), SUM(a*b) FROM decimal_product_review GROUP BY g;");
  ASSERT_EQ(2u, result->getTargetInfos().size());
  EXPECT_EQ(
      g_enable_scalable_decimal_ops ? WideDecimalLayout::Sum256 : WideDecimalLayout::None,
      result->getTargetInfos()[1].wide_decimal_layout);
  const auto& desc = result->getQueryMemDesc();
  ASSERT_EQ(QueryDescriptionType::GroupByPerfectHash, desc.getQueryDescriptionType());
  if (g_enable_scalable_decimal_ops) {
    EXPECT_FALSE(desc.hasKeylessHash());
    EXPECT_FALSE(desc.interleavedBins(GetParam()));
    EXPECT_FALSE(desc.isGpuSharedMemoryUsed());
  }
  const auto ti = result->getColType(1);
  ASSERT_TRUE(ti.is_decimal());
  ASSERT_EQ(5, ti.get_scale());
  ASSERT_EQ(2u, result->rowCount());
  std::set<int64_t> counts;
  for (size_t i = 0; i < 2; ++i) {
    const auto row = result->getNextRow(false, false);
    ASSERT_EQ(2u, row.size());
    const auto count = v<int64_t>(row[0]);
    ASSERT_TRUE(count == 1 || count == 2);
    ASSERT_TRUE(counts.insert(count).second);
    expectCoefficient(row[1], ti, 60000, 0, count == 1, g_enable_scalable_decimal_ops);
  }
}

TEST_P(DecimalProduct, EightCastedProductsKeepTheirScaleBeforeFinalCast) {
  REQUIRE_SCALABLE_DECIMAL_OPS();
  ddl("CREATE TABLE decimal_product_review (price DECIMAL(15,2), tax DECIMAL(15,2)) "
      "WITH (fragment_size=2);");
  for (int i = 0; i < 8; ++i) {
    insert("(7567369.19,1.00)");
  }
  ASSERT_NO_FATAL_FAILURE(expectInputs(8, "price"));
  const std::string sum = "SUM(" + product_12 + ")";
  const std::string from = " FROM decimal_product_review;";
  const auto raw = query("SELECT " + sum + from);
  const auto ti = raw->getColType(0);
  ASSERT_TRUE(ti.is_decimal()) << ti.to_string();
  ASSERT_EQ(38, ti.get_precision());
  ASSERT_EQ(12, ti.get_scale());
  ASSERT_EQ(size_t(1), raw->rowCount());
  // 60538953520000000000 = 3*2^64 + 5198721298871345152.
  expectCoefficient(raw->getNextRow(false, false).at(0),
                    ti,
                    UINT64_C(5198721298871345152),
                    3,
                    false,
                    true);
  const auto approx = query("SELECT " + sum + from);
  EXPECT_EQ(60538953.52, v<double>(approx->getNextRow(true, true).at(0)));
  const auto cents = query("SELECT CAST(" + sum + " AS DECIMAL(18,2))" + from);
  ASSERT_TRUE(cents->getColType(0).is_decimal());
  ASSERT_EQ(2, cents->getColType(0).get_scale());
  expectCoefficient(
      cents->getNextRow(false, false).at(0), cents->getColType(0), 6053895352);
}

TEST_P(DecimalProduct, RoundAfterSumIsNotRoundEachInput) {
  ddl("CREATE TABLE decimal_product_review (price DECIMAL(15,3), tax DECIMAL(15,2)) "
      "WITH (fragment_size=1);");
  for (int i = 0; i < 2; ++i) {
    insert("(0.005,1.00)");
  }
  ASSERT_NO_FATAL_FAILURE(expectInputs(2, "price"));
  const bool saved = g_enable_result_reduction_pipeline;
  ScopeGuard restore = [&] { g_enable_result_reduction_pipeline = saved; };
  for (const bool pipeline : {false, true}) {
    SCOPED_TRACE(pipeline);
    g_enable_result_reduction_pipeline = pipeline;
    const auto r =
        query("SELECT CAST(SUM(" + product_12 + ") AS DECIMAL(18,2)), SUM(CAST(" +
              product_12 + " AS DECIMAL(18,2))) FROM decimal_product_review;");
    const auto row = r->getNextRow(false, false);
    ASSERT_EQ(size_t(2), row.size());
    for (size_t i = 0; i < 2; ++i) {
      ASSERT_TRUE(r->getColType(i).is_decimal());
      ASSERT_EQ(2, r->getColType(i).get_scale());
      expectCoefficient(row[i], r->getColType(i), i + 1);
    }
  }
}

TEST_P(DecimalProduct, EmptyAndCancellingPartialsKeepNeighboringCount) {
  REQUIRE_SCALABLE_DECIMAL_OPS();
  ddl("CREATE TABLE decimal_product_review (a DECIMAL(18,6), b DECIMAL(18,6)) "
      "WITH (fragment_size=1);");
  const std::string sql = "SELECT SUM(a*b), COUNT(*) FROM decimal_product_review;";
  {
    const auto r = query(sql);
    const auto row = r->getNextRow(false, false);
    ASSERT_EQ(size_t(2), row.size());
    ASSERT_EQ(12, r->getColType(0).get_scale());
    expectCoefficient(row[0], r->getColType(0), 0, 0, true);
    EXPECT_EQ(0, v<int64_t>(row[1]));
  }
  insert(
      "(100000000000.000000,100000000000.000000),(.000001,.000001),"
      "(NULL,1),(-100000000000.000000,100000000000.000000)");
  const auto r = query(sql);
  const auto row = r->getNextRow(false, false);
  ASSERT_EQ(size_t(2), row.size());
  ASSERT_EQ(12, r->getColType(0).get_scale());
  expectCoefficient(row[0], r->getColType(0), 1);
  EXPECT_EQ(4, v<int64_t>(row[1]));
}

TEST_P(DecimalProduct, FinalCastDoesNotFirstNarrowTheCompletedSum) {
  REQUIRE_SCALABLE_DECIMAL_OPS();
  ddl("CREATE TABLE decimal_product_review (x DECIMAL(18,10));");
  insert("(10000.0000000000)");
  ASSERT_NO_FATAL_FAILURE(expectInputs(1, "x"));
  // x*x*x is 10^42 at scale 30, but 10^14 at scale 2. Even DECIMAL(38,30)
  // cannot represent the former coefficient. Only request the narrowed result.
  const auto r = query(
      "SELECT CAST(SUM(x*x*x) AS DECIMAL(18,2)) "
      "FROM decimal_product_review;");
  ASSERT_TRUE(r->getColType(0).is_decimal());
  ASSERT_EQ(18, r->getColType(0).get_precision());
  ASSERT_EQ(2, r->getColType(0).get_scale());
  const auto row = r->getNextRow(false, false);
  ASSERT_EQ(size_t(1), row.size());
  expectCoefficient(row[0], r->getColType(0), UINT64_C(100000000000000));
  EXPECT_TRUE(r->getNextRow(false, false).empty());
}

TEST_P(DecimalProduct, FinalProjectReadsEachScaleFromTheSameGroup) {
  ddl("CREATE TABLE decimal_product_review "
      "(g INT, price DECIMAL(15,2), tax DECIMAL(15,2)) WITH (fragment_size=1);");
  insert("(1,1.25,1.01)");
  insert("(3,NULL,1.01)");
  const auto sum = "SUM(" + product_12 + ")";
  const auto r =
      query("SELECT CAST(" + sum + " AS DECIMAL(18,3)), g, " + sum + ", CAST(" + sum +
            " AS DECIMAL(18,2)), COUNT(*) "
            "FROM decimal_product_review GROUP BY g;");
  ASSERT_EQ(size_t(5), r->colCount());
  for (size_t i : {0u, 2u, 3u}) {
    ASSERT_TRUE(r->getColType(i).is_decimal());
  }
  ASSERT_EQ(3, r->getColType(0).get_scale());
  ASSERT_EQ(12, r->getColType(2).get_scale());
  ASSERT_EQ(2, r->getColType(3).get_scale());
  std::set<int64_t> groups;
  for (size_t n = 0; n < 2; ++n) {
    const auto row = r->getNextRow(false, false);
    ASSERT_EQ(size_t(5), row.size());
    const auto key = v<int64_t>(row[1]);
    ASSERT_TRUE(key == 1 || key == 3);
    ASSERT_TRUE(groups.insert(key).second);
    expectCoefficient(row[0], r->getColType(0), 1263, 0, key == 3);
    expectCoefficient(row[2], r->getColType(2), UINT64_C(1262500000000), 0, key == 3);
    expectCoefficient(row[3], r->getColType(3), 126, 0, key == 3);
    EXPECT_EQ(1, v<int64_t>(row[4]));
  }
  EXPECT_TRUE(r->getNextRow(false, false).empty());
}

INSTANTIATE_TEST_SUITE_P(Device,
                         DecimalProduct,
                         ::testing::Values(ExecutorDeviceType::CPU,
                                           ExecutorDeviceType::GPU),
                         [](const auto& p) {
                           return p.param == ExecutorDeviceType::CPU ? "CPU" : "GPU";
                         });
}  // namespace
