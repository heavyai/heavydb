/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "QueryRunner/QueryRunner.h"
#include "Shared/ScalableDecimalOps.h"
#include "Shared/scope.h"

#ifdef HAVE_CUDA
#include "CudaMgr/CudaMgr.h"
#endif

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
extern int g_max_num_gpu_per_query;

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

TEST_P(DecimalProduct, ScalableAverageRejectsUnrepresentedProductPlans) {
  ddl("CREATE TABLE decimal_product_review (g INT, a DECIMAL(8,2), b DECIMAL(8,2));");
  insert("(1,2.00,0.25),(2,4.00,0.25)");
  const auto expect_average = [&](const std::string& sql, double expected) {
    const auto result = query(sql);
    const auto row = result->getNextRow(false, false);
    ASSERT_EQ(size_t(1), row.size());
    EXPECT_DOUBLE_EQ(expected, v<double>(row[0]));
    EXPECT_TRUE(result->getNextRow(false, false).empty());
  };

  expect_average("SELECT AVG(a) FROM decimal_product_review;", 3.0);
  expect_average("SELECT AVG(CAST(a AS DOUBLE)*b) FROM decimal_product_review;", 0.75);
  expect_average(
      "WITH q AS (SELECT a*b AS p FROM decimal_product_review) "
      "SELECT AVG(p) FROM q;",
      0.75);
  expect_average(
      "WITH q AS (SELECT CAST(a AS DOUBLE)*b AS p FROM decimal_product_review "
      "ORDER BY g LIMIT 1) SELECT AVG(p) FROM q;",
      0.5);
  if (!g_enable_scalable_decimal_ops) {
    return;
  }
  for (const std::string sql :
       {"SELECT AVG(a*b) OVER (PARTITION BY g) FROM decimal_product_review;",
        "WITH q AS (SELECT a*b AS p FROM decimal_product_review ORDER BY g LIMIT 1) "
        "SELECT AVG(p) FROM q;",
        "SELECT AVG(CASE WHEN g>0 THEN a*b ELSE NULL END) FROM decimal_product_review;",
        "WITH q AS (SELECT g, a*b AS p FROM decimal_product_review ORDER BY g LIMIT 1) "
        "SELECT AVG(q.p) FROM decimal_product_review t JOIN q ON t.g=q.g;"}) {
    SCOPED_TRACE(sql);
    try {
      query(sql);
      ADD_FAILURE() << "unrepresented DECIMAL product AVG executed";
    } catch (const std::runtime_error& e) {
      EXPECT_NE(std::string::npos,
                std::string(e.what()).find("scalable DECIMAL product AVG plan"))
          << e.what();
    }
  }
}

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

void expectProductAvgLayout(const ResultSet& r, size_t col, int scale) {
  const auto type = r.getColType(col);
  ASSERT_EQ(kDOUBLE, type.get_type());
  ASSERT_FALSE(type.get_notnull());
  const auto& target = r.getTargetInfos().at(col);
  ASSERT_EQ(kAVG, target.agg_kind);
  ASSERT_EQ(
      g_enable_scalable_decimal_ops ? WideDecimalLayout::Avg256 : WideDecimalLayout::None,
      target.wide_decimal_layout);
  ASSERT_EQ(g_enable_scalable_decimal_ops ? 5u : 2u,
            r.getQueryMemDesc().getColSlotContext().getSlotsForCol(col).size());
  if (g_enable_scalable_decimal_ops) {
    ASSERT_EQ(scale, target.wide_decimal_source_scale);
  }
}

TEST_P(DecimalProduct, BoundedProductPartialsKeepIndependentCounts) {
  ddl("CREATE TABLE decimal_product_review "
      "(a DECIMAL(9,2), b DECIMAL(9,1), c DECIMAL(6,2)) WITH (fragment_size=321);");
  const auto copies = [&](const std::string& tuple, size_t n) {
    std::string rows = tuple;
    for (size_t i = 1; i < n; ++i) {
      rows += "," + tuple;
    }
    insert(rows);
  };
  const bool wide = g_enable_scalable_decimal_ops;
  // A single warp gives each lane ten consecutive-stride products in the full
  // fragment. Ten of the ON terms exceed int64 even though each term fits.
  const std::string sql =
      "SELECT /*+ cuda_block_size(32), cuda_grid_size_multiplier(0.0001) */ "
      "SUM(a*b), AVG(CAST(a*c AS DECIMAL(15,2))), COUNT(*), MIN(a*b), MAX(a*b), "
      "AVG(a*b), SUM(CAST(a*c AS DECIMAL(15,2))) FROM decimal_product_review;";
  copies("(2,NULL,-0.50)", 321);
  {
    const auto r = query(sql);
    for (size_t i : {0u, 6u}) {
      ASSERT_EQ(wide ? WideDecimalLayout::Sum256 : WideDecimalLayout::None,
                r->getTargetInfos().at(i).wide_decimal_layout);
    }
    ASSERT_NO_FATAL_FAILURE(expectProductAvgLayout(*r, 1, 2));
    ASSERT_NO_FATAL_FAILURE(expectProductAvgLayout(*r, 5, 3));
    const auto row = r->getNextRow(false, false);
    ASSERT_EQ(7u, row.size());
    for (size_t i : {0u, 3u, 4u}) {
      expectCoefficient(row[i], r->getColType(i), 0, 0, true);
    }
    EXPECT_DOUBLE_EQ(-1., v<double>(row[1]));
    EXPECT_EQ(321, v<int64_t>(row[2]));
    EXPECT_EQ(NULL_DOUBLE, v<double>(row[5]));
    expectCoefficient(row[6], r->getColType(6), uint64_t(-32100), UINT64_MAX);
    EXPECT_TRUE(r->getNextRow(false, false).empty());
  }

  copies(wide ? "(9900000.00,99000000.0,0.01)" : "(99.00,990.0,0.01)", 320);
  insert("(NULL,1,1),(1.25,-2,0.02),(NULL,1,1),(0,1,NULL)");
  const auto td = QR::get()->getCatalog()->getMetadataForTable("decimal_product_review");
  ASSERT_TRUE(td && td->fragmenter);
  ASSERT_EQ(3u, td->fragmenter->getNumFragments());
  const auto r = query(sql);
  const auto row = r->getNextRow(false, false);
  ASSERT_EQ(7u, row.size());
  // At scale 3: 320 * (990000000^2) - 2500 = 17*2^64 + 37350746937620028.
  // OFF instead uses 9900^2; neither its terms nor its sum can overflow.
  ASSERT_EQ(3, r->getColType(0).get_scale());
  expectCoefficient(row[0],
                    r->getColType(0),
                    wide ? UINT64_C(37350746937620028) : UINT64_C(31363197500),
                    wide ? 17 : 0,
                    false,
                    wide);
  // The a*c tail rounds 0.025 to 0.03 per row. The denominators differ:
  // 642 valid a*c products, but only 322 valid a*b products (including zero).
  const int64_t cents = 320 * (wide ? INT64_C(9900000) : 99) - 32100 + 3;
  EXPECT_DOUBLE_EQ(cents / 64200., v<double>(row[1]));
  EXPECT_EQ(645, v<int64_t>(row[2]));
  expectCoefficient(row[3], r->getColType(3), uint64_t(-2500), UINT64_MAX);
  expectCoefficient(
      row[4], r->getColType(4), wide ? UINT64_C(980100000000000000) : UINT64_C(98010000));
  EXPECT_DOUBLE_EQ(wide ? 974012422360248.5 : 97401.23447204969, v<double>(row[5]));
  ASSERT_EQ(2, r->getColType(6).get_scale());
  expectCoefficient(
      row[6], r->getColType(6), uint64_t(cents), cents < 0 ? UINT64_MAX : 0);
  EXPECT_TRUE(r->getNextRow(false, false).empty());
}

TEST_P(DecimalProduct, GroupedProductPeerCountsStraddleSignedLimit) {
  ddl("CREATE TABLE decimal_product_review (g INT NOT NULL, a DECIMAL(9,2), "
      "b DECIMAL(9,1)) WITH (fragment_size=32);");
  const bool wide = g_enable_scalable_decimal_ops;
  const std::string operands = wide ? "9900000.00,99000000.0" : "99.00,990.0";
  const std::string sql =
      "SELECT /*+ cuda_block_size(32), cuda_grid_size_multiplier(0.0001) */ "
      "g, SUM(a*b), AVG(a*b), COUNT(*) FROM decimal_product_review GROUP BY g;";
  insert("(4,0,1)");
  {
    const auto r = query(sql);
    ASSERT_EQ(wide ? WideDecimalLayout::Sum256 : WideDecimalLayout::None,
              r->getTargetInfos().at(1).wide_decimal_layout);
    ASSERT_NO_FATAL_FAILURE(expectProductAvgLayout(*r, 2, 3));
  }
  // The first warp has nine interleaved negative peers, ten positive peers,
  // twelve NULLs and one valid zero. Nine full-magnitude terms fit int64.
  std::string rows;
  for (int i = 0; i < 9; ++i) {
    rows += "(1,-" + operands + "),(2," + operands + "),";
  }
  rows += "(2," + operands + ")";
  for (int i = 0; i < 12; ++i) {
    rows += ",(3,NULL,1)";
  }
  insert(rows);
  insert("(1,.01,.1),(2,-.01,.1),(3,1,NULL),(4,NULL,1)");
  const auto r = query(sql);
  ASSERT_EQ(3, r->getColType(1).get_scale());
  const uint64_t term = wide ? UINT64_C(980100000000000000) : UINT64_C(98010000);
  const auto positive = 10 * term - 1;
  const auto negative = 1 - 9 * static_cast<int64_t>(term);
  const std::array<uint64_t, 4> low_words{uint64_t(negative), positive, 0, 0};
  const std::array<double, 4> averages{
      negative / 10000., positive / 11000., NULL_DOUBLE, 0.};
  const std::array<int, 4> counts{10, 11, 13, 2};
  std::set<int64_t> groups;
  for (int i = 0; i < 4; ++i) {
    const auto row = r->getNextRow(false, false);
    ASSERT_EQ(4u, row.size());
    const auto g = v<int64_t>(row[0]);
    ASSERT_TRUE(g >= 1 && g <= 4 && groups.insert(g).second) << g;
    expectCoefficient(row[1],
                      r->getColType(1),
                      low_words[g - 1],
                      g == 1 ? UINT64_MAX : 0,
                      g == 3,
                      wide);
    EXPECT_DOUBLE_EQ(averages[g - 1], v<double>(row[2])) << g;
    EXPECT_EQ(counts[g - 1], v<int64_t>(row[3])) << g;
  }
  EXPECT_TRUE(r->getNextRow(false, false).empty());
}

TEST_P(DecimalProduct, ScalarProductMultifragPartialsPreserveLanes) {
  ddl("CREATE TABLE decimal_product_review "
      "(a DECIMAL(18,0), b DECIMAL(18,0), c DECIMAL(18,0), d DECIMAL(18,0)) "
      "WITH (fragment_size=4);");
  // Every target must be a marked scalar SUM or AVG for the GPU fast path.
  const std::string sql =
      "SELECT /*+ cuda_block_size(32), cuda_grid_size_multiplier(0.0001) */ "
      "SUM(a*b), AVG(a*c), SUM(a*d), AVG(b*d) FROM decimal_product_review;";
  const bool wide = g_enable_scalable_decimal_ops;
  insert("(3,2,NULL,NULL)");
  {
    const auto r = query(sql);
    ASSERT_EQ(4u, r->getTargetInfos().size());
    for (size_t i : {0u, 2u}) {
      ASSERT_EQ(wide ? WideDecimalLayout::Sum256 : WideDecimalLayout::None,
                r->getTargetInfos()[i].wide_decimal_layout);
    }
    ASSERT_NO_FATAL_FAILURE(expectProductAvgLayout(*r, 1, 0));
    ASSERT_NO_FATAL_FAILURE(expectProductAvgLayout(*r, 3, 0));
  }
  // W = A*B = 2^64-1 (255 in legacy mode). For even/odd fragment assignment,
  // the SUM partials are 2W+6 and -W+33; AVG numerators are W+15 and -W+26
  // with counts 2 and 4. Combining device averages or dropping a carry is wrong.
  const std::string a = wide ? "4294967295" : "15";
  const std::string b = wide ? "4294967297" : "17";
  const std::string twice_b = wide ? "8589934594" : "34";
  insert("(" + a + "," + twice_b + "," + b + ",NULL),(5,NULL,3,NULL),(NULL,3,4,NULL)");
  insert("(-" + a + "," + twice_b + "," + b +
         ",NULL),(7,3,2,NULL),"
         "(11,2,NULL,NULL),(0,NULL,3,1)");
  insert("(NULL,NULL,NULL,NULL),(NULL,2,3,NULL),(1,NULL,NULL,NULL),(NULL,4,5,NULL)");
  insert("(2,-5,6,NULL),(" + a + "," + b + ",NULL,NULL),(1,NULL,NULL,NULL)");
  const auto* td = QR::get()->getCatalog()->getMetadataForTable("decimal_product_review");
  ASSERT_TRUE(td && td->fragmenter);
  const auto input = td->fragmenter->getFragmentsForQuery();
  std::vector<size_t> fragment_rows;
  for (const auto& fragment : input.fragments) {
    fragment_rows.push_back(fragment.getPhysicalNumTuples());
  }
  ASSERT_EQ((std::vector<size_t>{4, 4, 4, 3}), fragment_rows);

  const auto dt = GetParam();
  ScopeGuard restore = [pipeline = g_enable_result_reduction_pipeline,
                        devices = g_max_num_gpu_per_query] {
    g_enable_result_reduction_pipeline = pipeline;
    g_max_num_gpu_per_query = devices;
  };
  const auto check = [&](bool multifrag, bool pipeline, int gpu_count) {
    SCOPED_TRACE(::testing::Message() << "multifrag=" << multifrag << " pipeline="
                                      << pipeline << " GPUs=" << gpu_count);
    g_enable_result_reduction_pipeline = pipeline;
    if (dt == ExecutorDeviceType::GPU) {
      g_max_num_gpu_per_query = gpu_count;
    }
    auto eo = QR::defaultExecutionOptionsForRunSQL();
    eo.allow_multifrag = multifrag;
    LOG(INFO) << "Scalar decimal partials: scalable=" << wide
              << " multifrag=" << multifrag << " pipeline=" << pipeline
              << " GPUs=" << gpu_count;
    const auto r = QR::get()->runSQL(sql, CompilationOptions::defaults(dt), eo);
    const auto row = r->getNextRow(false, false);
    ASSERT_EQ(4u, row.size());
    expectCoefficient(
        row[0], r->getColType(0), wide ? 38 : 294, wide ? 1 : 0, false, wide);
    EXPECT_DOUBLE_EQ(41. / 6., v<double>(row[1]));
    expectCoefficient(row[2], r->getColType(2), 0, 0, false, wide);
    EXPECT_EQ(NULL_DOUBLE, v<double>(row[3]));
    EXPECT_TRUE(r->getNextRow(false, false).empty());
  };
  const int gpu_count = dt == ExecutorDeviceType::GPU ? 1 : 0;
  ASSERT_NO_FATAL_FAILURE(check(false, true, gpu_count));
  ASSERT_NO_FATAL_FAILURE(check(true, false, gpu_count));
  ASSERT_NO_FATAL_FAILURE(check(true, true, gpu_count));
#ifdef HAVE_CUDA
  if (dt == ExecutorDeviceType::GPU &&
      QR::get()->getCatalog()->getDataMgr().getCudaMgr()->getDeviceCount() >= 2) {
    ASSERT_NO_FATAL_FAILURE(check(true, true, 2));
  }
#endif
}

TEST_P(DecimalProduct, ScalarProductJoinCountsMatchesAcrossFragments) {
  ScopeGuard restore = [pipeline = g_enable_result_reduction_pipeline] {
    g_enable_result_reduction_pipeline = pipeline;
  };
  ddl("CREATE TABLE decimal_product_review (k INT, x DECIMAL(18,0)) "
      "WITH (fragment_size=4);");
  const std::string drop = "DROP TABLE IF EXISTS decimal_product_factors;";
  ddl(drop);
  ScopeGuard cleanup = [&] { ddl(drop); };
  ddl("CREATE TABLE decimal_product_factors "
      "(k INT, a DECIMAL(18,0), b DECIMAL(18,0), c DECIMAL(18,0)) "
      "WITH (fragment_size=2);");
  const bool wide = g_enable_scalable_decimal_ops;
  const int64_t factor = wide ? INT64_C(4294967296) : 16;
  const auto f = std::to_string(factor);
  insert("(1," + f + "),(5,999),(3,2),(NULL,5)");
  insert("(2," + f + "),(4,7),(5,8),(3,NULL)");
  insert("(6,3),(5,1)");
  QR::get()->runSQL(
      "INSERT INTO decimal_product_factors VALUES "
      "(1," +
          f + ",1,NULL),(1," + f + ",2,NULL),(2,-" + f +
          ",NULL,NULL),(3,NULL,9,NULL),(4,0,1,0),(6,2,1,NULL);",
      ExecutorDeviceType::CPU);
  const std::string sql =
      "SELECT /*+ cuda_block_size(32), cuda_grid_size_multiplier(0.0001) */ "
      "SUM(x*a), AVG(x*b), SUM(x*c) FROM decimal_product_review l "
      "JOIN decimal_product_factors r ON ";
  for (const bool pipeline : {false, true}) {
    g_enable_result_reduction_pipeline = pipeline;
    for (const bool multifrag : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "pipeline=" << pipeline << " multifrag=" << multifrag);
      auto eo = QR::defaultExecutionOptionsForRunSQL();
      eo.allow_multifrag = multifrag;
      const auto run = [&](const std::string& suffix) {
        return QR::get()->runSQL(
            sql + suffix, CompilationOptions::defaults(GetParam()), eo);
      };
      const auto r = run("l.k=r.k;");
      const auto row = r->getNextRow(false, false);
      ASSERT_EQ(3u, row.size());
      // The two matches on key 1 contribute twice. Key 2 cancels one square.
      expectCoefficient(
          row[0], r->getColType(0), wide ? 6 : 262, wide ? 1 : 0, false, wide);
      EXPECT_DOUBLE_EQ((3 * factor + 28) / 5., v<double>(row[1]));
      expectCoefficient(row[2], r->getColType(2), 0);
      // Key 5 occurs in every outer fragment but has no match. The other
      // predicate can prune the entire scan.
      for (const auto* suffix : {"l.k=r.k WHERE l.k=5;", "l.k=r.k WHERE l.k>100;"}) {
        const auto empty = run(suffix);
        const auto nulls = empty->getNextRow(false, false);
        ASSERT_EQ(3u, nulls.size());
        expectCoefficient(nulls[0], empty->getColType(0), 0, 0, true);
        EXPECT_EQ(NULL_DOUBLE, v<double>(nulls[1]));
        expectCoefficient(nulls[2], empty->getColType(2), 0, 0, true);
      }
      if (pipeline && multifrag) {
        // Only the last fragment survives. A loop join on the three unmatched
        // fives must count each match with key 6 once, across inner fragments.
        const auto last = run("l.k=r.k WHERE l.k=6;");
        const auto tail = last->getNextRow(false, false);
        ASSERT_EQ(3u, tail.size());
        expectCoefficient(tail[0], last->getColType(0), 6);
        EXPECT_DOUBLE_EQ(3., v<double>(tail[1]));
        expectCoefficient(tail[2], last->getColType(2), 0, 0, true);
        const auto loop = run("l.k<r.k WHERE l.k=5;");
        const auto matches = loop->getNextRow(false, false);
        ASSERT_EQ(3u, matches.size());
        expectCoefficient(matches[0], loop->getColType(0), 2016);
        EXPECT_DOUBLE_EQ(336., v<double>(matches[1]));
        expectCoefficient(matches[2], loop->getColType(2), 0, 0, true);
      }
      if (wide && multifrag && GetParam() == ExecutorDeviceType::GPU) {
        eo.just_explain = true;
        for (const auto* suffix : {"l.k=r.k;", "l.k<r.k WHERE l.k=5;"}) {
          const auto ir = run(suffix)->getNextRow(true, true);
          ASSERT_EQ(1u, ir.size());
          const auto text = boost::get<std::string>(v<NullableString>(ir[0]));
          EXPECT_EQ(pipeline, text.find("decimal.lane.merge") != std::string::npos);
        }
      }
    }
  }
}

TEST_P(DecimalProduct, ScalarProductMergePreservesEveryFragmentContribution) {
  REQUIRE_SCALABLE_DECIMAL_OPS();
  if (GetParam() != ExecutorDeviceType::GPU) {
    GTEST_SKIP() << "Exercises GPU scalar reductions";
  }
  ScopeGuard restore = [pipeline = g_enable_result_reduction_pipeline] {
    g_enable_result_reduction_pipeline = pipeline;
  };
  g_enable_result_reduction_pipeline = true;
  ddl("CREATE TABLE decimal_product_review (a DECIMAL(18,0), b DECIMAL(18,0), "
      "c DECIMAL(18,0)) WITH (fragment_size=8);");
  auto eo = QR::defaultExecutionOptionsForRunSQL();
  eo.allow_multifrag = true;
  const auto run = [&] {
    return QR::get()->runSQL(
        "SELECT /*+ cuda_block_size(32), cuda_grid_size_multiplier(0.0001) */ "
        "SUM(a*b), AVG(a*c) FROM decimal_product_review;",
        CompilationOptions::defaults(GetParam()),
        eo);
  };
  insert("(1,1,1)");
  {
    const auto r = run();
    ASSERT_EQ(WideDecimalLayout::Sum256, r->getTargetInfos().at(0).wide_decimal_layout);
    ASSERT_NO_FATAL_FAILURE(expectProductAvgLayout(*r, 1, 0));
  }
  // Each of 14 full fragments supplies +/-2^64, its own low bit, and 0..6
  // extra non-NULL zeros for AVG. Fragment 0's low bit was inserted above.
  std::string rows;
  for (unsigned i = 0; i < 14; ++i) {
    const std::string factor = (i % 7) % 2 ? "-4294967296" : "4294967296";
    rows += "(4294967296," + factor + "," + factor + "),";
    if (i != 0) {
      const auto bit = std::to_string(1u << i);
      rows += "(1," + bit + "," + bit + "),";
    }
    for (unsigned j = 0; j < 6; ++j) {
      rows += j < i % 7 ? "(0,NULL,1)," : "(0,NULL,NULL),";
    }
  }
  // The short tail subtracts 2^64 from SUM, 2*2^64 from AVG's numerator.
  insert(rows + "(4294967296,-4294967296,-8589934592),(1,16384,NULL)");
  const auto* td = QR::get()->getCatalog()->getMetadataForTable("decimal_product_review");
  ASSERT_TRUE(td && td->fragmenter);
  ASSERT_EQ(15u, td->fragmenter->getNumFragments());
  LOG(INFO) << "Scalar decimal fragment contributions: fragments=15 gpu_limit="
            << g_max_num_gpu_per_query;
  const auto r = run();
  const auto row = r->getNextRow(false, false);
  ASSERT_EQ(2u, row.size());
  // SUM = 2^64 + (2^15-1); AVG numerator = 2^14-1, count = 2*(2+...+8)+1.
  expectCoefficient(row[0], r->getColType(0), 32767, 1, false, true);
  EXPECT_DOUBLE_EQ(16383. / 71., v<double>(row[1]));
  EXPECT_TRUE(r->getNextRow(false, false).empty());
}

TEST_P(DecimalProduct, MixedTripleProductsKeepWideFallback) {
  ddl("CREATE TABLE decimal_product_review (id INT NOT NULL, x DECIMAL(18,2), "
      "y DECIMAL(18,2), z DECIMAL(3,0)) WITH (fragment_size=4);");
  const bool wide = g_enable_scalable_decimal_ops;
  const std::string select =
      "SELECT /*+ cuda_block_size(1), cuda_grid_size_multiplier(0.0001) */ "
      "SUM(x*y*z), AVG(x*y*z), MIN(x*y*z), MAX(x*y*z), COUNT(*) "
      "FROM decimal_product_review";
  insert("(1,.01,.02,3)");
  {
    const auto r = query(select + ";");
    ASSERT_EQ(wide ? WideDecimalLayout::Sum256 : WideDecimalLayout::None,
              r->getTargetInfos().at(0).wide_decimal_layout);
    ASSERT_NO_FATAL_FAILURE(expectProductAvgLayout(*r, 1, 4));
  }
  // The first four rows mix 6, 2^65, NULL, and zero in unscaled units.
  // For the zero row the first multiply alone overflows int64; it must
  // still contribute to the AVG count. OFF substitutes small factors.
  insert(wide ? "(2,42949672.96,42949672.96,2),(3,NULL,.02,3),"
                "(4,42949672.96,42949672.96,0),(5,-42949672.95,42949672.96,2),"
                "(6,4000000000000000.00,.01,-1)"
              : "(2,.16,.16,2),(3,NULL,.02,3),(4,.16,.16,0),(5,-.15,.16,2),"
                "(6,40.00,.01,-1)");
  insert("(7,0,.01,NULL),(8,-.01,.02,3)");
  {
    const auto r = query(select + " WHERE id <= 4;");
    const auto row = r->getNextRow(false, false);
    ASSERT_EQ(5u, row.size());
    expectCoefficient(
        row[0], r->getColType(0), wide ? 6 : 518, wide ? 2 : 0, false, wide);
    EXPECT_DOUBLE_EQ((wide ? 0x1p65 + 6. : 518.) / 30000., v<double>(row[1]));
    expectCoefficient(row[2], r->getColType(2), 0);
    expectCoefficient(
        row[3], r->getColType(3), wide ? 0 : 512, wide ? 2 : 0, false, wide);
    EXPECT_EQ(4, v<int64_t>(row[4]));
    EXPECT_TRUE(r->getNextRow(false, false).empty());
  }
  // Mixing in -2^65 + 2^33 leaves a nonzero residual. The next term,
  // -4*10^17, fits int64 but exceeds the preferred block's magnitude bound.
  const int64_t sum = wide ? INT64_C(8589934592) - INT64_C(400000000000000000) : -3968;
  const auto r = query(select + ";");
  const auto row = r->getNextRow(false, false);
  ASSERT_EQ(5u, row.size());
  expectCoefficient(row[0], r->getColType(0), uint64_t(sum), UINT64_MAX);
  EXPECT_DOUBLE_EQ(sum / 60000., v<double>(row[1]));
  expectCoefficient(row[2],
                    r->getColType(2),
                    wide ? UINT64_C(8589934592) : uint64_t(-4000),
                    wide ? UINT64_MAX - 1 : UINT64_MAX,
                    false,
                    wide);
  expectCoefficient(row[3], r->getColType(3), wide ? 0 : 512, wide ? 2 : 0, false, wide);
  EXPECT_EQ(8, v<int64_t>(row[4]));
  EXPECT_TRUE(r->getNextRow(false, false).empty());
}

TEST_P(DecimalProduct, ProductAvgGlobalNumeratorAndNulls) {
  ddl("CREATE TABLE decimal_product_review (a DECIMAL(18,6), b DECIMAL(18,6)) "
      "WITH (fragment_size=1);");
  const std::string sql =
      "SELECT COUNT(*), AVG(a*b), SUM(a*b) FROM decimal_product_review;";
  const auto check = [&](int64_t n, double avg, uint64_t sum, bool empty) {
    const auto r = query(sql);
    if (!empty) {
      ASSERT_NO_FATAL_FAILURE(expectProductAvgLayout(*r, 1, 12));
      ASSERT_EQ(g_enable_scalable_decimal_ops ? WideDecimalLayout::Sum256
                                              : WideDecimalLayout::None,
                r->getTargetInfos().at(2).wide_decimal_layout);
    }
    const auto row = r->getNextRow(false, false);
    ASSERT_EQ(3u, row.size());
    ASSERT_EQ(n, v<int64_t>(row[0]));
    ASSERT_DOUBLE_EQ(avg, v<double>(row[1]));
    ASSERT_NO_FATAL_FAILURE(expectCoefficient(row[2],
                                              r->getColType(2),
                                              sum,
                                              0,
                                              empty,
                                              !empty && g_enable_scalable_decimal_ops));
    ASSERT_TRUE(r->getNextRow(false, false).empty());
  };
  ASSERT_NO_FATAL_FAILURE(check(0, NULL_DOUBLE, 0, true));
  insert("(3,1),(NULL,1),(1,NULL)");
  ASSERT_NO_FATAL_FAILURE(check(3, 3., UINT64_C(3000000000000), false));
  if (g_enable_scalable_decimal_ops) {
    // Each term fits int64; the numerator does not. Only run after checking
    // this same query selected wide states for both aggregate targets.
    insert("(6000000,1),(6000000,1)");
    ASSERT_NO_FATAL_FAILURE(check(5, 4000001., UINT64_C(12000003000000000000), false));
  }
}

TEST_P(DecimalProduct, ProductAvgGroupedCancellation) {
  ddl("CREATE TABLE decimal_product_review (g INT NOT NULL, a DECIMAL(18,6), "
      "b DECIMAL(18,6)) WITH (fragment_size=1);");
  insert("(1,.000001,.000001),(2,NULL,1),(2,1,NULL),(3,-3,1)");
  const auto check = [&](bool expanded) {
    const auto r = query(
        "SELECT g, AVG(a*b), COUNT(*) FROM decimal_product_review "
        "GROUP BY g;");
    ASSERT_NO_FATAL_FAILURE(expectProductAvgLayout(*r, 1, 12));
    std::set<int64_t> seen;
    for (int i = 0; i < 3; ++i) {
      const auto row = r->getNextRow(false, false);
      ASSERT_EQ(3u, row.size());
      const auto g = v<int64_t>(row[0]);
      ASSERT_TRUE(g >= 1 && g <= 3 && seen.insert(g).second);
      const double avg = g == 1 ? (expanded ? 2e-13 : 1e-12)
                                : (g == 2 ? NULL_DOUBLE : (expanded ? 0. : -3.));
      EXPECT_DOUBLE_EQ(avg, v<double>(row[1]));
      EXPECT_EQ(g == 1 ? (expanded ? 5 : 1) : (g == 2 || expanded ? 2 : 1),
                v<int64_t>(row[2]));
    }
    ASSERT_TRUE(r->getNextRow(false, false).empty());
  };
  ASSERT_NO_FATAL_FAILURE(check(false));
  if (g_enable_scalable_decimal_ops) {
    // The scale-12 unit survives cancellation. An all-null group and a true
    // zero average must also remain distinguishable after reducing fragments.
    insert("(1,6000000,1),(1,6000000,1),(1,-6000000,1),(1,-6000000,1),(3,3,1)");
    ASSERT_NO_FATAL_FAILURE(check(true));
  }
}

TEST_P(DecimalProduct, ProductAvgRoundsCastInputs) {
  ddl("CREATE TABLE decimal_product_review (a DECIMAL(18,6), b DECIMAL(18,6)) "
      "WITH (fragment_size=1);");
  insert("(-1.125,1),(-1.25,1),(NULL,1)");
  const auto r = query(
      "SELECT AVG(CAST(a*b AS DECIMAL(18,2))), AVG(a*b), COUNT(a) "
      "FROM decimal_product_review;");
  ASSERT_NO_FATAL_FAILURE(expectProductAvgLayout(*r, 0, 2));
  ASSERT_NO_FATAL_FAILURE(expectProductAvgLayout(*r, 1, 12));
  const auto row = r->getNextRow(false, false);
  ASSERT_EQ(3u, row.size());
  EXPECT_DOUBLE_EQ(-1.19, v<double>(row[0]));
  EXPECT_DOUBLE_EQ(-1.1875, v<double>(row[1]));
  EXPECT_EQ(2, v<int64_t>(row[2]));
  EXPECT_TRUE(r->getNextRow(false, false).empty());
}

TEST_P(DecimalProduct, ProductAvgFeedsScalarConsumers) {
  ddl("CREATE TABLE decimal_product_review (g INT NOT NULL, a DECIMAL(18,6), "
      "b DECIMAL(18,6)) WITH (fragment_size=1);");
  insert("(1,3,1),(2,2,1),(2,2,1),(3,NULL,1),(4,-9,1)");

  const auto filtered = query(
      "SELECT g, AVG(a*b), COUNT(*) FROM decimal_product_review "
      "GROUP BY g HAVING AVG(a*b) > 2.5;");
  const auto kept = filtered->getNextRow(false, false);
  ASSERT_EQ(3u, kept.size());
  EXPECT_EQ(1, v<int64_t>(kept[0]));
  EXPECT_DOUBLE_EQ(3., v<double>(kept[1]));
  EXPECT_EQ(1, v<int64_t>(kept[2]));
  EXPECT_TRUE(filtered->getNextRow(false, false).empty());

  const auto casted =
      query("SELECT CAST(AVG(a*b) AS FLOAT) FROM decimal_product_review;");
  const auto cast_row = casted->getNextRow(false, false);
  ASSERT_EQ(1u, cast_row.size());
  ASSERT_EQ(kFLOAT, casted->getColType(0).get_type());
  EXPECT_FLOAT_EQ(-0.5f, v<float>(cast_row[0]));
  EXPECT_TRUE(casted->getNextRow(false, false).empty());

  const auto nested = query(
      "SELECT MAX(m) FROM (SELECT g, AVG(a*b) AS m "
      "FROM decimal_product_review GROUP BY g) q;");
  const auto max_row = nested->getNextRow(false, false);
  ASSERT_EQ(1u, max_row.size());
  EXPECT_DOUBLE_EQ(3., v<double>(max_row[0]));
  EXPECT_TRUE(nested->getNextRow(false, false).empty());

  // Group 2 has the larger sum (4 > 3), but group 1 has the larger average.
  const auto ordered = query(
      "SELECT g, AVG(a*b) FROM decimal_product_review "
      "GROUP BY g ORDER BY AVG(a*b) DESC NULLS LAST LIMIT 2;");
  for (int64_t key : {1, 2}) {
    const auto row = ordered->getNextRow(false, false);
    ASSERT_EQ(2u, row.size());
    EXPECT_EQ(key, v<int64_t>(row[0]));
    EXPECT_DOUBLE_EQ(key == 1 ? 3. : 2., v<double>(row[1]));
  }
  EXPECT_TRUE(ordered->getNextRow(false, false).empty());
}

TEST_P(DecimalProduct, ProductAvgRejectsUnsupportedExactChainOnlyWhenEnabled) {
  ddl("CREATE TABLE decimal_product_review (a DECIMAL(10,2), b DECIMAL(10,2));");
  insert("(1.50,2.00),(-1.00,.50),(NULL,1.00)");
  const auto ordinary = query(
      "SELECT AVG(CAST(a AS DOUBLE)*b), AVG(a) "
      "FROM decimal_product_review;");
  for (size_t i = 0; i < 2; ++i) {
    EXPECT_EQ(kDOUBLE, ordinary->getColType(i).get_type());
    EXPECT_FALSE(ordinary->getColType(i).get_notnull());
    EXPECT_EQ(WideDecimalLayout::None,
              ordinary->getTargetInfos().at(i).wide_decimal_layout);
  }
  const auto row = ordinary->getNextRow(false, false);
  ASSERT_EQ(2u, row.size());
  EXPECT_DOUBLE_EQ(1.25, v<double>(row[0]));
  EXPECT_DOUBLE_EQ(.25, v<double>(row[1]));
  EXPECT_TRUE(ordinary->getNextRow(false, false).empty());

  const std::string chain = "SELECT AVG(a*b*a*b) FROM decimal_product_review;";
  if (g_enable_scalable_decimal_ops) {
    try {
      query(chain);
      FAIL() << "accepted an unsupported exact AVG product";
    } catch (const std::exception& e) {
      EXPECT_NE(
          std::string::npos,
          std::string(e.what()).find("Unsupported DECIMAL product for scalable AVG"))
          << e.what();
    }
  } else {
    const auto stock = query(chain);
    const auto chain_row = stock->getNextRow(false, false);
    ASSERT_EQ(1u, chain_row.size());
    EXPECT_DOUBLE_EQ(4.625, v<double>(chain_row[0]));
    EXPECT_TRUE(stock->getNextRow(false, false).empty());
  }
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
