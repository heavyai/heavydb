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
#include "QueryEngine/RelAlgOptimizer.h"
#include "QueryEngine/RelLeftDeepInnerJoin.h"
#include "Shared/SysDefinitions.h"
#include "Shared/scope.h"
#include "TestHelpers.h"
#include "ThriftHandler/CommandLineOptions.h"

#ifndef BASE_PATH
#define BASE_PATH "./tmp"
#endif

class JoinNormalizationTest : public DBHandlerTestFixture {
 public:
  void SetUp() override {
    DBHandlerTestFixture::SetUp();
    saved_native_ = g_enable_experimental_query_rewrites;
    saved_planner_ = system_parameters_.enable_experimental_query_rewrites;
    setRewrites(false);
    dropTables();
    sql("create table join_norm_fact (id integer, x integer, y integer, g text);");
    sql("create table join_norm_dim (id integer, z integer, h text);");
    sql("insert into join_norm_fact values (1, 10, 1, 'p');");
    sql("insert into join_norm_fact values (2, 20, 2, 'q');");
    sql("insert into join_norm_fact values (3, 30, 3, 'p');");
    sql("insert into join_norm_fact values (4, 40, 0, 'q');");
    sql("insert into join_norm_fact values (5, 50, 5, 'r');");
    sql("insert into join_norm_dim values (1, 100, 'u');");
    sql("insert into join_norm_dim values (2, 200, 'v');");
    sql("insert into join_norm_dim values (3, 300, 'u');");
    sql("insert into join_norm_dim values (3, 301, 'v');");
    sql("insert into join_norm_dim values (5, 500, 'w');");
  }

  void TearDown() override {
    g_enable_experimental_query_rewrites = saved_native_;
    system_parameters_.enable_experimental_query_rewrites = saved_planner_;
    dropTables();
    DBHandlerTestFixture::TearDown();
  }

  std::string explainPlan(const std::string& query) {
    TQueryResult result;
    sql(result, "EXPLAIN PLAN " + query);
    return result.row_set.columns.at(0).data.str_col.at(0);
  }

  void setRewrites(bool enabled) {
    g_enable_experimental_query_rewrites = enabled;
    system_parameters_.enable_experimental_query_rewrites = enabled;
  }

  void checkFilteredGroupsInSpatialJoin() {
    sql("CREATE TABLE norm_geo_polys (id INT, poly GEOMETRY(POLYGON, 4326));");
    ScopeGuard drop_polys = [&] { sql("DROP TABLE norm_geo_polys;"); };
    sql("CREATE TABLE norm_geo_pts (grp INT, x DOUBLE, y DOUBLE);");
    ScopeGuard drop_pts = [&] { sql("DROP TABLE norm_geo_pts;"); };
    sql("INSERT INTO norm_geo_polys VALUES "
        "(1, 'POLYGON((0 0,10 0,10 10,0 10,0 0))'),"
        "(2, 'POLYGON((-9 -9,-3 -9,-3 -3,-9 -3,-9 -9))');");
    sql("INSERT INTO norm_geo_pts VALUES (1,1,1),(1,3,3),(2,-5,-5),(2,-7,-7),"
        "(3,20,20);");
    const std::string query =
        "SELECT p.id, d.grp FROM norm_geo_polys p JOIN "
        "(SELECT grp, AVG(x) ax, AVG(y) ay FROM norm_geo_pts "
        " GROUP BY grp HAVING AVG(x) > 0) d "
        "ON ST_Contains(p.poly, ST_SetSRID(ST_Point(d.ax, d.ay), 4326));";
    for (const bool rewrites : {false, true}) {
      SCOPED_TRACE(rewrites);
      setRewrites(rewrites);
      const auto plan = explainPlan(query);
      EXPECT_EQ(plan.find("RelFilter(") == std::string::npos, rewrites) << plan;
      sqlAndCompareResult(query, {{i(1), i(1)}});
    }
  }

 private:
  bool saved_native_;
  bool saved_planner_;
  void dropTables() {
    sql("drop table if exists join_norm_fact;");
    sql("drop table if exists join_norm_dim;");
  }
};

TEST_F(JoinNormalizationTest, GeoJoinDoesNotRepeatAnInputSample) {
  auto& catalog = getCatalog();
  const std::vector<std::string> fields{"id"};
  auto scan = [&](const char* name) {
    return std::make_shared<RelScan>(
        catalog.getMetadataForTable(name, false), fields, catalog);
  };
  for (const bool sample : {false, true}) {
    for (const bool build_side : {false, true}) {
      auto a = scan("join_norm_fact"), b = scan("join_norm_dim");
      std::vector<std::unique_ptr<const RexScalar>> args;
      args.emplace_back(std::make_unique<RexInput>(a.get(), 0));
      std::unique_ptr<const RexScalar> pred =
          std::make_unique<RexOperator>(kISNOTNULL, args, SQLTypeInfo(kBOOLEAN, true));
      if (sample) {
        std::vector<std::unique_ptr<const RexScalar>> sampling;
        sampling.emplace_back(
            std::make_unique<RexLiteral>(0.5, kDOUBLE, kDOUBLE, 0, 0, 0, 0));
        std::vector<std::unique_ptr<const RexScalar>> both;
        both.emplace_back(std::move(pred));
        both.emplace_back(std::make_unique<RexFunctionOperator>(
            "SAMPLE_RATIO", sampling, SQLTypeInfo(kBOOLEAN, true)));
        pred = std::make_unique<RexOperator>(kAND, both, SQLTypeInfo(kBOOLEAN, true));
      }
      auto filtered = std::make_shared<RelFilter>(pred, a);
      std::vector<std::unique_ptr<const RexScalar>> geo;
      geo.emplace_back(std::make_unique<RexInput>(filtered.get(), 0));
      geo.emplace_back(std::make_unique<RexInput>(b.get(), 0));
      std::unique_ptr<const RexScalar> match = std::make_unique<RexOperator>(
          kBBOX_INTERSECT, geo, SQLTypeInfo(kBOOLEAN, true));
      std::shared_ptr<const RelAlgNode> left = filtered, right = b;
      if (build_side) {
        std::swap(left, right);
      }
      auto join = std::make_shared<RelJoin>(left, right, match, JoinType::INNER);
      std::vector<std::shared_ptr<RelAlgNode>> nodes{a, b, filtered, join};
      inline_geo_join_input_filters(nodes);
      EXPECT_EQ(join->getInput(build_side ? 1 : 0),
                sample ? static_cast<const RelAlgNode*>(filtered.get()) : a.get());
    }
  }
}

TEST_F(JoinNormalizationTest, FilteredGroupsInSpatialJoinOnCpu) {
  const auto old_mode = getExecuteMode();
  ASSERT_TRUE(setExecuteMode(TExecuteMode::CPU));
  ScopeGuard restore = [&] { setExecuteMode(old_mode); };
  checkFilteredGroupsInSpatialJoin();
}

TEST_F(JoinNormalizationTest, FilteredGroupsInSpatialJoinOnGpu) {
  const auto old_mode = getExecuteMode();
  if (!setExecuteMode(TExecuteMode::GPU)) {
    GTEST_SKIP() << "GPU not available";
  }
  ScopeGuard restore =
      [&, whole = g_allow_cpu_retry, step = g_allow_query_step_cpu_retry] {
        g_allow_cpu_retry = whole;
        g_allow_query_step_cpu_retry = step;
        setExecuteMode(old_mode);
      };
  g_allow_cpu_retry = false;
  g_allow_query_step_cpu_retry = false;
  checkFilteredGroupsInSpatialJoin();
}

TEST_F(JoinNormalizationTest, FilteredDerivedTableIsFlattenedIntoJoin) {
  for (const bool rewrites : {false, true}) {
    SCOPED_TRACE(rewrites);
    setRewrites(rewrites);
    const auto plan = explainPlan(
        "SELECT d.z, SUM(f.x) FROM (SELECT id, x FROM join_norm_fact WHERE y > 1) f "
        "JOIN join_norm_dim d ON f.id = d.id GROUP BY d.z;");
    EXPECT_NE(plan.find("RelLeftDeepInnerJoin"), std::string::npos) << plan;
    // Only the optimized plan folds the derived table into the join.
    EXPECT_NE(plan.find("RexOperator(GT"), std::string::npos) << plan;
    size_t compounds = 0;
    for (size_t pos = plan.find("RelCompound"); pos != std::string::npos;
         pos = plan.find("RelCompound", pos + 1)) {
      ++compounds;
    }
    EXPECT_EQ(compounds, rewrites ? size_t(1) : size_t(2)) << plan;
  }
}

TEST_F(JoinNormalizationTest, AggregateOverFilteredDerivedTables) {
  for (const bool rewrites : {false, true}) {
    SCOPED_TRACE(rewrites);
    setRewrites(rewrites);
    sqlAndCompareResult(
        "SELECT d.z, SUM(f.x) FROM (SELECT id, x FROM join_norm_fact WHERE y > 1) f "
        "JOIN join_norm_dim d ON f.id = d.id GROUP BY d.z ORDER BY 1;",
        {{i(200), i(20)}, {i(300), i(30)}, {i(301), i(30)}, {i(500), i(50)}});
    sqlAndCompareResult(
        "SELECT f.g, COUNT(*) FROM (SELECT id, g FROM join_norm_fact WHERE y > 1) f "
        "JOIN join_norm_dim d ON f.id = d.id GROUP BY f.g ORDER BY 1;",
        {{"p", i(2)}, {"q", i(1)}, {"r", i(1)}});
    sqlAndCompareResult(
        "SELECT f.g, SUM(d.z) FROM join_norm_fact f "
        "JOIN (SELECT id, z FROM join_norm_dim WHERE z > 100) d ON f.id = d.id "
        "WHERE f.x < 45 GROUP BY f.g ORDER BY 1;",
        {{"p", i(601)}, {"q", i(200)}});
    sqlAndCompareResult(
        "SELECT f.id, COUNT(d.z), COUNT(*) FROM join_norm_fact f LEFT JOIN "
        "join_norm_dim d ON f.id = d.id WHERE d.z IS NULL OR f.x >= 30 "
        "GROUP BY f.id ORDER BY 1;",
        {{i(3), i(2), i(2)}, {i(4), i(0), i(1)}, {i(5), i(1), i(1)}});
  }
}

TEST_F(JoinNormalizationTest, SharedDictionaryGrowthPreservesMembershipAndNulls) {
  sql("CREATE TABLE norm_owner (s TEXT ENCODING DICT(32));");
  ScopeGuard drop_owner = [&] { sql("DROP TABLE norm_owner;"); };
  sql("CREATE TABLE norm_probe (s TEXT, "
      "SHARED DICTIONARY (s) REFERENCES norm_owner(s));");
  ScopeGuard drop_probe = [&] { sql("DROP TABLE norm_probe;"); };
  sql("INSERT INTO norm_probe VALUES ('a'),('other'),(NULL);");
  sql("INSERT INTO norm_owner VALUES ('only-in-owner');");
  for (const int phase : {0, 1}) {
    if (phase) {
      sql("INSERT INTO norm_owner VALUES ('new-owner-value'),('new-match');");
      sql("INSERT INTO norm_probe VALUES ('new-match');");
    }
    for (const bool rewrites : {false, true}) {
      setRewrites(rewrites);
      const std::string groups = " FROM (SELECT s FROM norm_probe GROUP BY s) p WHERE ";
      const std::string pred = "s IN ('a','b','c','new-match')";
      sqlAndCompareResult("SELECT COUNT(*)" + groups + pred, {{i(1 + phase)}});
      sqlAndCompareResult("SELECT COUNT(*)" + groups + "NOT (" + pred + ")", {{i(1)}});
      sqlAndCompareResult("SELECT COUNT(*)" + groups + "(" + pred + ") IS NULL",
                          {{i(1)}});
    }
  }
}

TEST_F(JoinNormalizationTest, MultipleExistsSubqueries) {
  for (const bool rewrites : {false, true}) {
    SCOPED_TRACE(rewrites);
    setRewrites(rewrites);
    sqlAndCompareResult(
        "SELECT f.id FROM join_norm_fact f WHERE "
        "EXISTS (SELECT 1 FROM join_norm_dim d WHERE d.id = f.id AND d.z > 250) AND "
        "EXISTS (SELECT 1 FROM join_norm_dim d2 WHERE d2.id = f.id AND d2.z < 400) "
        "ORDER BY 1;",
        {{i(3)}});
    sqlAndCompareResult(
        "SELECT f.id FROM join_norm_fact f WHERE "
        "EXISTS (SELECT 1 FROM join_norm_dim d WHERE d.id = f.id AND d.z > 150) AND "
        "NOT EXISTS (SELECT 1 FROM join_norm_dim d2 WHERE d2.id = f.id AND d2.z > 400) "
        "ORDER BY 1;",
        {{i(2)}, {i(3)}});
  }
}

TEST_F(JoinNormalizationTest, AggregateReadsBothDerivedInputs) {
  for (const bool rewrites : {false, true}) {
    SCOPED_TRACE(rewrites);
    setRewrites(rewrites);
    sqlAndCompareResult(
        "SELECT SUM(f.x), SUM(d.z) FROM "
        "(SELECT x FROM join_norm_fact WHERE y > 1) f, "
        "(SELECT z FROM join_norm_dim WHERE z > 300) d;",
        {{i(200), i(2403)}});
  }
}

TEST_F(JoinNormalizationTest, NestedJoinAndDuplicateProjectedColumns) {
  for (const bool rewrites : {false, true}) {
    SCOPED_TRACE(rewrites);
    setRewrites(rewrites);
    sqlAndCompareResult(
        "SELECT s.id, f.x FROM "
        "(SELECT a.id, b.z FROM join_norm_fact a LEFT JOIN join_norm_dim b "
        " ON a.id = b.id WHERE b.z IS NULL) s JOIN join_norm_fact f ON s.id=f.id;",
        {{i(4), i(40)}});
    sqlAndCompareResult(
        "SELECT SUM(s.a), SUM(s.b), SUM(d.z) FROM "
        "(SELECT id, x AS a, x AS b FROM join_norm_fact WHERE y > 1) s "
        "JOIN join_norm_dim d ON s.id=d.id;",
        {{i(130), i(130), i(1301)}});
  }
}

TEST_F(JoinNormalizationTest, AverageRetainsMixedWidthDerivedColumnOrdinals) {
  sql("CREATE TABLE norm_avg_l (x INT NOT NULL, w TINYINT, y INT, z SMALLINT);");
  ScopeGuard drop_l = [&] { sql("DROP TABLE norm_avg_l;"); };
  sql("CREATE TABLE norm_avg_r (x INT NOT NULL, y INT, xx SMALLINT, s TEXT);");
  ScopeGuard drop_r = [&] { sql("DROP TABLE norm_avg_r;"); };
  sql("INSERT INTO norm_avg_l VALUES (7,-8,42,101), (8,-7,43,-78), (7,-7,43,102);");
  sql("INSERT INTO norm_avg_r VALUES (7,43,7,'foo'), (-9,72,-9,'bars'), "
      "(5,50,11,'baz');");
  for (const bool rewrites : {false, true}) {
    SCOPED_TRACE(rewrites);
    setRewrites(rewrites);
    sqlAndCompareResult(
        "SELECT AVG(r.v1), AVG(s.v2) FROM (SELECT y v1 FROM norm_avg_l WHERE x > 0) r, "
        "(SELECT xx v2 FROM norm_avg_r WHERE xx > 0) s;",
        {{128.0 / 3.0, 9.0}});
  }
}

TEST_F(JoinNormalizationTest, CleanupHashesOnlyForDetachedColumnSources) {
  struct CountingScan : RelScan {
    using RelScan::RelScan;
    mutable size_t hashes{0};
    size_t toHashImpl(RelRexNodeHashCache&) const override {
      ++hashes;
      return 42;
    }
  };
  auto& catalog = getCatalog();
  for (const bool rewrites : {false, true}) {
    setRewrites(rewrites);
    for (const bool detached : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "rewrites=" << rewrites << ", detached=" << detached);
      const std::vector<std::string> fields{"v"};
      auto scan = std::make_shared<CountingScan>(
          catalog.getMetadataForTable("join_norm_dim", false), fields, catalog);
      const auto make_source = [&] {
        std::vector<std::unique_ptr<const RexScalar>> exprs;
        exprs.emplace_back(
            std::make_unique<RexLiteral>(true, kBOOLEAN, kBOOLEAN, 0, 0, 0, 0));
        return std::make_shared<RelProject>(exprs, fields, scan);
      };
      auto live = make_source();
      auto other = make_source();
      auto ref = std::make_unique<RexInput>(detached ? other.get() : live.get(), 0);
      const auto* column = ref.get();
      std::unique_ptr<const RexScalar> predicate = std::move(ref);
      auto root = std::make_shared<RelFilter>(predicate, live);
      std::vector<std::shared_ptr<RelAlgNode>> nodes{scan, other, live, root};
      other.reset();
      eliminate_identical_copy(nodes);
      EXPECT_EQ(detached, scan->hashes != 0);
      EXPECT_EQ(live.get(), column->getSourceNode());
    }
  }
}

TEST_F(JoinNormalizationTest, DetachedColumnCannotBindToASiblingBranch) {
  auto& catalog = getCatalog();
  const std::vector<std::string> fields{"id"};
  auto scan = std::make_shared<RelScan>(
      catalog.getMetadataForTable("join_norm_dim", false), fields, catalog);
  auto make_project = [&] {
    std::vector<std::unique_ptr<const RexScalar>> exprs;
    exprs.emplace_back(std::make_unique<RexInput>(scan.get(), 0));
    return std::make_shared<RelProject>(exprs, fields, scan);
  };
  auto detached = make_project();
  auto sibling = make_project();
  auto ref = std::make_unique<RexInput>(detached.get(), 0);
  const auto* column = ref.get();
  std::vector<std::unique_ptr<const RexScalar>> exprs;
  exprs.emplace_back(std::move(ref));
  auto consumer = std::make_shared<RelProject>(exprs, fields, scan);
  std::unique_ptr<const RexScalar> yes =
      std::make_unique<RexLiteral>(true, kBOOLEAN, kBOOLEAN, 0, 0, 0, 0);
  auto join = std::make_shared<RelJoin>(consumer, sibling, yes, JoinType::INNER);
  rebind_dangling_rex_inputs_to_reachable_nodes(
      {scan, detached, consumer, sibling, join});
  EXPECT_EQ(detached.get(), column->getSourceNode());
}

TEST_F(JoinNormalizationTest, ForeignKeyRemovalRebindsTheNextJoinOrKeepsBothUnionInputs) {
  sql("CREATE TABLE norm_parent (id INT NOT NULL, v INT, PRIMARY KEY (id));");
  ScopeGuard drop_parent = [&] { sql("DROP TABLE norm_parent;"); };
  sql("CREATE TABLE norm_child (id INT, fk INT NOT NULL, "
      "FOREIGN KEY (fk) REFERENCES norm_parent(id));");
  ScopeGuard drop_child = [&] { sql("DROP TABLE norm_child;"); };
  ScopeGuard restore = [old = g_trust_unenforced_table_constraints] {
    g_trust_unenforced_table_constraints = old;
  };
  g_trust_unenforced_table_constraints = true;
  auto& cat = getCatalog();
  auto scan = [&](const char* name, std::vector<std::string> fields) {
    return std::make_shared<RelScan>(cat.getMetadataForTable(name, false), fields, cat);
  };
  auto eq = [](auto left,
               unsigned li,
               auto right,
               unsigned ri) -> std::unique_ptr<const RexScalar> {
    std::vector<std::unique_ptr<const RexScalar>> xs;
    xs.emplace_back(std::make_unique<RexInput>(left.get(), li));
    xs.emplace_back(std::make_unique<RexInput>(right.get(), ri));
    return std::make_unique<RexOperator>(kEQ, xs, SQLTypeInfo(kBOOLEAN, true));
  };
  for (const bool shared_union : {false, true}) {
    auto child = scan("norm_child", {"id", "fk"});
    auto parent = scan("norm_parent", {"id", "v"});
    auto payload = scan("join_norm_dim", {"id", "z"});
    auto pred = eq(child, 1, parent, 0);
    auto fk = std::make_shared<RelJoin>(child, parent, pred, JoinType::INNER);
    std::shared_ptr<RelAlgNode> consumer;
    if (shared_union) {
      consumer = std::make_shared<RelLogicalUnion>(RelAlgInputs{fk, fk}, true);
    } else {
      auto key = eq(fk, 0, payload, 0);
      consumer = std::make_shared<RelJoin>(fk, payload, key, JoinType::INNER);
    }
    std::vector<std::unique_ptr<const RexScalar>> xs;
    xs.emplace_back(std::make_unique<RexInput>(consumer.get(), shared_union ? 0 : 5));
    auto root = std::make_shared<RelProject>(xs, std::vector<std::string>{"v"}, consumer);
    std::vector<std::shared_ptr<RelAlgNode>> nodes{
        child, parent, payload, fk, consumer, root};
    eliminate_lossless_fk_joins(nodes);
    if (shared_union) {
      EXPECT_EQ(fk.get(), consumer->getInput(0));
      EXPECT_EQ(fk.get(), consumer->getInput(1));
    } else {
      EXPECT_EQ(child.get(), consumer->getInput(0));
      const auto* cond = dynamic_cast<const RexOperator*>(
          static_cast<const RelJoin*>(consumer.get())->getCondition());
      ASSERT_NE(nullptr, cond);
      const auto* ref = dynamic_cast<const RexInput*>(cond->getOperand(0));
      ASSERT_NE(nullptr, ref);
      EXPECT_EQ(child.get(), ref->getSourceNode());
      const auto* result = dynamic_cast<const RexInput*>(root->getProjectAt(0));
      ASSERT_NE(nullptr, result);
      EXPECT_EQ(consumer.get(), result->getSourceNode());
      EXPECT_EQ(3u, result->getIndex());
    }
  }
}

TEST_F(JoinNormalizationTest, FilterPreservesColumnOrderAcrossChainedProjects) {
  auto& catalog = getCatalog();
  auto scan =
      std::make_shared<RelScan>(catalog.getMetadataForTable("join_norm_dim", false),
                                std::vector<std::string>{"id", "z", "h"},
                                catalog);
  const auto project = [](const std::shared_ptr<RelAlgNode>& input,
                          std::initializer_list<size_t> indices,
                          const std::vector<std::string>& fields) {
    std::vector<std::unique_ptr<const RexScalar>> exprs;
    for (auto index : indices) {
      exprs.emplace_back(std::make_unique<RexInput>(input.get(), index));
    }
    return std::make_shared<RelProject>(exprs, fields, input);
  };
  const std::vector<std::string> order{"h", "id", "z"};
  const auto filter_not_null = [](const std::shared_ptr<RelAlgNode>& input, size_t col) {
    std::vector<std::unique_ptr<const RexScalar>> args;
    args.emplace_back(std::make_unique<RexInput>(input.get(), col));
    std::unique_ptr<const RexScalar> condition =
        std::make_unique<RexOperator>(kISNOTNULL, args, SQLTypeInfo(kBOOLEAN, true));
    return std::make_shared<RelFilter>(condition, input);
  };
  const auto check_filter =
      [](const RelFilter* filter, const RelAlgNode* source, size_t col) {
        ASSERT_EQ(source, filter->getInput(0));
        const auto* op = dynamic_cast<const RexOperator*>(filter->getCondition());
        ASSERT_NE(nullptr, op);
        const auto* ref = dynamic_cast<const RexInput*>(op->getOperand(0));
        ASSERT_NE(nullptr, ref);
        EXPECT_EQ(source, ref->getSourceNode());
        EXPECT_EQ(col, ref->getIndex());
      };
  for (int copies : {0, 1, 2}) {
    SCOPED_TRACE(copies);
    std::vector<std::shared_ptr<RelAlgNode>> nodes{scan, project(scan, {2, 0, 1}, order)};
    for (int i = 0; i < copies; ++i) {
      nodes.push_back(project(nodes.back(), {0, 1, 2}, order));
    }
    auto filter = filter_not_null(nodes.back(), 2);
    auto result = project(filter, {1, 0}, {"id", "h"});
    nodes.push_back(filter);
    nodes.push_back(result);

    eliminate_identical_copy(nodes);

    check_filter(filter.get(), scan.get(), 1);
    for (size_t i = 0; i < 2; ++i) {
      const auto* ref = dynamic_cast<const RexInput*>(result->getProjectAt(i));
      ASSERT_NE(nullptr, ref);
      EXPECT_EQ(filter.get(), ref->getSourceNode());
      EXPECT_EQ(i == 0 ? 0u : 2u, ref->getIndex());
    }
  }

  // A filter between projects passes the permutation on to the copy.
  for (bool sort : {false, true}) {
    SCOPED_TRACE(sort);
    auto reorder = project(scan, {2, 0, 1}, order);
    auto first = filter_not_null(reorder, 0);
    auto copy = project(first, {0, 1, 2}, order);
    std::vector<std::shared_ptr<RelAlgNode>> nodes{scan, reorder, first, copy};
    if (sort) {
      std::vector<SortField> keys{
          {0, SortDirection::Ascending, NullSortedPosition::Last}};
      auto sorted = std::make_shared<RelSort>(keys, std::nullopt, 0, copy);
      nodes.push_back(sorted);
      eliminate_identical_copy(nodes);
      EXPECT_EQ(copy.get(), sorted->getInput(0));
      const auto* h = dynamic_cast<const RexInput*>(copy->getProjectAt(0));
      ASSERT_NE(nullptr, h);
      EXPECT_EQ(2u, h->getIndex());
    } else {
      auto second = filter_not_null(copy, 2);
      auto result = project(second, {1}, {"id"});
      nodes.push_back(second);
      nodes.push_back(result);
      eliminate_identical_copy(nodes);
      check_filter(second.get(), first.get(), 1);
      const auto* id = dynamic_cast<const RexInput*>(result->getProjectAt(0));
      ASSERT_NE(nullptr, id);
      EXPECT_EQ(0u, id->getIndex());
    }
    check_filter(first.get(), scan.get(), 2);
  }

  // GROUP BY uses the leading column; keep a project to put h there.
  auto reorder = project(scan, {2, 0, 1}, order);
  auto copy = project(reorder, {0, 1, 2}, order);
  std::vector<std::unique_ptr<const RexAgg>> aggs;
  auto group =
      std::make_shared<RelAggregate>(1, aggs, std::vector<std::string>{"h"}, copy);
  std::vector<std::shared_ptr<RelAlgNode>> nodes{scan, reorder, copy, group};
  eliminate_identical_copy(nodes);
  const auto* input = dynamic_cast<const RelProject*>(group->getInput(0));
  ASSERT_NE(nullptr, input);
  const auto* h = dynamic_cast<const RexInput*>(input->getProjectAt(0));
  ASSERT_NE(nullptr, h);
  EXPECT_EQ(scan.get(), h->getSourceNode());
  EXPECT_EQ(2u, h->getIndex());
}

TEST_F(JoinNormalizationTest, FilteredReorderedColumnsReturnTheirOwnValues) {
  for (bool rewrites : {false, true}) {
    SCOPED_TRACE(rewrites);
    setRewrites(rewrites);
    sqlAndCompareResult(
        "SELECT id, h FROM (SELECT * FROM (SELECT h, id, z FROM join_norm_dim) d) c "
        "WHERE z IN (100, 301, 500) ORDER BY id;",
        {{i(1), "u"}, {i(3), "v"}, {i(5), "w"}});
  }
}

TEST_F(JoinNormalizationTest, EmptyProjectionKeepsOnlyRightCardinalityInput) {
  auto& catalog = getCatalog();
  const std::vector<std::string> fields{"id", "z"};
  auto scan = std::make_shared<RelScan>(
      catalog.getMetadataForTable("join_norm_dim", false), fields, catalog);
  std::vector<std::unique_ptr<const RexScalar>> empty;
  const std::vector<std::string> no_fields;
  auto left = std::make_shared<RelProject>(empty, no_fields, scan);
  std::vector<std::unique_ptr<const RexScalar>> columns;
  columns.emplace_back(std::make_unique<RexInput>(scan.get(), 0));
  columns.emplace_back(std::make_unique<RexInput>(scan.get(), 1));
  auto right = std::make_shared<RelProject>(columns, fields, scan);
  std::vector<std::unique_ptr<const RexScalar>> args;
  args.emplace_back(std::make_unique<RexInput>(right.get(), 1));
  std::unique_ptr<const RexScalar> predicate =
      std::make_unique<RexOperator>(kISNOTNULL, args, SQLTypeInfo(kBOOLEAN, true));
  auto filter = std::make_shared<RelFilter>(predicate, right);
  std::unique_ptr<const RexScalar> never =
      std::make_unique<RexLiteral>(false, kBOOLEAN, kBOOLEAN, 0, 0, 0, 0);
  auto join = std::make_shared<RelJoin>(left, filter, never, JoinType::INNER);
  auto root = std::make_shared<RelProject>(empty, no_fields, join);
  std::vector<std::shared_ptr<RelAlgNode>> nodes{scan, left, right, filter, join, root};

  eliminate_dead_columns(nodes);
  ASSERT_EQ(size_t(1), right->size());
  EXPECT_EQ("z", right->getFieldName(0));
  auto op = dynamic_cast<const RexOperator*>(filter->getCondition());
  ASSERT_NE(nullptr, op);
  auto ref = dynamic_cast<const RexInput*>(op->getOperand(0));
  ASSERT_NE(nullptr, ref);
  EXPECT_EQ(right.get(), ref->getSourceNode());
  EXPECT_EQ(0u, ref->getIndex());
}

TEST_F(JoinNormalizationTest, OnlyTrueJoinAcceptsTheFilterAboveIt) {
  auto& catalog = getCatalog();
  const std::vector<std::string> fields{"id"};
  auto scan = std::make_shared<RelScan>(
      catalog.getMetadataForTable("join_norm_dim", false), fields, catalog);
  for (bool cross : {false, true}) {
    SCOPED_TRACE(cross);
    std::unique_ptr<const RexScalar> literal =
        std::make_unique<RexLiteral>(cross, kBOOLEAN, kBOOLEAN, 0, 0, 0, 0);
    auto join = std::make_shared<RelJoin>(scan, scan, literal, JoinType::INNER);
    std::vector<std::unique_ptr<const RexScalar>> args;
    args.emplace_back(std::make_unique<RexInput>(join.get(), 0));
    args.emplace_back(std::make_unique<RexInput>(join.get(), 1));
    std::unique_ptr<const RexScalar> predicate =
        std::make_unique<RexOperator>(kEQ, args, SQLTypeInfo(kBOOLEAN, true));
    auto filter = std::make_shared<RelFilter>(predicate, join);
    const auto equality = filter->getCondition();
    std::vector<std::shared_ptr<RelAlgNode>> nodes{scan, join, filter};
    hoist_filter_cond_to_cross_join(nodes);
    EXPECT_EQ(equality, cross ? join->getCondition() : filter->getCondition());
    auto constant = dynamic_cast<const RexLiteral*>(cross ? filter->getCondition()
                                                          : join->getCondition());
    ASSERT_NE(nullptr, constant);
    EXPECT_EQ(cross, constant->getVal<bool>());
  }
}

TEST_F(JoinNormalizationTest, HiddenMembershipColumnsDoNotShiftTheNextJoin) {
  auto& catalog = getCatalog();
  const std::vector<std::string> fields{"id", "z"};
  auto scan = [&] {
    return std::make_shared<RelScan>(
        catalog.getMetadataForTable("join_norm_dim", false), fields, catalog);
  };
  for (auto type : {JoinType::SEMI, JoinType::ANTI}) {
    auto base = scan(), membership = scan(), payload = scan();
    std::vector<std::unique_ptr<const RexScalar>> cols;
    cols.emplace_back(std::make_unique<RexInput>(base.get(), 0));
    cols.emplace_back(std::make_unique<RexInput>(base.get(), 1));
    auto probe = std::make_shared<RelProject>(cols, fields, base);
    std::vector<std::unique_ptr<const RexScalar>> keys;
    keys.emplace_back(std::make_unique<RexInput>(probe.get(), 1));
    keys.emplace_back(std::make_unique<RexInput>(membership.get(), 0));
    std::unique_ptr<const RexScalar> match =
        std::make_unique<RexOperator>(kEQ, keys, SQLTypeInfo(kBOOLEAN, true));
    auto exists = std::make_shared<RelJoin>(probe, membership, match, type);
    std::unique_ptr<const RexScalar> cross =
        std::make_unique<RexLiteral>(true, kBOOLEAN, kBOOLEAN, 0, 0, 0, 0);
    auto join = std::make_shared<RelJoin>(exists, payload, cross, JoinType::INNER);
    {
      std::vector<std::shared_ptr<const RelJoin>> originals{join, exists};
      RelLeftDeepInnerJoin fused(nullptr, {probe, membership, payload}, originals, true);
      // Ordinal 2 in the visible result is payload[0], not membership[0].
      RexInput projected(join.get(), 2);
      rebind_inputs_from_left_deep_join(&projected, &fused);
      EXPECT_EQ(payload.get(), projected.getSourceNode());
      EXPECT_EQ(0u, projected.getIndex());
      rebind_inputs_from_left_deep_join(fused.getInnerCondition(), &fused);
      const auto* eq = dynamic_cast<const RexOperator*>(fused.getInnerCondition());
      ASSERT_TRUE(eq && eq->getOperator() == kEQ);
      const auto* rhs = dynamic_cast<const RexInput*>(eq->getOperand(1));
      ASSERT_NE(nullptr, rhs);
      EXPECT_EQ(membership.get(), rhs->getSourceNode());
      EXPECT_EQ(0u, rhs->getIndex());
    }
    std::vector<std::unique_ptr<const RexScalar>> outputs;
    outputs.emplace_back(std::make_unique<RexInput>(join.get(), 1));
    outputs.emplace_back(std::make_unique<RexInput>(join.get(), 3));
    auto root = std::make_shared<RelProject>(outputs, fields, join);
    std::vector<std::shared_ptr<RelAlgNode>> nodes{
        base, probe, membership, exists, payload, join, root};
    eliminate_dead_columns(nodes);
    ASSERT_EQ(1u, probe->size());
    EXPECT_EQ("z", probe->getFieldName(0));
    ASSERT_EQ(1u, exists->size());
    for (size_t i = 0; i < root->size(); ++i) {
      auto input = dynamic_cast<const RexInput*>(root->getProjectAt(i));
      ASSERT_NE(nullptr, input);
      EXPECT_EQ(join.get(), input->getSourceNode());
      EXPECT_EQ(i == 0 ? 0u : 2u, input->getIndex());
    }
  }
}

TEST_F(JoinNormalizationTest, LeftDeepPredicatesAreMovedOnlyFromExclusiveInputs) {
  auto& catalog = getCatalog();
  const std::vector<std::string> fields{"id"};
  auto scan = [&](const char* name) {
    return std::make_shared<RelScan>(
        catalog.getMetadataForTable(name, false), fields, catalog);
  };
  for (bool rewrites : {false, true}) {
    setRewrites(rewrites);
    for (bool shared : {false, true}) {
      SCOPED_TRACE(::testing::Message() << rewrites << ", " << shared);
      auto left = scan("join_norm_fact"), right = scan("join_norm_dim");
      std::vector<std::unique_ptr<const RexScalar>> args;
      args.emplace_back(std::make_unique<RexInput>(left.get(), 0));
      args.emplace_back(std::make_unique<RexInput>(right.get(), 0));
      std::unique_ptr<const RexScalar> equality =
          std::make_unique<RexOperator>(kEQ, args, SQLTypeInfo(kBOOLEAN, true));
      auto join = std::make_shared<RelJoin>(left, right, equality, JoinType::INNER);
      const auto original = join->getCondition();
      std::vector<std::shared_ptr<RelAlgNode>> nodes{left, right, join};
      const size_t branches = shared ? 2 : 1;
      for (size_t i = 0; i < branches; ++i) {
        std::vector<std::unique_ptr<const RexScalar>> inputs;
        inputs.emplace_back(std::make_unique<RexInput>(join.get(), i));
        std::unique_ptr<const RexScalar> predicate = std::make_unique<RexOperator>(
            kISNOTNULL, inputs, SQLTypeInfo(kBOOLEAN, true));
        nodes.emplace_back(std::make_shared<RelFilter>(predicate, join));
      }
      std::unordered_map<const RelAlgNode*,
                         std::unordered_map<unsigned, RegisteredQueryHint>>
          hints;
      create_left_deep_join(nodes, hints);
      size_t joined = 0;
      for (const auto& node : nodes) {
        if (auto tree = dynamic_cast<const RelLeftDeepInnerJoin*>(node.get())) {
          ++joined;
          const auto both = dynamic_cast<const RexOperator*>(tree->getInnerCondition());
          ASSERT_NE(nullptr, both);
          ASSERT_EQ(kAND, both->getOperator());
          ASSERT_EQ(2u, both->size());
          auto eq = dynamic_cast<const RexOperator*>(both->getOperand(0));
          ASSERT_NE(nullptr, eq);
          EXPECT_EQ(kEQ, eq->getOperator());
          EXPECT_EQ(!shared && !rewrites, eq == original);
        }
      }
      EXPECT_EQ(branches, joined);
      EXPECT_EQ(shared || rewrites, join->getCondition() == original);
    }
  }
}

TEST_F(JoinNormalizationTest, UnusedColumnsPreserveCardinality) {
  for (const bool rewrites : {false, true}) {
    SCOPED_TRACE(rewrites);
    setRewrites(rewrites);
    sqlAndCompareResult(
        "SELECT COUNT(*) FROM (SELECT 1 FROM join_norm_fact f LEFT JOIN join_norm_dim d "
        "ON f.id = d.id) s;",
        {{i(6)}});
    sqlAndCompareResult(
        "SELECT COUNT(*) FROM join_norm_fact f LEFT JOIN join_norm_dim d ON FALSE "
        "WHERE f.x > 0;",
        {{i(5)}});
    sqlAndCompareResult(
        "SELECT d.z FROM join_norm_fact f JOIN "
        "(SELECT d.id, d.z FROM join_norm_dim d LEFT JOIN join_norm_fact f ON d.id = "
        "f.id) "
        "d "
        "ON f.id = d.id ORDER BY 1;",
        {{i(100)}, {i(200)}, {i(300)}, {i(301)}, {i(500)}});
  }
}

TEST_F(JoinNormalizationTest, FilteredComputedJoinKeys) {
  sql("CREATE TABLE norm_keys AS SELECT CAST(generate_series AS INT) AS k "
      "FROM TABLE(generate_series(1, 1024));");
  ScopeGuard cleanup = [&] { sql("DROP TABLE norm_keys;"); };
  for (const bool rewrites : {false, true}) {
    SCOPED_TRACE(rewrites);
    setRewrites(rewrites);
    sqlAndCompareResult(
        "SELECT COUNT(*) FROM (SELECT k + 1 key1 FROM norm_keys WHERE k > 0) a "
        "JOIN (SELECT k - 1 key2 FROM norm_keys WHERE k > 0) b ON a.key1 = b.key2;",
        {{i(1022)}});
  }
}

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
