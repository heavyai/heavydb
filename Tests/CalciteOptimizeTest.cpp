/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "TestHelpers.h"

#include <gtest/gtest.h>
#include <boost/filesystem/operations.hpp>
#include <csignal>
#include <thread>
#include <tuple>

#include <rapidjson/document.h>
#include <rapidjson/stringbuffer.h>
#include <rapidjson/writer.h>

#include "../Catalog/Catalog.h"
#include "../Catalog/DBObject.h"
#include "../DataMgr/DataMgr.h"
#include "../QueryRunner/QueryRunner.h"
#include "ThriftHandler/QueryParsing.h"
#include "ThriftHandler/QueryState.h"
#include "gen-cpp/CalciteServer.h"

using QR = QueryRunner::QueryRunner;

namespace {

std::shared_ptr<Calcite> g_calcite;

inline void run_ddl_statement(const std::string& query) {
  QR::get()->runDDLStatement(query);
}

const std::string TEST_USER{"test_user"};
const std::string TEST_PASS{"test_pass"};
const std::string TEST_DB{"test_db"};

void canonicalize_literals(rapidjson::Value& node) {
  if (node.IsObject()) {
    auto literal_it = node.FindMember("literal");
    if (literal_it != node.MemberEnd() && literal_it->value.IsString()) {
      // Calcite 1.41 adds explicit type metadata to literal JSON. These access
      // policy tests compare plan shape, so normalize that metadata away.
      node.RemoveMember("target_type");
      node.RemoveMember("scale");
      node.RemoveMember("precision");
      node.RemoveMember("type_scale");
      node.RemoveMember("type_precision");
    }
    for (auto itr = node.MemberBegin(); itr != node.MemberEnd(); ++itr) {
      canonicalize_literals(itr->value);
    }
  } else if (node.IsArray()) {
    for (auto& elem : node.GetArray()) {
      canonicalize_literals(elem);
    }
  }
}

std::string normalize_plan_result(const std::string& plan) {
  rapidjson::Document doc;
  doc.Parse(plan.c_str());
  if (doc.HasParseError()) {
    return plan;
  }
  canonicalize_literals(doc);
  rapidjson::StringBuffer buffer;
  rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
  doc.Accept(writer);
  return buffer.GetString();
}

void expect_equivalent_plan(const std::string& lhs, const std::string& rhs) {
  EXPECT_EQ(normalize_plan_result(lhs), normalize_plan_result(rhs));
}

}  // namespace

struct ViewObject : testing::Test {
 protected:
  void SetUp() override {
    run_ddl_statement("DROP VIEW IF EXISTS view_view_table1;");
    run_ddl_statement("DROP VIEW IF EXISTS view_table1;");
    run_ddl_statement("DROP TABLE IF EXISTS table1");
    run_ddl_statement("DROP VIEW IF EXISTS attribute_view");
    run_ddl_statement("DROP VIEW IF EXISTS shape_view");
    run_ddl_statement("DROP TABLE IF EXISTS shape_table");
    run_ddl_statement("DROP TABLE IF EXISTS attribute_table");
    run_ddl_statement("DROP VIEW IF EXISTS attribute_shape_view");
    run_ddl_statement("DROP VIEW IF EXISTS left_join_3tables");

    run_ddl_statement("CREATE TABLE table1(i1 integer, i2 integer);");
    run_ddl_statement("CREATE VIEW view_table1 AS SELECT i1, i2 FROM table1;");
    run_ddl_statement("CREATE VIEW view_view_table1 AS SELECT i1, i2 FROM view_table1;");
    run_ddl_statement("CREATE TABLE shape_table (block_group_id INT)");
    run_ddl_statement(
        "CREATE TABLE attribute_table( block_group_id INT, segment_name TEXT ENCODING "
        "DICT(8), segment_type TEXT ENCODING DICT(8), agg_column TEXT ENCODING DICT(8))");
    run_ddl_statement(
        "CREATE VIEW attribute_view AS select "
        "rowid,block_group_id,segment_name,segment_type,agg_column from attribute_table");
    run_ddl_statement(
        "CREATE VIEW shape_view AS select rowid, block_group_id from shape_table");
    run_ddl_statement(
        R"(CREATE VIEW attribute_shape_view AS SELECT * FROM attribute_table INNER JOIN shape_table ON attribute_table.block_group_id = shape_table.block_group_id;)");
    run_ddl_statement(
        R"(CREATE VIEW left_join_3tables AS SELECT i1 FROM table1 LEFT JOIN attribute_shape_view ON table1.i1 = attribute_shape_view.block_group_id;)");
  }

  void TearDown() override {
    run_ddl_statement("DROP VIEW view_view_table1;");
    run_ddl_statement("DROP VIEW view_table1;");
    run_ddl_statement("DROP TABLE table1");
    run_ddl_statement("DROP VIEW attribute_view");
    run_ddl_statement("DROP VIEW shape_view");
    run_ddl_statement("DROP TABLE shape_table");
    run_ddl_statement("DROP TABLE attribute_table");
    run_ddl_statement("DROP VIEW attribute_shape_view");
    run_ddl_statement("DROP VIEW left_join_3tables");
  }
};

TEST_F(ViewObject, BasicTest) {
  auto session = QR::get()->getSession();
  CHECK(session);

  auto calciteQueryParsingOption =
      g_calcite->getCalciteQueryParsingOption(true, false, false);
  auto calciteOptimizationOption =
      g_calcite->getCalciteOptimizationOption(false, false, {});

  auto qs1 = QR::create_query_state(session, "select i1 from table1");
  TPlanResult tresult =
      query_parsing::process_and_check_access_privileges(g_calcite.get(),
                                                         qs1->createQueryStateProxy(),
                                                         qs1->getQueryStr(),
                                                         calciteQueryParsingOption,
                                                         calciteOptimizationOption);

  auto qs2 = QR::create_query_state(session, "select i1 from view_view_table1");
  TPlanResult vresult =
      query_parsing::process_and_check_access_privileges(g_calcite.get(),
                                                         qs2->createQueryStateProxy(),
                                                         qs2->getQueryStr(),
                                                         calciteQueryParsingOption,
                                                         calciteOptimizationOption);

  EXPECT_EQ(vresult.plan_result, tresult.plan_result);

  calciteOptimizationOption.is_view_optimize = true;
  auto qs3 = QR::create_query_state(session, "select i1 from view_view_table1");
  TPlanResult ovresult =
      query_parsing::process_and_check_access_privileges(g_calcite.get(),
                                                         qs3->createQueryStateProxy(),
                                                         qs3->getQueryStr(),
                                                         calciteQueryParsingOption,
                                                         calciteOptimizationOption);

  EXPECT_EQ(ovresult.plan_result, tresult.plan_result);

  auto qs4 = QR::create_query_state(
      session,
      R"(SELECT shape_table.rowid FROM shape_table, attribute_table WHERE shape_table.block_group_id = attribute_table.block_group_id)");
  TPlanResult tab_result =
      query_parsing::process_and_check_access_privileges(g_calcite.get(),
                                                         qs4->createQueryStateProxy(),
                                                         qs4->getQueryStr(),
                                                         calciteQueryParsingOption,
                                                         calciteOptimizationOption);

  auto qs5 = QR::create_query_state(
      session,
      R"(SELECT shape_view.rowid FROM shape_view, attribute_view WHERE shape_view.block_group_id = attribute_view.block_group_id)");
  TPlanResult view_result =
      query_parsing::process_and_check_access_privileges(g_calcite.get(),
                                                         qs5->createQueryStateProxy(),
                                                         qs5->getQueryStr(),
                                                         calciteQueryParsingOption,
                                                         calciteOptimizationOption);
  EXPECT_EQ(tab_result.plan_result, view_result.plan_result);
}

static size_t countOccurrences(const std::string& haystack, const std::string& needle) {
  size_t count = 0;
  for (size_t pos = 0; (pos = haystack.find(needle, pos)) != std::string::npos;
       pos += needle.size()) {
    ++count;
  }
  return count;
}

TEST_F(ViewObject, UnionFilterConstantPruning) {
  auto session = QR::get()->getSession();
  CHECK(session);

  auto calciteQueryParsingOption =
      g_calcite->getCalciteQueryParsingOption(true, false, false);
  auto calciteOptimizationOption =
      g_calcite->getCalciteOptimizationOption(false, false, {});

  {
    // An equality filter on a column bound to a constant in each union branch
    // prunes the incompatible branch: 'tag=a' drops the 'b' branch, leaving no
    // union in the optimized plan.
    auto qs_union = QR::create_query_state(
        session,
        R"(SELECT tag FROM (SELECT 'a' AS tag, i1 FROM table1 UNION ALL SELECT 'b' AS tag, i1 FROM table1) WHERE tag = 'a')");
    TPlanResult union_result =
        query_parsing::process_and_check_access_privileges(
            g_calcite.get(),
            qs_union->createQueryStateProxy(),
            qs_union->getQueryStr(),
            calciteQueryParsingOption,
            calciteOptimizationOption);

    EXPECT_EQ(std::string::npos, union_result.plan_result.find("LogicalUnion"));

    // The surviving branch keeps the pushed filter on the projected field:
    // Scan -> Project(tag='a', i1) -> Filter(tag = 'a') -> Project(tag).
    // (Post-rule plans are not re-normalized, so shape-equivalence with a
    // hand-written single-branch query does not hold; assert the structure
    // directly instead.)
    const std::string pruned_plan = normalize_plan_result(union_result.plan_result);
    ASSERT_EQ(size_t(1), countOccurrences(pruned_plan, "\"relOp\":\"LogicalFilter\""));
    EXPECT_NE(std::string::npos, pruned_plan.find("\"literal\":\"a\""));
  }

  {
    // A non-equality predicate contributes no constant constraints, so the
    // union is left intact.
    auto qs_neq = QR::create_query_state(
        session,
        R"(SELECT tag FROM (SELECT 'a' AS tag, i1 FROM table1 UNION ALL SELECT 'b' AS tag, i1 FROM table1) WHERE tag <> 'a')");
    TPlanResult neq_result =
        query_parsing::process_and_check_access_privileges(
            g_calcite.get(),
            qs_neq->createQueryStateProxy(),
            qs_neq->getQueryStr(),
            calciteQueryParsingOption,
            calciteOptimizationOption);

    EXPECT_NE(std::string::npos, neq_result.plan_result.find("LogicalUnion"));
  }
}

TEST_F(ViewObject, Joins) {
  auto session = QR::get()->getSession();
  CHECK(session);

  auto calciteQueryParsingOption =
      g_calcite->getCalciteQueryParsingOption(true, false, false);
  auto calciteOptimizationOption =
      g_calcite->getCalciteOptimizationOption(true, false, {});

  {
    auto qs1 = QR::create_query_state(
        session,
        R"(SELECT i1 FROM table1 LEFT JOIN attribute_shape_view ON table1.i1 = attribute_shape_view.block_group_id)");
    TPlanResult tresult =
        query_parsing::process_and_check_access_privileges(g_calcite.get(),
                                                           qs1->createQueryStateProxy(),
                                                           qs1->getQueryStr(),
                                                           calciteQueryParsingOption,
                                                           calciteOptimizationOption);

    auto qs2 = QR::create_query_state(session, "SELECT i1 FROM left_join_3tables");
    TPlanResult vresult =
        query_parsing::process_and_check_access_privileges(g_calcite.get(),
                                                           qs2->createQueryStateProxy(),
                                                           qs2->getQueryStr(),
                                                           calciteQueryParsingOption,
                                                           calciteOptimizationOption);

    EXPECT_EQ(vresult.plan_result, tresult.plan_result);
  }
}

TEST_F(ViewObject, RestrictLegacy) {
  auto session = QR::get()->getSession();
  CHECK(session);

  auto calciteQueryParsingOption =
      g_calcite->getCalciteQueryParsingOption(true, false, false);
  auto calciteOptimizationOption =
      g_calcite->getCalciteOptimizationOption(true, false, {});

  {
    Catalog_Namespace::Catalog const& cat = *session->get_catalog_ptr();

    auto qs1 = QR::create_query_state(
        session,
        R"(SELECT segment_name FROM attribute_table where segment_name = 'ab' or segment_name = 'ac')");
    TPlanResult tresult =
        query_parsing::process_and_check_access_privileges(g_calcite.get(),
                                                           qs1->createQueryStateProxy(),
                                                           qs1->getQueryStr(),
                                                           calciteQueryParsingOption,
                                                           calciteOptimizationOption);

    Catalog_Namespace::SysCatalog::instance().createLegacyPolicyInMemory(
        cat, "segment_name", TEST_USER, {"'ab'", "'ac'"});

    auto qs2 =
        QR::create_query_state(session, "SELECT segment_name FROM attribute_table");
    TPlanResult resResult =
        query_parsing::process_and_check_access_privileges(g_calcite.get(),
                                                           qs2->createQueryStateProxy(),
                                                           qs2->getQueryStr(),
                                                           calciteQueryParsingOption,
                                                           calciteOptimizationOption);

    Catalog_Namespace::SysCatalog::instance().dropLegacyPolicyInMemory(cat, TEST_USER);

    expect_equivalent_plan(tresult.plan_result, resResult.plan_result);

    auto qs3 = QR::create_query_state(session, R"(select i1 from table1 where i1 = 1)");
    TPlanResult riResult =
        query_parsing::process_and_check_access_privileges(g_calcite.get(),
                                                           qs3->createQueryStateProxy(),
                                                           qs3->getQueryStr(),
                                                           calciteQueryParsingOption,
                                                           calciteOptimizationOption);

    Catalog_Namespace::SysCatalog::instance().createLegacyPolicyInMemory(
        cat, "i1", TEST_USER, {"1"});

    auto qs4 = QR::create_query_state(session, "select i1 from table1");
    TPlanResult rrResult =
        query_parsing::process_and_check_access_privileges(g_calcite.get(),
                                                           qs4->createQueryStateProxy(),
                                                           qs4->getQueryStr(),
                                                           calciteQueryParsingOption,
                                                           calciteOptimizationOption);

    Catalog_Namespace::SysCatalog::instance().dropLegacyPolicyInMemory(cat, TEST_USER);

    expect_equivalent_plan(riResult.plan_result, rrResult.plan_result);
  }
}

TEST_F(ViewObject, Restrict) {
  auto session = QR::get()->getSession();
  CHECK(session);

  auto calciteQueryParsingOption =
      g_calcite->getCalciteQueryParsingOption(true, false, false);
  auto calciteOptimizationOption =
      g_calcite->getCalciteOptimizationOption(true, false, {});

  {
    Catalog_Namespace::Catalog const& cat = *session->get_catalog_ptr();

    auto qs1 = QR::create_query_state(
        session,
        R"(SELECT segment_name FROM attribute_table where segment_name = 'ab' or segment_name = 'ac')");
    TPlanResult tresult =
        query_parsing::process_and_check_access_privileges(g_calcite.get(),
                                                           qs1->createQueryStateProxy(),
                                                           qs1->getQueryStr(),
                                                           calciteQueryParsingOption,
                                                           calciteOptimizationOption);

    Catalog_Namespace::SysCatalog::instance().createPolicy(
        cat, {"attribute_table", "segment_name"}, TEST_USER, {"'ab'", "'ac'"});

    auto qs2 =
        QR::create_query_state(session, "SELECT segment_name FROM attribute_table");
    TPlanResult resResult =
        query_parsing::process_and_check_access_privileges(g_calcite.get(),
                                                           qs2->createQueryStateProxy(),
                                                           qs2->getQueryStr(),
                                                           calciteQueryParsingOption,
                                                           calciteOptimizationOption);

    Catalog_Namespace::SysCatalog::instance().dropPolicy(
        cat, {"attribute_table", "segment_name"}, TEST_USER);

    expect_equivalent_plan(tresult.plan_result, resResult.plan_result);

    auto qs3 = QR::create_query_state(session, R"(select i1 from table1 where i1 = 1)");
    TPlanResult riResult =
        query_parsing::process_and_check_access_privileges(g_calcite.get(),
                                                           qs3->createQueryStateProxy(),
                                                           qs3->getQueryStr(),
                                                           calciteQueryParsingOption,
                                                           calciteOptimizationOption);

    Catalog_Namespace::SysCatalog::instance().createPolicy(
        cat, {"table1", "i1"}, TEST_USER, {"1"});

    auto qs4 = QR::create_query_state(session, "select i1 from table1");
    TPlanResult rrResult =
        query_parsing::process_and_check_access_privileges(g_calcite.get(),
                                                           qs4->createQueryStateProxy(),
                                                           qs4->getQueryStr(),
                                                           calciteQueryParsingOption,
                                                           calciteOptimizationOption);

    Catalog_Namespace::SysCatalog::instance().dropPolicy(
        cat, {"table1", "i1"}, TEST_USER);

    expect_equivalent_plan(riResult.plan_result, rrResult.plan_result);
  }
}

int main(int argc, char* argv[]) {
  TestHelpers::init_logger_stderr_only(argc, argv);
  testing::InitGoogleTest(&argc, argv);

  QR::init(BASE_PATH, TEST_USER, TEST_PASS, TEST_DB, "", true, 0, 256 << 20, true, true);
  g_calcite = QR::get()->getCatalog()->getCalciteMgr();

  int err{0};
  try {
    err = RUN_ALL_TESTS();
  } catch (const std::exception& e) {
    LOG(ERROR) << e.what();
  }

  Catalog_Namespace::DBMetadata db_metadata;
  if (Catalog_Namespace::SysCatalog::instance().getMetadataForDB(TEST_DB, db_metadata)) {
    Catalog_Namespace::SysCatalog::instance().dropDatabase(db_metadata);
  }
  Catalog_Namespace::SysCatalog::instance().dropUser(TEST_USER);

  QR::reset();
  return err;
}
