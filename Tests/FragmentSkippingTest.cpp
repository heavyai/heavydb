/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "Catalog/Catalog.h"
#include "QueryEngine/Execute.h"
#include "QueryRunner/QueryRunner.h"
#include "TestHelpers.h"

using QR = QueryRunner::QueryRunner;

namespace {
using Expr = std::shared_ptr<Analyzer::Expr>;
using Fragments = std::vector<Fragmenter_Namespace::FragmentInfo>;
using Ids = std::vector<size_t>;
constexpr auto cpu = ExecutorDeviceType::CPU;

Expr comparison(const Expr& lhs, SQLOps op, SQLTypeInfo type, std::string_view value) {
  const auto datum = StringToDatum(value, type);
  auto rhs = makeExpr<Analyzer::Constant>(type, false, datum);
  return makeExpr<Analyzer::BinOper>(kBOOLEAN, op, kONE, lhs, rhs);
}

std::vector<int64_t> ids_for(const std::string& predicate) {
  auto rows = QR::get()->runSQL(
      "SELECT id FROM prune_bounds WHERE " + predicate + " ORDER BY id;", cpu);
  std::vector<int64_t> ids;
  for (size_t i = 0; i < rows->rowCount(); ++i) {
    ids.push_back(TestHelpers::v<int64_t>(rows->getNextRow(false, false).at(0)));
  }
  return ids;
}
}  // namespace

class FragmentSkippingTest : public ::testing::Test {
 protected:
  void SetUp() override {
    QR::get()->runDDLStatement("DROP TABLE IF EXISTS prune_bounds;");
    QR::get()->runDDLStatement(
        "CREATE TABLE prune_bounds(id INT, d DECIMAL(9,2), payload TEXT ENCODING NONE)"
        " WITH (fragment_size=2);");
    QR::get()->runSQL(
        "INSERT INTO prune_bounds VALUES (-3,-3.50,'a'),(-2,-2.00,'b'),"
        "(0,0.00,'c'),(1,NULL,'d'),(3,2.50,'e'),(4,4.00,'f');",
        cpu);
    const auto catalog = QR::get()->getCatalog();
    const auto td = catalog->getMetadataForTable("prune_bounds");
    ASSERT_NE(nullptr, td);
    key = {catalog->getCurrentDB().dbId, td->tableId};
    fragments = td->fragmenter->getFragmentsForQuery().fragments;
    ASSERT_EQ(size_t(3), fragments.size());
  }

  void TearDown() override {
    g_enable_extended_fragment_skipping = saved;
    QR::get()->runDDLStatement("DROP TABLE prune_bounds;");
  }

  Expr column(const std::string& name) {
    const auto cd = QR::get()->getCatalog()->getMetadataForColumn(key.table_id, name);
    return makeExpr<Analyzer::ColumnVar>(
        cd->columnType, shared::ColumnKey(key, cd->columnId), 0);
  }

  // Observe the same decision used by the outer-fragment dispatcher, independently of
  // whether another execution optimization produces the same SQL answer.
  Ids retained(shared::TableKey source, const Fragments& input, const Expr& predicate) {
    int rte = -1;
    auto qual = predicate->normalize_simple_predicate(rte);
    std::list<Expr> quals;
    if (qual) {
      quals.push_back(qual);
    }
    std::vector<uint64_t> offsets{0};
    for (const auto& f : input) {
      offsets.push_back(offsets.back() + f.getNumTuples());
    }
    Ids ids;
    const auto executor = QR::get()->getExecutor();
    for (size_t i = 0; i < input.size(); ++i) {
      if (!executor
               ->skipFragment(
                   {source.db_id, source.table_id, 0}, input[i], quals, offsets, i)
               .first) {
        ids.push_back(i);
      }
    }
    return ids;
  }

  const bool saved = g_enable_extended_fragment_skipping;
  const Ids all{0, 1, 2};
  shared::TableKey key;
  Fragments fragments;
};

TEST_F(FragmentSkippingTest, SignedDecimalBoundsAndPrecisionCasts) {
  const auto d = column("d");
  const Expr wide =
      makeExpr<Analyzer::UOper>(SQLTypeInfo(kDECIMAL, 14, 2), false, kCAST, d);
  const auto narrow =
      makeExpr<Analyzer::UOper>(SQLTypeInfo(kDECIMAL, 6, 2), false, kCAST, d);
  const auto rescaled =
      makeExpr<Analyzer::UOper>(SQLTypeInfo(kDECIMAL, 14, 3), false, kCAST, d);
  const SQLTypeInfo tenths(kDECIMAL, 9, 1);
  for (bool enabled : {false, true}) {
    SCOPED_TRACE(enabled);
    g_enable_extended_fragment_skipping = enabled;
    int rte = -1;
    EXPECT_EQ(
        enabled,
        bool(comparison(wide, kGT, tenths, "-2.0")->normalize_simple_predicate(rte)));
    for (const auto& lhs : {d, wide}) {
      EXPECT_EQ(enabled ? Ids({1, 2}) : all,
                retained(key, fragments, comparison(lhs, kGT, tenths, "-2.0")));
      EXPECT_EQ(enabled ? Ids({0}) : all,
                retained(key, fragments, comparison(lhs, kEQ, kSMALLINT, "-2")));
    }
    for (const auto& lhs : {narrow, rescaled}) {
      int rte = -1;
      EXPECT_FALSE(comparison(lhs, kGT, tenths, "-2.0")->normalize_simple_predicate(rte));
    }
    // Do not round a higher-scale RHS or compare an overflowed scaled integer.
    EXPECT_EQ(all, retained(key, fragments, comparison(d, kGT, kDOUBLE, "-2.001")));
    EXPECT_EQ(all,
              retained(key, fragments, comparison(d, kGT, {kDECIMAL, 9, 3}, "-2.001")));
    for (auto value : {"9223372036854775807", "-9223372036854775807"}) {
      EXPECT_EQ(all, retained(key, fragments, comparison(d, kEQ, kBIGINT, value)));
    }
    EXPECT_EQ(Ids({2}),
              retained(key, fragments, comparison(column("id"), kGT, kINT, "2")));
  }
}

TEST_F(FragmentSkippingTest, NoBoundsAreNotZeroBounds) {
  const auto id = column("id");
  const auto col_id =
      static_cast<const Analyzer::ColumnVar&>(*id).getColumnKey().column_id;
  auto metadata = fragments.back().getChunkMetadataMapPhysicalCopy();
  ASSERT_EQ(size_t(1), metadata.erase(col_id));
  fragments.back().setChunkMetadataMap(metadata);  // test copy only
  for (bool enabled : {false, true}) {
    g_enable_extended_fragment_skipping = enabled;
    EXPECT_EQ(Ids({2}), retained(key, fragments, comparison(id, kGT, kINT, "2")));
    EXPECT_EQ((std::vector<int64_t>{3, 4}), ids_for("id > 2"));
  }
}

TEST_F(FragmentSkippingTest, IntermediateBounds) {
  const shared::TableKey intermediate{0, -1};
  auto id = makeExpr<Analyzer::ColumnVar>(kINT, shared::ColumnKey(intermediate, 0), 0);
  const auto qual = comparison(id, kGT, kINT, "2");
  for (const auto& projection : {std::string("2 * id"), std::string("2 * id, payload")}) {
    SCOPED_TRACE(projection);
    auto rows = QR::get()->runSQL(
        "SELECT " + projection + " FROM prune_bounds WHERE id < 0;", cpu);
    ASSERT_EQ(size_t(2), rows->rowCount());
    for (bool enabled : {false, true}) {
      g_enable_extended_fragment_skipping = enabled;
      Fragments input(1);
      input[0].resultSet = rows.get();
      input[0].resultSetMutex = std::make_shared<std::mutex>();
      input[0].setPhysicalNumTuples(2);
      EXPECT_EQ((enabled || projection != "2 * id") ? Ids({0}) : Ids{},
                retained(intermediate, input, qual));
    }
  }
  for (bool enabled : {false, true}) {
    g_enable_extended_fragment_skipping = enabled;
    EXPECT_EQ(Ids({0}), retained(intermediate, Fragments(1), qual));
  }
}

TEST_F(FragmentSkippingTest, SqlRows) {
  using Rows = std::vector<int64_t>;
  for (bool enabled : {false, true}) {
    SCOPED_TRACE(enabled);
    g_enable_extended_fragment_skipping = enabled;
    EXPECT_EQ((Rows{0, 3, 4}), ids_for("d > -2"));
    EXPECT_EQ((Rows{-3, -2}), ids_for("d <= -2.00"));
    EXPECT_EQ((Rows{-2}), ids_for("-2.0 = CAST(d AS DECIMAL(14,2))"));
    EXPECT_EQ((Rows{-3}), ids_for("d < -2.001"));
    EXPECT_EQ((Rows{-3, -2}), ids_for("d < -0.01"));
    EXPECT_EQ((Rows{3, 4}), ids_for("d >= 2.50"));
    EXPECT_EQ((Rows{1}), ids_for("d IS NULL"));
    EXPECT_EQ((Rows{3}), ids_for("rowid = 4"));
  }
}

TEST_F(FragmentSkippingTest, SqlReadsFewerFragmentsOnlyWhenEnabled) {
  for (bool enabled : {false, true}) {
    g_enable_extended_fragment_skipping = enabled;
    for (auto predicate : {"d <= -2.00", "CAST(d AS DECIMAL(14,2)) <= -2.00"}) {
      SCOPED_TRACE(::testing::Message() << predicate << " enabled=" << enabled);
      QR::get()->clearCpuMemory();
      EXPECT_EQ((std::vector<int64_t>{-3, -2}), ids_for(predicate));
      const auto stats = QR::get()->getBufferPoolStats(Data_Namespace::CPU_LEVEL, true);
      EXPECT_EQ(enabled ? size_t(1) : size_t(3), stats.num_fragments);
    }
  }
}

int main(int argc, char** argv) {
  TestHelpers::init_logger_stderr_only(argc, argv);
  ::testing::InitGoogleTest(&argc, argv);
  QR::init(BASE_PATH);
  const int status = RUN_ALL_TESTS();
  QR::reset();
  return status;
}
