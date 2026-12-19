/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "Catalog/Catalog.h"
#include "QueryEngine/Execute.h"
#include "QueryEngine/TableOptimizer.h"
#include "QueryRunner/QueryRunner.h"
#include "Shared/scope.h"
#include "TestHelpers.h"

#include <algorithm>
#include <cstring>

using QR = QueryRunner::QueryRunner;
extern bool g_use_query_resultset_cache;
extern float g_vacuum_min_selectivity;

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

  bool fullyDeleted(const Fragmenter_Namespace::FragmentInfo& fragment) {
    return QR::get()->getExecutor()->isFragmentFullyDeleted({key.db_id, key.table_id, 0},
                                                            fragment);
  }

  const bool saved = g_enable_extended_fragment_skipping;
  const Ids all{0, 1, 2};
  shared::TableKey key;
  Fragments fragments;
};

TEST_F(FragmentSkippingTest, DeleteBoundsComeFromCandidateFragment) {
  const auto catalog = QR::get()->getCatalog();
  const auto td = catalog->getMetadataForTable(key.table_id);
  const auto deleted = catalog->getDeletedColumn(td);
  ASSERT_NE(nullptr, deleted);
  ASSERT_EQ(nullptr, catalog->getDeletedColumnIfRowsDeleted(td));

  // Change only the candidate's private copy. A table-wide lookup would see
  // no deletes and ignore the supplied bounds.
  auto candidate = fragments.front();
  const auto id = deleted->columnId;
  auto metadata = candidate.getChunkMetadataMapPhysicalCopy();
  auto& stats = metadata.at(id)->chunkStats;
  stats.min.tinyintval = stats.max.tinyintval = 1;
  candidate.setChunkMetadataMap(metadata);
  EXPECT_TRUE(fullyDeleted(candidate));
  EXPECT_FALSE(fullyDeleted(fragments.front()));

  const auto wrong_type =
      std::make_shared<ChunkMetadata>(SQLTypeInfo(kINT), 2 * sizeof(int32_t), 2);
  wrong_type->chunkStats.min.intval = wrong_type->chunkStats.max.intval = 1;
  metadata.at(id) = wrong_type;
  candidate.setChunkMetadataMap(metadata);
  EXPECT_FALSE(fullyDeleted(candidate));
  metadata.erase(id);
  candidate.setChunkMetadataMap(metadata);
  EXPECT_FALSE(fullyDeleted(candidate));
}

TEST_F(FragmentSkippingTest, PruneOnlyFullyDeletedFragments) {
  ScopeGuard restore = [saved = g_vacuum_min_selectivity] {
    g_vacuum_min_selectivity = saved;
  };
  g_vacuum_min_selectivity = 1.1f;
  auto* qr = QR::get();
  qr->runSQL("DELETE FROM prune_bounds WHERE id <= 0;", cpu);
  const auto catalog = qr->getCatalog();
  const auto td = catalog->getMetadataForTable(key.table_id);
  TableOptimizer optimizer(td, qr->getExecutor().get(), *catalog);
  optimizer.recomputeMetadata();
  const auto current = td->fragmenter->getFragmentsForQuery().fragments;
  ASSERT_EQ(3u, current.size());
  for (bool enabled : {false, true}) {
    SCOPED_TRACE(enabled);
    g_enable_extended_fragment_skipping = enabled;
    EXPECT_TRUE(fullyDeleted(current[0]));
    EXPECT_FALSE(fullyDeleted(current[1]));
    EXPECT_FALSE(fullyDeleted(current[2]));
    EXPECT_EQ((std::vector<int64_t>{1, 3, 4}), ids_for("id >= -3"));
  }
}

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

TEST_F(FragmentSkippingTest, NativeZeroBoundsAndIncompletePruningEvidence) {
  auto* qr = QR::get();
  qr->runDDLStatement("DROP TABLE IF EXISTS prune_evidence;");
  qr->runDDLStatement(
      "CREATE TABLE prune_evidence(k INT NOT NULL, f DOUBLE NOT NULL) "
      "WITH (fragment_size=2);");
  ScopeGuard cleanup = [qr, cache = g_use_query_resultset_cache] {
    g_use_query_resultset_cache = cache;
    qr->runDDLStatement("DROP TABLE prune_evidence;");
  };
  g_use_query_resultset_cache = false;
  qr->runSQL(
      "INSERT INTO prune_evidence VALUES "
      "(0,0.0),(0,0.0),(2,2.0),(3,3.0),(7,7.0),(8,8.0);",
      cpu);
  const auto cat = qr->getCatalog();
  const auto td = cat->getMetadataForTable("prune_evidence");
  ASSERT_TRUE(td && td->fragmenter);
  const shared::TableKey source{cat->getDatabaseId(), td->tableId};
  const auto k = cat->getMetadataForColumn(td->tableId, "k");
  const auto f = cat->getMetadataForColumn(td->tableId, "f");
  ASSERT_TRUE(k && f);
  const auto complete = td->fragmenter->getFragmentsForQuery().fragments;
  ASSERT_EQ(3u, complete.size());
  const auto& zero = complete[0].getChunkMetadataMapPhysical();
  ASSERT_EQ(kINT, zero.at(k->columnId)->sqlType.get_type());
  ASSERT_EQ(0, zero.at(k->columnId)->chunkStats.min.intval);
  ASSERT_EQ(0, zero.at(k->columnId)->chunkStats.max.intval);
  ASSERT_EQ(kDOUBLE, zero.at(f->columnId)->sqlType.get_type());
  ASSERT_EQ(0.0, zero.at(f->columnId)->chunkStats.min.doubleval);
  ASSERT_EQ(0.0, zero.at(f->columnId)->chunkStats.max.doubleval);

  // Only change the evidence supplied to skipFragment, never the catalog or
  // the metadata used to read the actual chunks. Keep the real zero fragment.
  auto incomplete = complete;
  auto absent = complete[1].getChunkMetadataMapPhysicalCopy();
  ASSERT_EQ(1u, absent.erase(k->columnId));
  ASSERT_EQ(1u, absent.erase(f->columnId));
  incomplete[1].setChunkMetadataMap(absent);
  auto mismatched = complete[2].getChunkMetadataMapPhysicalCopy();
  std::swap(mismatched.at(k->columnId), mismatched.at(f->columnId));
  incomplete[2].setChunkMetadataMap(mismatched);

  using Values = std::vector<int64_t>;
  for (const bool enabled : {false, true}) {
    g_enable_extended_fragment_skipping = enabled;
    for (const auto cd : {k, f}) {
      const auto lhs = makeExpr<Analyzer::ColumnVar>(
          cd->columnType, shared::ColumnKey(source, cd->columnId), 0);
      const auto check = [&](const SQLOps op,
                             const char* sql_op,
                             const char* literal,
                             const Ids& known_ids,
                             const Ids& conservative_ids,
                             const Values& expected) {
        SCOPED_TRACE(::testing::Message() << "extended=" << enabled << " "
                                          << cd->columnName << sql_op << literal);
        const auto qual = comparison(lhs, op, cd->columnType, literal);
        EXPECT_EQ(known_ids, retained(source, complete, qual));
        const auto selected = retained(source, incomplete, qual);
        ASSERT_EQ(conservative_ids, selected);
        // Evaluate the predicate as a projection so a second pruning decision
        // using the catalog cannot hide which fragments were actually read.
        auto eo = QR::defaultExecutionOptionsForRunSQL();
        eo.outer_fragment_indices = selected;
        auto rows = qr->runSQL(
            "SELECT k, " + cd->columnName + sql_op + literal + " FROM prune_evidence;",
            CompilationOptions::defaults(cpu),
            eo);
        Values matches;
        size_t visited = 0;
        for (auto row = rows->getNextRow(false, false); !row.empty();
             row = rows->getNextRow(false, false)) {
          ASSERT_EQ(2u, row.size());
          ++visited;
          if (TestHelpers::v<int64_t>(row[1])) {
            matches.push_back(TestHelpers::v<int64_t>(row[0]));
          }
        }
        EXPECT_EQ(2 * selected.size(), visited);
        std::sort(matches.begin(), matches.end());
        EXPECT_EQ(expected, matches);
      };
      check(kEQ, "=", "0", {0}, {0, 1, 2}, {0, 0});
      check(kGT, ">", "0", {1, 2}, {1, 2}, {2, 3, 7, 8});
      check(kEQ, "=", "7", {2}, {1, 2}, {7});
    }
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

TEST_F(FragmentSkippingTest, BoundsMustMatchColumnRepresentation) {
  const shared::TableKey intermediate{0, -1};
  const shared::ColumnKey slot(intermediate, 0);
  const auto stored_id = std::dynamic_pointer_cast<Analyzer::ColumnVar>(column("id"));
  const auto metadata = fragments.front().getChunkMetadataMapPhysicalCopy();
  const auto signed_bounds = metadata.at(stored_id->getColumnKey().column_id);
  ASSERT_EQ(kINT, signed_bounds->sqlType.get_type());
  ASSERT_EQ(-3, signed_bounds->chunkStats.min.intval);
  ASSERT_EQ(-2, signed_bounds->chunkStats.max.intval);
  // A producer may zero-initialize Datum storage before writing its INT
  // member. Do not depend on the padding in the catalog's statistics.
  auto intermediate_bounds = std::make_shared<ChunkMetadata>(*signed_bounds);
  auto& stats = intermediate_bounds->chunkStats;
  std::memset(&stats.min, 0, sizeof(stats.min));
  std::memset(&stats.max, 0, sizeof(stats.max));
  stats.min.intval = signed_bounds->chunkStats.min.intval;
  stats.max.intval = signed_bounds->chunkStats.max.intval;
  Fragments input(1);
  input[0].setPhysicalNumTuples(2);
  input[0].setChunkMetadataMap({{0, intermediate_bounds}});
  g_enable_extended_fragment_skipping = false;
  const auto wide = makeExpr<Analyzer::ColumnVar>(kBIGINT, slot, 0);
  const auto exact = makeExpr<Analyzer::ColumnVar>(signed_bounds->sqlType, slot, 0);
  // A consumer can see a BIGINT slot even though the producer wrote INT
  // statistics. Keep the fragment instead of inspecting the wrong union member.
  for (const auto literal : {"-3", "7"}) {
    SCOPED_TRACE(literal);
    EXPECT_EQ(Ids({0}),
              retained(intermediate, input, comparison(wide, kEQ, kBIGINT, literal)));
  }
  EXPECT_EQ(Ids({0}), retained(intermediate, input, comparison(exact, kEQ, kINT, "-3")));
  EXPECT_TRUE(retained(intermediate, input, comparison(exact, kEQ, kINT, "7")).empty());
  auto fixed = signed_bounds->sqlType;
  fixed.set_compression(kENCODING_FIXED);
  fixed.set_comp_param(16);
  fixed.setStorageSize();
  const auto fixed_slot = makeExpr<Analyzer::ColumnVar>(fixed, slot, 0);
  EXPECT_EQ(Ids({0}),
            retained(intermediate, input, comparison(fixed_slot, kEQ, kINT, "7")));

  auto floats =
      std::make_shared<ChunkMetadata>(SQLTypeInfo(kFLOAT), 2 * sizeof(float), 2);
  floats->fillChunkStats(-3.0f, -2.0f, false);
  input[0].setChunkMetadataMap({{0, floats}});
  const auto double_slot = makeExpr<Analyzer::ColumnVar>(kDOUBLE, slot, 0);
  EXPECT_EQ(Ids({0}),
            retained(intermediate, input, comparison(double_slot, kEQ, kDOUBLE, "7")));
  const auto float_slot = makeExpr<Analyzer::ColumnVar>(kFLOAT, slot, 0);
  EXPECT_TRUE(
      retained(intermediate, input, comparison(float_slot, kEQ, kFLOAT, "7")).empty());

  g_enable_extended_fragment_skipping = true;
  const auto d = std::dynamic_pointer_cast<Analyzer::ColumnVar>(column("d"));
  auto changed_scale = d->get_type_info();
  changed_scale.set_scale(1);
  const auto wrong_scale =
      makeExpr<Analyzer::ColumnVar>(changed_scale, d->getColumnKey(), 0);
  // The first fragment actually contains -2.00. Reading scale 2 bounds
  // against a scale 1 RHS would search for -20 instead of -200.
  EXPECT_EQ(all, retained(key, fragments, comparison(wrong_scale, kEQ, kINT, "-2")));
  EXPECT_EQ(Ids({0}), retained(key, fragments, comparison(d, kEQ, kINT, "-2")));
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
