/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include "ImportExport/Importer.h"
#include "QueryEngine/ArrowResultSet.h"
#include "QueryEngine/Descriptors/RelAlgExecutionDescriptor.h"
#include "QueryEngine/Execute.h"
#include "QueryEngine/FromTableReordering.h"
#include "QueryRunner/QueryRunner.h"
#include "Shared/Compressor.h"
#include "Shared/DbObjectKeys.h"
#include "Shared/scope.h"
#include "SqliteConnector/SqliteConnector.h"
#include "TestHelpers.h"

TEST(Ordering, ResidentProbeBuildKeys) {
  std::vector<InputTableInfo> inputs(3);
  inputs[0].table_key = {1, 10};
  inputs[1].table_key = {1, 20};
  inputs[2].table_key = {0, -3};
  const auto col = [&](int i) {
    return std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{inputs[i].table_key, 1}, i);
  };
  const auto a = col(0), b = col(1), temp = col(2);
  const auto ab = std::make_shared<Analyzer::BinOper>(kBOOLEAN, kEQ, kONE, a, b);
  const auto ta = std::make_shared<Analyzer::BinOper>(kBOOLEAN, kEQ, kONE, temp, a);
  JoinQualsPerNestingLevel levels{{{ab}, JoinType::INNER}, {{ta}, JoinType::INNER}};
  const std::vector<size_t> order{0, 2, 1};
  const auto keys = resident_probe_build_keys(order, levels, inputs);
  ASSERT_EQ(keys.size(), 2u);
  EXPECT_EQ(keys[0], a.get());
  EXPECT_EQ(keys[1], b.get());
  EXPECT_TRUE(resident_probe_build_keys({1, 2, 0}, levels, inputs).empty());
  EXPECT_TRUE(resident_probe_build_keys({0, 1, 2}, levels, inputs).empty());
  EXPECT_TRUE(resident_probe_build_keys({0, 2, 0}, levels, inputs).empty());
  levels[1].type = JoinType::LEFT;
  EXPECT_TRUE(resident_probe_build_keys(order, levels, inputs).empty());
  levels[1].type = JoinType::INNER;
  auto& qual = levels[1].quals.front();
  qual = std::make_shared<Analyzer::BinOper>(kBOOLEAN, kNE, kONE, temp, a);
  EXPECT_TRUE(resident_probe_build_keys(order, levels, inputs).empty());
  qual = std::make_shared<Analyzer::BinOper>(kBOOLEAN, kEQ, kANY, temp, a);
  EXPECT_TRUE(resident_probe_build_keys(order, levels, inputs).empty());
  const auto wide = std::make_shared<Analyzer::ColumnVar>(
      SQLTypeInfo{kBIGINT, true}, a->getColumnKey(), 0);
  qual = std::make_shared<Analyzer::BinOper>(kBOOLEAN, kEQ, kONE, temp, wide);
  EXPECT_TRUE(resident_probe_build_keys(order, levels, inputs).empty());
  const auto var = std::make_shared<Analyzer::Var>(
      a->get_type_info(), a->getColumnKey(), 0, Analyzer::Var::kOUTPUT, 1);
  qual = std::make_shared<Analyzer::BinOper>(kBOOLEAN, kEQ, kONE, temp, var);
  EXPECT_TRUE(resident_probe_build_keys(order, levels, inputs).empty());
  qual = ta;
  inputs[0].table_key = inputs[1].table_key;
  EXPECT_TRUE(resident_probe_build_keys(order, levels, inputs).empty());
  inputs[0].table_key = {1, 30};
  EXPECT_TRUE(resident_probe_build_keys(order, levels, inputs).empty());
  inputs[0].table_key = {1, 10};
  auto hinted = levels;
  hinted[0].query_hint.registerHint(QueryHint::kCpuMode);
  EXPECT_TRUE(resident_probe_build_keys(order, hinted, inputs).empty());
  levels[1].quals.push_back(ab);
  EXPECT_TRUE(resident_probe_build_keys(order, levels, inputs).empty());
}

TEST(Ordering, ResidentProbeCost) {
  // Three 800-byte builds tie a single 2400-byte physical build.
  // Per GPU: 400 probe, 800 projection, 800 hash, 3200 input and scratch.
  ResidentProbeCost cost{50, 8, 16, {{100, 16, -50, 49}}};
  const auto fits = [&](size_t devices = 4,
                        size_t allocation = 800,
                        size_t available = 20800,
                        size_t item = 800,
                        size_t cache = 800) {
    return resident_probe_fits(cost, devices, allocation, available, item, cache);
  };
  EXPECT_TRUE(fits());
  EXPECT_FALSE(fits(3));
  EXPECT_FALSE(fits(2));
  EXPECT_FALSE(fits(4, 799));
  cost.projection_width = 24;
  EXPECT_FALSE(fits(4, 1199, 22400));
  EXPECT_TRUE(fits(4, 1200, 22400));
  cost.projection_width = 16;
  cost.rows = 101;
  EXPECT_FALSE(fits(4, 4096, 65536));
  cost.rows = 50;
  EXPECT_FALSE(fits(4, 800, 20799));
  EXPECT_FALSE(fits(4, 800, std::numeric_limits<size_t>::max()));
  EXPECT_FALSE(fits(4, 800, 20800, 799));
  cost.builds.push_back({10, 4, 0, 9});
  EXPECT_FALSE(fits(4, 800, 21440, 800, 879));
  EXPECT_FALSE(fits(4, 800, 21439, 800, 880));
  EXPECT_TRUE(fits(4, 800, 21440, 800, 880));
  cost.builds.pop_back();
  ++cost.builds.front().key_max;
  EXPECT_FALSE(fits());
  cost.builds.front().key_min = std::numeric_limits<int64_t>::min();
  cost.builds.front().key_max = std::numeric_limits<int64_t>::max();
  EXPECT_FALSE(fits());
  cost = {};
  EXPECT_FALSE(fits());
  // A wide dimension fits in memory but costs more than the broadcast.
  cost = {40, 8, 16, {{100, 60, 1, 100}}};
  EXPECT_FALSE(fits(4, 800, 60000));
}

TEST(Ordering, Basic) {
  // Basic test of inner join ordering. Equal table sizes.
  {
    auto a1 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{0, 0, 0}, 0);
    auto a2 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{1, 1, 1}, 1);
    auto op = std::make_shared<Analyzer::BinOper>(kINT, kGT, kONE, a1, a2);

    JoinCondition jc{{op}, JoinType::INNER};
    JoinQualsPerNestingLevel nesting_levels;
    nesting_levels.push_back(jc);

    size_t number_of_join_tables{2};
    std::vector<InputTableInfo> viti(number_of_join_tables);

    auto input_permutation = get_node_input_permutation(nesting_levels, viti, nullptr);
    decltype(input_permutation) expected_input_permutation{0, 1};
    ASSERT_EQ(expected_input_permutation, input_permutation);
  }

  // Basic test of inner join ordering. Descending table sizes.
  {
    auto a1 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{0, 0, 0}, 0);
    auto a2 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{1, 1, 1}, 1);
    auto op = std::make_shared<Analyzer::BinOper>(kINT, kGT, kONE, a1, a2);

    JoinCondition jc{{op}, JoinType::INNER};
    JoinQualsPerNestingLevel nesting_levels;
    nesting_levels.push_back(jc);

    size_t number_of_join_tables{2};
    std::vector<InputTableInfo> viti(number_of_join_tables);
    viti[0].info.setPhysicalNumTuples(2);
    viti[1].info.setPhysicalNumTuples(1);

    auto input_permutation = get_node_input_permutation(nesting_levels, viti, nullptr);
    decltype(input_permutation) expected_input_permutation{0, 1};
    ASSERT_EQ(expected_input_permutation, input_permutation);
  }

  // Basic test of inner join ordering. Ascending table sizes.
  {
    auto a1 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{0, 0, 0}, 0);
    auto a2 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{1, 1, 1}, 1);
    auto op = std::make_shared<Analyzer::BinOper>(kINT, kGT, kONE, a1, a2);

    JoinCondition jc{{op}, JoinType::INNER};
    JoinQualsPerNestingLevel nesting_levels;
    nesting_levels.push_back(jc);

    size_t number_of_join_tables{2};
    std::vector<InputTableInfo> viti(number_of_join_tables);
    viti[0].info.setPhysicalNumTuples(1);
    viti[1].info.setPhysicalNumTuples(2);

    auto input_permutation = get_node_input_permutation(nesting_levels, viti, nullptr);
    decltype(input_permutation) expected_input_permutation{1, 0};
    ASSERT_EQ(expected_input_permutation, input_permutation);
  }

  // Basic test of left join ordering. Equal table sizes.
  {
    auto a1 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{0, 0, 0}, 0);
    auto a2 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{1, 1, 1}, 1);
    auto op = std::make_shared<Analyzer::BinOper>(kINT, kGT, kONE, a1, a2);

    JoinCondition jc{{op}, JoinType::LEFT};
    JoinQualsPerNestingLevel nesting_levels;
    nesting_levels.push_back(jc);

    size_t number_of_join_tables{2};
    std::vector<InputTableInfo> viti(number_of_join_tables);

    auto input_permutation = get_node_input_permutation(nesting_levels, viti, nullptr);
    decltype(input_permutation) expected_input_permutation{0, 1};
    ASSERT_EQ(expected_input_permutation, input_permutation);
  }

  // Basic test of left join ordering. Descending table sizes.
  {
    auto a1 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{0, 0, 0}, 0);
    auto a2 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{1, 1, 1}, 1);
    auto op = std::make_shared<Analyzer::BinOper>(kINT, kGT, kONE, a1, a2);

    JoinCondition jc{{op}, JoinType::LEFT};
    JoinQualsPerNestingLevel nesting_levels;
    nesting_levels.push_back(jc);

    size_t number_of_join_tables{2};
    std::vector<InputTableInfo> viti(number_of_join_tables);
    viti[0].info.setPhysicalNumTuples(2);
    viti[1].info.setPhysicalNumTuples(1);

    auto input_permutation = get_node_input_permutation(nesting_levels, viti, nullptr);
    decltype(input_permutation) expected_input_permutation{0, 1};
    ASSERT_EQ(expected_input_permutation, input_permutation);
  }

  // Basic test of left join ordering. Ascending table sizes.
  {
    auto a1 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{0, 0, 0}, 0);
    auto a2 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{1, 1, 1}, 1);
    auto op = std::make_shared<Analyzer::BinOper>(kINT, kGT, kONE, a1, a2);

    JoinCondition jc{{op}, JoinType::LEFT};
    JoinQualsPerNestingLevel nesting_levels;
    nesting_levels.push_back(jc);

    size_t number_of_join_tables{2};
    std::vector<InputTableInfo> viti(number_of_join_tables);
    viti[0].info.setPhysicalNumTuples(1);
    viti[1].info.setPhysicalNumTuples(2);

    auto input_permutation = get_node_input_permutation(nesting_levels, viti, nullptr);
    decltype(input_permutation) expected_input_permutation{0, 1};
    ASSERT_EQ(expected_input_permutation, input_permutation);
  }

  // Basic test of inner geojoin ordering. Equal table sizes.
  {
    auto a1 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kMULTIPOLYGON, true}, shared::ColumnKey{1, 1, 1}, 1);
    auto a2 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kPOINT, true}, shared::ColumnKey{0, 0, 0}, 0);
    std::vector<std::shared_ptr<Analyzer::Expr>> geoargs = {a1, a2};
    auto op = std::make_shared<Analyzer::FunctionOper>(
        SQLTypeInfo{kBOOLEAN, true}, "ST_Contains_MultiPolygon_Point", geoargs);

    JoinCondition jc{{op}, JoinType::INNER};
    JoinQualsPerNestingLevel nesting_levels;
    nesting_levels.push_back(jc);

    size_t number_of_join_tables{2};
    std::vector<InputTableInfo> viti(number_of_join_tables);

    auto input_permutation = get_node_input_permutation(nesting_levels, viti, nullptr);
    decltype(input_permutation) expected_input_permutation{0, 1};
    ASSERT_EQ(expected_input_permutation, input_permutation);
  }

  // Basic test of inner geojoin ordering. Descending table sizes.
  {
    auto a1 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kMULTIPOLYGON, true}, shared::ColumnKey{1, 1, 1}, 1);
    auto a2 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kPOINT, true}, shared::ColumnKey{0, 0, 0}, 0);
    std::vector<std::shared_ptr<Analyzer::Expr>> geoargs = {a1, a2};
    auto op = std::make_shared<Analyzer::FunctionOper>(
        SQLTypeInfo{kBOOLEAN, true}, "ST_Contains_MultiPolygon_Point", geoargs);

    JoinCondition jc{{op}, JoinType::INNER};
    JoinQualsPerNestingLevel nesting_levels;
    nesting_levels.push_back(jc);

    size_t number_of_join_tables{2};
    std::vector<InputTableInfo> viti(number_of_join_tables);
    viti[0].info.setPhysicalNumTuples(2);
    viti[1].info.setPhysicalNumTuples(1);

    auto input_permutation = get_node_input_permutation(nesting_levels, viti, nullptr);
    decltype(input_permutation) expected_input_permutation{0, 1};
    ASSERT_EQ(expected_input_permutation, input_permutation);
  }

  // Basic test of inner geojoin ordering. Ascending table sizes.
  {
    auto a1 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kMULTIPOLYGON, true}, shared::ColumnKey{1, 1, 1}, 1);
    auto a2 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kPOINT, true}, shared::ColumnKey{0, 0, 0}, 0);
    std::vector<std::shared_ptr<Analyzer::Expr>> geoargs = {a1, a2};
    auto op = std::make_shared<Analyzer::FunctionOper>(
        SQLTypeInfo{kBOOLEAN, true}, "ST_Contains_MultiPolygon_Point", geoargs);

    JoinCondition jc{{op}, JoinType::INNER};
    JoinQualsPerNestingLevel nesting_levels;
    nesting_levels.push_back(jc);

    size_t number_of_join_tables{2};
    std::vector<InputTableInfo> viti(number_of_join_tables);
    viti[0].info.setPhysicalNumTuples(1);
    viti[1].info.setPhysicalNumTuples(2);

    auto input_permutation = get_node_input_permutation(nesting_levels, viti, nullptr);
    // now we can reorder tables for geo join by their cardinality
    decltype(input_permutation) expected_input_permutation{1, 0};
    ASSERT_EQ(expected_input_permutation, input_permutation);
  }
}

TEST(Ordering, Triple) {
  // Triple test of inner join ordering. Equal table sizes.
  {
    auto a1 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{0, 0, 0}, 0);
    auto a2 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{1, 1, 1}, 1);
    auto a3 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{2, 2, 2}, 2);
    auto op1 = std::make_shared<Analyzer::BinOper>(kINT, kEQ, kONE, a1, a2);
    auto op2 = std::make_shared<Analyzer::BinOper>(kINT, kEQ, kONE, a2, a3);

    JoinCondition jc1{{op1}, JoinType::INNER};
    JoinCondition jc2{{op2}, JoinType::INNER};
    JoinQualsPerNestingLevel nesting_levels;
    nesting_levels.push_back(jc1);
    nesting_levels.push_back(jc2);

    size_t number_of_join_tables{3};
    std::vector<InputTableInfo> viti(number_of_join_tables);

    auto input_permutation = get_node_input_permutation(nesting_levels, viti, nullptr);
    decltype(input_permutation) expected_input_permutation{0, 1, 2};
    ASSERT_EQ(expected_input_permutation, input_permutation);
  }

  // Triple test of inner join ordering. Descending table sizes.
  {
    auto a1 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{0, 0, 0}, 0);
    auto a2 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{1, 1, 1}, 1);
    auto a3 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{2, 2, 2}, 2);
    auto op1 = std::make_shared<Analyzer::BinOper>(kINT, kEQ, kONE, a1, a2);
    auto op2 = std::make_shared<Analyzer::BinOper>(kINT, kEQ, kONE, a2, a3);

    JoinCondition jc1{{op1}, JoinType::INNER};
    JoinCondition jc2{{op2}, JoinType::INNER};
    JoinQualsPerNestingLevel nesting_levels;
    nesting_levels.push_back(jc1);
    nesting_levels.push_back(jc2);

    size_t number_of_join_tables{3};
    std::vector<InputTableInfo> viti(number_of_join_tables);
    viti[0].info.setPhysicalNumTuples(3);
    viti[1].info.setPhysicalNumTuples(2);
    viti[2].info.setPhysicalNumTuples(1);

    auto input_permutation = get_node_input_permutation(nesting_levels, viti, nullptr);
    decltype(input_permutation) expected_input_permutation{0, 1, 2};
    ASSERT_EQ(expected_input_permutation, input_permutation);
  }

  // Triple test of inner join ordering. Ascending table sizes.
  {
    auto a1 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{0, 0, 0}, 0);
    auto a2 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{1, 1, 1}, 1);
    auto a3 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{2, 2, 2}, 2);
    auto op1 = std::make_shared<Analyzer::BinOper>(kINT, kEQ, kONE, a1, a2);
    auto op2 = std::make_shared<Analyzer::BinOper>(kINT, kEQ, kONE, a2, a3);

    JoinCondition jc1{{op1}, JoinType::INNER};
    JoinCondition jc2{{op2}, JoinType::INNER};
    JoinQualsPerNestingLevel nesting_levels;
    nesting_levels.push_back(jc1);
    nesting_levels.push_back(jc2);

    size_t number_of_join_tables{3};
    std::vector<InputTableInfo> viti(number_of_join_tables);
    viti[0].info.setPhysicalNumTuples(1);
    viti[1].info.setPhysicalNumTuples(2);
    viti[2].info.setPhysicalNumTuples(3);

    auto input_permutation = get_node_input_permutation(nesting_levels, viti, nullptr);
    decltype(input_permutation) expected_input_permutation{2, 1, 0};
    ASSERT_EQ(expected_input_permutation, input_permutation);
  }

  // Triple test of left join ordering. Equal table sizes.
  {
    auto a1 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{0, 0, 0}, 0);
    auto a2 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{1, 1, 1}, 1);
    auto a3 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{2, 2, 2}, 2);
    auto op1 = std::make_shared<Analyzer::BinOper>(kINT, kEQ, kONE, a1, a2);
    auto op2 = std::make_shared<Analyzer::BinOper>(kINT, kEQ, kONE, a2, a3);

    JoinCondition jc1{{op1}, JoinType::LEFT};
    JoinCondition jc2{{op2}, JoinType::LEFT};
    JoinQualsPerNestingLevel nesting_levels;
    nesting_levels.push_back(jc1);
    nesting_levels.push_back(jc2);

    size_t number_of_join_tables{3};
    std::vector<InputTableInfo> viti(number_of_join_tables);

    auto input_permutation = get_node_input_permutation(nesting_levels, viti, nullptr);
    decltype(input_permutation) expected_input_permutation{0, 1, 2};
    ASSERT_EQ(expected_input_permutation, input_permutation);
  }

  // Triple test of left join ordering. Descending table sizes.
  {
    auto a1 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{0, 0, 0}, 0);
    auto a2 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{1, 1, 1}, 1);
    auto a3 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{2, 2, 2}, 2);
    auto op1 = std::make_shared<Analyzer::BinOper>(kINT, kEQ, kONE, a1, a2);
    auto op2 = std::make_shared<Analyzer::BinOper>(kINT, kEQ, kONE, a2, a3);

    JoinCondition jc1{{op1}, JoinType::LEFT};
    JoinCondition jc2{{op2}, JoinType::LEFT};
    JoinQualsPerNestingLevel nesting_levels;
    nesting_levels.push_back(jc1);
    nesting_levels.push_back(jc2);

    size_t number_of_join_tables{3};
    std::vector<InputTableInfo> viti(number_of_join_tables);
    viti[0].info.setPhysicalNumTuples(3);
    viti[1].info.setPhysicalNumTuples(2);
    viti[2].info.setPhysicalNumTuples(1);

    auto input_permutation = get_node_input_permutation(nesting_levels, viti, nullptr);
    decltype(input_permutation) expected_input_permutation{0, 1, 2};
    ASSERT_EQ(expected_input_permutation, input_permutation);
  }

  // Triple test of left join ordering. Ascending table sizes.
  {
    auto a1 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{0, 0, 0}, 0);
    auto a2 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{1, 1, 1}, 1);
    auto a3 = std::make_shared<Analyzer::ColumnVar>(
        SQLTypeInfo{kINT, true}, shared::ColumnKey{2, 2, 2}, 2);
    auto op1 = std::make_shared<Analyzer::BinOper>(kINT, kEQ, kONE, a1, a2);
    auto op2 = std::make_shared<Analyzer::BinOper>(kINT, kEQ, kONE, a2, a3);

    JoinCondition jc1{{op1}, JoinType::LEFT};
    JoinCondition jc2{{op2}, JoinType::LEFT};
    JoinQualsPerNestingLevel nesting_levels;
    nesting_levels.push_back(jc1);
    nesting_levels.push_back(jc2);

    size_t number_of_join_tables{3};
    std::vector<InputTableInfo> viti(number_of_join_tables);
    viti[0].info.setPhysicalNumTuples(1);
    viti[1].info.setPhysicalNumTuples(2);
    viti[2].info.setPhysicalNumTuples(3);

    auto input_permutation = get_node_input_permutation(nesting_levels, viti, nullptr);
    decltype(input_permutation) expected_input_permutation{0, 1, 2};
    ASSERT_EQ(expected_input_permutation, input_permutation);
  }
}

int main(int argc, char** argv) {
  TestHelpers::init_logger_stderr_only(argc, argv);
  testing::InitGoogleTest(&argc, argv);

  int err{0};
  try {
    err = RUN_ALL_TESTS();
  } catch (const std::exception& e) {
    LOG(ERROR) << e.what();
  }
  return err;
}
