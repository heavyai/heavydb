/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Copyright 2026 HEAVY.AI, Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "Shared/GridDetection.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <utility>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

using shared::GridShape;
using shared::Vec2;

std::pair<std::vector<double>, std::vector<double>> makeLattice(
    size_t nx,
    size_t ny,
    Vec2 b1,
    Vec2 b2,
    Vec2 origin = {0.0, 0.0},
    double keep_probability = 1.0,
    std::mt19937* rng = nullptr) {
  std::vector<double> xs;
  std::vector<double> ys;
  std::uniform_real_distribution<double> keep(0.0, 1.0);
  for (size_t j = 0; j < ny; ++j) {
    for (size_t i = 0; i < nx; ++i) {
      if (keep_probability < 1.0 && rng && keep(*rng) > keep_probability) {
        continue;
      }
      xs.push_back(origin.x + i * b1.x + j * b2.x);
      ys.push_back(origin.y + i * b1.y + j * b2.y);
    }
  }
  return {xs, ys};
}

void appendCopies(std::vector<double>& xs,
                  std::vector<double>& ys,
                  size_t copies,
                  std::mt19937& rng) {
  const auto original_xs = xs;
  const auto original_ys = ys;
  std::vector<size_t> order(original_xs.size());
  for (size_t i = 0; i < order.size(); ++i) {
    order[i] = i;
  }
  for (size_t copy = 1; copy < copies; ++copy) {
    std::shuffle(order.begin(), order.end(), rng);
    for (const size_t idx : order) {
      xs.push_back(original_xs[idx]);
      ys.push_back(original_ys[idx]);
    }
  }
}

bool vectorNear(Vec2 actual, Vec2 expected, double tolerance) {
  return std::fabs(actual.x - expected.x) <= tolerance &&
         std::fabs(actual.y - expected.y) <= tolerance;
}

TEST(GridDetection, AlignedLattice) {
  auto [xs, ys] = makeLattice(60, 40, {0.01, 0.0}, {0.0, 0.014});
  const auto descriptor = shared::detectGrid(xs, ys);
  EXPECT_EQ(descriptor.shape, GridShape::lattice_aligned);
  EXPECT_TRUE(vectorNear(descriptor.basis_b1, {0.01, 0.0}, 1e-6));
  EXPECT_TRUE(vectorNear(descriptor.basis_b2, {0.0, 0.014}, 1e-6));
  EXPECT_GT(descriptor.coverage, 0.99);
}

TEST(GridDetection, RotatedLattice) {
  const double theta = 27.0 * kPi / 180.0;
  const Vec2 b1{0.01 * std::cos(theta), 0.01 * std::sin(theta)};
  const Vec2 b2{-0.013 * std::sin(theta), 0.013 * std::cos(theta)};
  auto [xs, ys] = makeLattice(55, 45, b1, b2);
  const auto descriptor = shared::detectGrid(xs, ys);
  EXPECT_EQ(descriptor.shape, GridShape::lattice_oriented);
  EXPECT_NEAR(descriptor.orientation_deg, 27.0, 0.2);
  EXPECT_GT(descriptor.coverage, 0.99);
}

TEST(GridDetection, ShearedLattice) {
  // For sheared grids the recovered basis may be an equivalent unimodular
  // basis of the same lattice (e.g. {b2, b1-b2} here) rather than the
  // generating pair; an equivalent basis can tile with lower coverage, which
  // legitimately classifies as degraded_lattice instead of lattice_oriented.
  // Both shapes are accepted by the raster-mesh gate at score >= 0.80.
  auto [xs, ys] = makeLattice(50, 45, {0.015, 0.0}, {0.006, 0.012});
  const auto descriptor = shared::detectGrid(xs, ys);
  EXPECT_TRUE(descriptor.shape == GridShape::lattice_oriented ||
              descriptor.shape == GridShape::degraded_lattice)
      << shared::toString(descriptor.shape);
  EXPECT_GE(descriptor.lattice_score, 0.8);
  EXPECT_TRUE(vectorNear(descriptor.basis_b1, {0.015, 0.0}, 1e-5) ||
              vectorNear(descriptor.basis_b1, {0.006, 0.012}, 1e-5) ||
              vectorNear(descriptor.basis_b1, {0.009, -0.012}, 1e-5));
  EXPECT_TRUE(vectorNear(descriptor.basis_b2, {0.015, 0.0}, 1e-5) ||
              vectorNear(descriptor.basis_b2, {0.006, 0.012}, 1e-5) ||
              vectorNear(descriptor.basis_b2, {0.009, -0.012}, 1e-5));
}

TEST(GridDetection, RotatedLatticeEqualBasisLengths) {
  // Regression: basis vectors of equal nominal length used to fragment the
  // offset clustering — a length-first sort interleaved the two directions,
  // so consecutive-merge produced tens of thousands of micro-clusters and the
  // lattice classified as point_cloud. Angle-major ordering keeps each
  // direction contiguous.
  const double theta = 30.0 * kPi / 180.0;
  const double c = 0.004;
  const Vec2 b1{c * std::cos(theta), c * std::sin(theta)};
  const Vec2 b2{-c * std::sin(theta), c * std::cos(theta)};
  auto [xs, ys] = makeLattice(160, 120, b1, b2);
  std::mt19937 rng(11);
  std::uniform_real_distribution<double> jitter(-1e-9, 1e-9);
  for (size_t i = 0; i < xs.size(); ++i) {
    xs[i] += jitter(rng);
    ys[i] += jitter(rng);
  }
  const auto descriptor = shared::detectGrid(xs, ys);
  EXPECT_EQ(descriptor.shape, GridShape::lattice_oriented);
  // Equal-length basis vectors make the two axes interchangeable: the
  // detector may report either 30deg or the 90deg-rotated axis (-60deg).
  const double delta30 = std::abs(descriptor.orientation_deg - 30.0);
  const double delta60 = std::abs(descriptor.orientation_deg + 60.0);
  EXPECT_TRUE(delta30 < 1.0 || delta60 < 1.0)
      << "orientation_deg=" << descriptor.orientation_deg;
  EXPECT_GT(descriptor.lattice_score, 0.8);
}

TEST(GridDetection, RotatedLatticeLargeScale) {
  // Exercises the spatial-hash neighbor path at a size where the x-sorted
  // sweep degenerates to O(n^2) on rotated lattices (thousands of points per
  // near-identical x). Must still classify and recover the basis.
  const double theta = 27.0 * kPi / 180.0;
  const Vec2 b1{0.0037 * std::cos(theta), 0.0037 * std::sin(theta)};
  const Vec2 b2{-0.0041 * std::sin(theta), 0.0041 * std::cos(theta)};
  auto [xs, ys] = makeLattice(220, 210, b1, b2, {-80.8, 25.8});
  const auto descriptor = shared::detectGrid(xs, ys);
  EXPECT_EQ(descriptor.shape, GridShape::lattice_oriented);
  EXPECT_GT(descriptor.coverage, 0.99);
  EXPECT_NEAR(descriptor.orientation_deg, 27.0, 0.2);
}

TEST(GridDetection, RandomPointCloud) {
  std::mt19937 rng(42);
  std::uniform_real_distribution<double> xdist(-80.0, -79.0);
  std::uniform_real_distribution<double> ydist(25.0, 26.0);
  std::vector<double> xs(5000);
  std::vector<double> ys(5000);
  for (size_t i = 0; i < xs.size(); ++i) {
    xs[i] = xdist(rng);
    ys[i] = ydist(rng);
  }
  const auto descriptor = shared::detectGrid(xs, ys);
  EXPECT_EQ(descriptor.shape, GridShape::point_cloud);
  EXPECT_LT(descriptor.lattice_score, 0.5);
}

TEST(GridDetection, TimeStackedLattice) {
  auto [xs, ys] = makeLattice(35, 30, {0.01, 0.0}, {0.0, 0.01});
  std::mt19937 rng(7);
  appendCopies(xs, ys, 67, rng);
  const auto descriptor = shared::detectGrid(xs, ys);
  EXPECT_EQ(descriptor.shape, GridShape::lattice_aligned);
  EXPECT_NEAR(descriptor.stacking_factor, 67.0, 1e-9);
  EXPECT_EQ(descriptor.unique_positions, 1050);
}

TEST(GridDetection, MaskedLattice) {
  std::mt19937 rng(19);
  auto [xs, ys] = makeLattice(
      60, 50, {0.01, 0.0}, {0.0, 0.012}, {0.0, 0.0}, 0.58, &rng);
  const auto descriptor = shared::detectGrid(xs, ys);
  EXPECT_EQ(descriptor.shape, GridShape::degraded_lattice);
  EXPECT_GT(descriptor.coverage, 0.45);
  EXPECT_LT(descriptor.coverage, 0.75);
}

TEST(GridDetection, AnisotropicLattice) {
  auto [xs, ys] = makeLattice(80, 30, {0.004, 0.0}, {0.0, 0.02});
  const auto descriptor = shared::detectGrid(xs, ys);
  EXPECT_EQ(descriptor.shape, GridShape::lattice_aligned);
  EXPECT_NEAR(descriptor.spacing_min, 0.004, 1e-6);
  EXPECT_NEAR(descriptor.spacing_max, 0.02, 1e-6);
}

TEST(GridDetection, SparseDuplicateRows) {
  auto [xs, ys] = makeLattice(20, 20, {0.01, 0.0}, {0.0, 0.01});
  const size_t original_size = xs.size();
  for (size_t i = 0; i < original_size; i += 7) {
    xs.push_back(xs[i]);
    ys.push_back(ys[i]);
    xs.push_back(xs[i]);
    ys.push_back(ys[i]);
  }
  const auto descriptor = shared::detectGrid(xs, ys);
  EXPECT_EQ(descriptor.shape, GridShape::lattice_aligned);
  EXPECT_GT(descriptor.stacking_factor, 1.25);
  EXPECT_LT(descriptor.stacking_factor, 1.35);
}

shared::GridDescriptor makeDescriptor() {
  shared::GridDescriptor descriptor;
  descriptor.shape = GridShape::lattice_oriented;
  descriptor.basis_b1 = {1.56e-5, 3.61e-3};
  descriptor.basis_b2 = {3.99e-3, -7.75e-6};
  descriptor.orientation_deg = 89.75;
  descriptor.spacing_min = 3.6e-3;
  descriptor.spacing_max = 4.0e-3;
  descriptor.coverage = 0.974;
  descriptor.lattice_score = 1.0;
  descriptor.stacking_factor = 67.0;
  descriptor.total_rows = 3136806;
  descriptor.unique_positions = 46818;
  descriptor.sample_size = 46818;
  descriptor.x_column = "raster_lon";
  descriptor.y_column = "raster_lat";
  descriptor.time_column = "ts";
  descriptor.table_epoch = 12;
  descriptor.detected_at_epoch_s = 1700000000;
  descriptor.version = 1;
  return descriptor;
}

TEST(GridDetection, MetainfoRoundTrip) {
  const auto descriptor = makeDescriptor();
  const std::string meta = shared::upsertGridMetainfoEntry("[]", descriptor);
  const auto parsed = shared::parseGridMetainfoEntry(meta);
  ASSERT_TRUE(parsed.has_value());
  EXPECT_EQ(parsed->shape, GridShape::lattice_oriented);
  EXPECT_TRUE(vectorNear(parsed->basis_b1, descriptor.basis_b1, 1e-12));
  EXPECT_TRUE(vectorNear(parsed->basis_b2, descriptor.basis_b2, 1e-12));
  EXPECT_NEAR(parsed->orientation_deg, descriptor.orientation_deg, 1e-12);
  EXPECT_NEAR(parsed->coverage, descriptor.coverage, 1e-12);
  EXPECT_NEAR(parsed->lattice_score, descriptor.lattice_score, 1e-12);
  EXPECT_NEAR(parsed->stacking_factor, descriptor.stacking_factor, 1e-12);
  EXPECT_EQ(parsed->total_rows, descriptor.total_rows);
  EXPECT_EQ(parsed->unique_positions, descriptor.unique_positions);
  EXPECT_EQ(parsed->sample_size, descriptor.sample_size);
  EXPECT_EQ(parsed->x_column, "raster_lon");
  EXPECT_EQ(parsed->y_column, "raster_lat");
  EXPECT_EQ(parsed->time_column, "ts");
  EXPECT_EQ(parsed->table_epoch, 12);
  EXPECT_EQ(parsed->detected_at_epoch_s, 1700000000);
  EXPECT_EQ(parsed->version, 1);
}

TEST(GridDetection, MetainfoPreservesOtherEntries) {
  const std::string existing =
      "[{\"type\":\"SHARD KEY\",\"name\":\"x\"},"
      "{\"type\":\"SHARED DICTIONARY\",\"name\":\"d\",\"id\":3}]";
  const std::string meta = shared::upsertGridMetainfoEntry(existing, makeDescriptor());
  EXPECT_NE(meta.find("SHARD KEY"), std::string::npos);
  EXPECT_NE(meta.find("SHARED DICTIONARY"), std::string::npos);
  ASSERT_TRUE(shared::parseGridMetainfoEntry(meta).has_value());

  // A second upsert replaces the grid entry instead of appending another one.
  const std::string twice = shared::upsertGridMetainfoEntry(meta, makeDescriptor());
  const auto first = twice.find("RASTER GRID");
  ASSERT_NE(first, std::string::npos);
  EXPECT_EQ(twice.find("RASTER GRID", first + 1), std::string::npos);
}

TEST(GridDetection, MetainfoParseMissingOrMalformed) {
  EXPECT_FALSE(shared::parseGridMetainfoEntry("").has_value());
  EXPECT_FALSE(shared::parseGridMetainfoEntry("[]").has_value());
  EXPECT_FALSE(shared::parseGridMetainfoEntry("not json").has_value());
  EXPECT_FALSE(shared::parseGridMetainfoEntry("[{\"type\":\"SHARD KEY\",\"name\":\"x\"}]")
                   .has_value());
  // Malformed grid entry (missing basis vectors) parses to nullopt rather than
  // a partially populated descriptor.
  EXPECT_FALSE(
      shared::parseGridMetainfoEntry("[{\"type\":\"RASTER GRID\",\"grid\":{}}]")
          .has_value());
}

}  // namespace

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
