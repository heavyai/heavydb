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

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace shared {

struct Vec2 {
  double x{0.0};
  double y{0.0};
};

enum class GridShape {
  lattice_aligned,
  lattice_oriented,
  degraded_lattice,
  point_cloud,
};

struct GridDescriptor {
  GridShape shape{GridShape::point_cloud};
  Vec2 basis_b1;
  Vec2 basis_b2;
  double orientation_deg{0.0};
  double spacing_min{0.0};
  double spacing_max{0.0};
  double coverage{0.0};
  double lattice_score{0.0};
  double stacking_factor{1.0};
  std::size_t total_rows{0};
  std::size_t unique_positions{0};
  std::size_t sample_size{0};
  // Persistence metadata (not computed by detectGrid; filled in by the catalog
  // integration layer before serialization).
  std::string x_column;
  std::string y_column;
  std::string time_column;
  int32_t table_epoch{-1};
  int64_t detected_at_epoch_s{0};
  uint32_t version{1};
};

struct GridDetectionOptions {
  std::size_t max_sample{50000};
  std::size_t neighbor_count{12};
  double lattice_tolerance{0.05};
  double lattice_threshold{0.90};
  double degraded_threshold{0.50};
};

GridDescriptor detectGrid(const std::vector<double>& xs,
                          const std::vector<double>& ys,
                          const GridDetectionOptions& options = {});

const char* toString(GridShape shape);

// Entry type tag used inside the mapd_tables.key_metainfo JSON array. Other
// entry types in that array ("SHARD KEY", "SHARED DICTIONARY") are preserved
// by upsertGridMetainfoEntry.
inline constexpr char kGridMetainfoEntryType[] = "RASTER GRID";

// Serialize `descriptor` into key_metainfo, preserving all non-grid entries
// already present in the JSON array.
std::string upsertGridMetainfoEntry(const std::string& key_metainfo,
                                    const GridDescriptor& descriptor);

// Parse the RASTER GRID entry out of key_metainfo, if present.
std::optional<GridDescriptor> parseGridMetainfoEntry(const std::string& key_metainfo);

}  // namespace shared
