/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <vector>

// Plan-time S2 covering for polygon literals (Phase 4.2 step-4).
//
// A covering rasterizes a polygon literal into three cell classes at one S2
// level, following the Mosaic/SQL-Server tessellation pattern:
//   inside — cell fully contained in the polygon interior (no boundary,
//            no hole vertex). A point landing here is definitively inside:
//            contains/intersects TRUE without running the winding refine.
//   maybe  — cell touches the polygon boundary region. Refine exactly.
//   (absent) — outside every covering cell: disjoint. FALSE verdict.
//
// The classification is EXACT, not approximate — inside/outside verdicts are
// airtight because the inside test requires zero boundary contact against a
// conservative (superset) cell bbox. The only cost of a conservative maybe is
// a redundant exact refine.
//
// Cell ids are produced by the same s2_detail bit-twiddlers the kernels use
// (ExtensionFunctionsS2.hpp), so host-computed ids match device-computed ids
// exactly.

namespace heavydb {

struct S2Covering {
  int32_t level = -1;
  std::vector<int64_t> inside_ids;  // sorted cell ids
  std::vector<int64_t> maybe_ids;   // sorted cell ids
};

// coords: interleaved lon/lat doubles at SRID 4326 (the literal's output-srid
// coordinates, uncompressed — exactly what getGeoColumns yields).
// ring_sizes: vertices per ring (exterior first, then holes).
// Returns false when no covering applies (degenerate input, unbounded bbox,
// or srid assumption violated); caller then takes the normal predicate path.
bool s2_covering_build(const std::vector<double>& coords,
                       const std::vector<int32_t>& ring_sizes,
                       int32_t max_cells,
                       S2Covering& out);

}  // namespace heavydb
