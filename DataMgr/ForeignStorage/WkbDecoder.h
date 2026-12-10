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

#include <cstdint>
#include <cstddef>
#include <stdexcept>
#include <vector>

// Native single-pass WKB decoder for the foreign-scan hot loop.
//
// Exists because every other WKB path in heavydb is OGR-mediated —
// allocation-per-row, two traversals, virtual dispatch — while the
// output layout here (heavydb's decomposed geometry sub-columns) is
// nearly WKB's wire shape, so decode can be memcpy+minmax speed on
// little-endian input. See docs/internal/remote-geoparquet-fdw-design.md
// addendum for the throughput analysis.
//
// ISO WKB type words (incl. the +1000/2000/3000 Z/M/ZM offsets) are
// supported. EWKB high-bit flags (PostGIS) are NOT — GeoParquet uses
// ISO encoding. GeometryCollection throws: heavydb has no column type
// that stores one.

namespace foreign_storage {

class WkbError : public std::runtime_error {
 public:
  explicit WkbError(const std::string& msg) : std::runtime_error(msg) {}
};

struct WkbDecodeResult {
  int base_type = 0;   // 1=Point 2=LineString 3=Polygon 4=MultiPoint
                       // 5=MultiLineString 6=MultiPolygon
  int dims = 2;        // ordinates per point: 2 (XY), 3 (XYZ or XYM), 4 (XYZM)
  bool empty = false;  // zero-length geometry (POINT with no coords is
                       // impossible in ISO WKB pre-1.2; empties appear as
                       // zero-count multi/line/polygon)
  double bounds[4] = {0, 0, 0, 0};  // xmin, ymin, xmax, ymax — XY only,
                                    // accumulated inline during copies
  bool has_bounds = false;
};

// decodeWkb — append one geometry's decomposition into the caller's
// buffers. coords receives ALL ordinates interleaved (stride = dims);
// integration for XY-only columns stride-drops at copy time. ring_sizes
// receives point counts per ring (polygon) or per part (linestring);
// poly_ring_counts receives ring counts per constituent polygon for
// multipolygons. Bounds accumulate over XY regardless of dim count.
//
// The buffers are append-only and caller-owned — the hot loop passes
// the chunk's own column vectors, so per-row cost is bounded by the
// coordinate bytes themselves, never allocation.
void decodeWkb(const uint8_t* data,
               size_t len,
               WkbDecodeResult& result,
               std::vector<double>& coords,
               std::vector<int32_t>& ring_sizes,
               std::vector<int32_t>& poly_ring_counts);

}  // namespace foreign_storage
