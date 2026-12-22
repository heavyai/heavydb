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

#ifndef __CUDACC__

#include "CuGeoPackedColumn.h"
#include "QueryEngine/heavydbTypes.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// Host-side flatbuffer→GeoArrow marshal used by the cuGeo bridge
// (CuGeoDistanceTableFunctions) and the executor's cursor seam. The
// GeoArrowColumn layout + packed-blob wire contract live in
// CuGeoPackedColumn.h (heavydbTypes-free) so executor TUs can decode
// packed columns without the TF-side TableFunctionManager collision.
namespace cugeo_tf_detail {

// An empty point has no columnar encoding (fromWkb only produces the
// multipolygon sentinel for empties), and a zero-size stored point reads
// as NULL, so only nested families need a real emptiness check.
inline bool geometry_is_empty(const Geo::Point2D&) {
  return false;
}

// size() reads the flatbuffer child count directly — no decode needed.
inline bool geometry_is_empty(const Geo::LineString& line) {
  return line.size() == 0;
}

inline bool geometry_is_empty(const Geo::MultiPoint& multipoint) {
  return multipoint.size() == 0;
}

inline bool geometry_is_empty(const Geo::MultiLineString& multiline) {
  return multiline.size() == 0;
}

inline bool geometry_is_empty(const Geo::Polygon& polygon) {
  return polygon.size() == 0;
}

inline bool geometry_is_empty(const Geo::MultiPolygon& multipolygon) {
  const int64_t npolys = multipolygon.size();
  if (npolys == 0) {
    return true;
  }
  if (npolys != 1) {
    return false;
  }
  const auto polygon = multipolygon.getItem(0);
  if (polygon.size() != 1) {
    return false;
  }
  // fromWkb encodes an empty result as MULTIPOLYGON (((0 0,1.2345e-7 0,
  // 0 1.2345e-7))): one polygon, one ring, these exact coordinates. Only
  // decode the single candidate ring — every other shape is cheaply rejected
  // above.
  static const std::vector<double> sentinel = {
      0.0, 0.0, 0.00000012345, 0.0, 0.0, 0.00000012345};
  return polygon.getItem(0).toCoords() == sentinel;
}

template <typename Geo>
struct GeoArrowTraits;
template <>
struct GeoArrowTraits<Geo::Point2D> {
  static constexpr GeoArrowFamily family = GeoArrowFamily::Point;
  static constexpr int depth = 0;
};
template <>
struct GeoArrowTraits<Geo::LineString> {
  static constexpr GeoArrowFamily family = GeoArrowFamily::LineString;
  static constexpr int depth = 1;
};
template <>
struct GeoArrowTraits<Geo::Polygon> {
  static constexpr GeoArrowFamily family = GeoArrowFamily::Polygon;
  static constexpr int depth = 2;
};
template <>
struct GeoArrowTraits<Geo::MultiPoint> {
  static constexpr GeoArrowFamily family = GeoArrowFamily::MultiPoint;
  static constexpr int depth = 1;
};
template <>
struct GeoArrowTraits<Geo::MultiLineString> {
  static constexpr GeoArrowFamily family = GeoArrowFamily::MultiLineString;
  static constexpr int depth = 2;
};
template <>
struct GeoArrowTraits<Geo::MultiPolygon> {
  static constexpr GeoArrowFamily family = GeoArrowFamily::MultiPolygon;
  static constexpr int depth = 3;
};

inline void geoarrow_row(GeoArrowColumn& c, const Geo::Point2D& point) {
  c.coords.push_back(point.x);
  c.coords.push_back(point.y);
}

// G2: append a leaf row's raw coord span straight into c.coords — bulk
// insert for uncompressed columns, decompression loop for GEOINT. Skips the
// per-row temp vector + copy that toCoords() allocates. The flatbuffer leaf
// stores nof_values points as 2*count scalars (Geo::decompress_*_coord 3-arg
// form — no SRID transform, same as the toCoords leaf path).
inline void geoarrow_append_coords(GeoArrowColumn& c,
                                   const Geo::GeoNestedArray<Geo::Point2D>& leaf) {
  int8_t* values;
  int64_t n;
  size_t value_size;
  bool is_null;
  leaf.getRawBuffer(values, n, value_size, is_null);
  if (is_null || n <= 0) {
    return;
  }
  const auto* ti = leaf.getTypeInfo();
  if (ti != nullptr && ti->is_geoint()) {
    c.coords.reserve(c.coords.size() + 2 * n);
    for (int64_t i = 0; i < n; ++i) {
      c.coords.push_back(Geo::decompress_x_coord(values, 2 * i, true));
      c.coords.push_back(Geo::decompress_y_coord(values, 2 * i, true));
    }
  } else {
    const double* buf = reinterpret_cast<const double*>(values);
    c.coords.insert(c.coords.end(), buf, buf + 2 * n);
  }
}

// Close the most recently appended ring in place: the SDK requires XY-closed
// rings; heavydb rings are open (the closing vertex is implied), so append the
// ring's first vertex when it does not repeat at the end. `start` is the
// coords index where the ring began.
inline void geoarrow_close_appended_ring(GeoArrowColumn& c, const size_t start) {
  const size_t n = (c.coords.size() - start) / 2;
  if (n > 0 && (c.coords[start] != c.coords[c.coords.size() - 2] ||
                c.coords[start + 1] != c.coords[c.coords.size() - 1])) {
    c.coords.push_back(c.coords[start]);
    c.coords.push_back(c.coords[start + 1]);
  }
}

// Append one ring (a LineString leaf) + closing vertex + its offsets entry.
inline void geoarrow_append_ring(GeoArrowColumn& c, const Geo::LineString& ring) {
  const size_t start = c.coords.size();
  geoarrow_append_coords(c, ring);
  geoarrow_close_appended_ring(c, start);
  c.level_offsets[0].push_back(static_cast<int32_t>(c.coords.size() / 2));
}

inline void geoarrow_row(GeoArrowColumn& c, const Geo::LineString& line) {
  geoarrow_append_coords(c, line);
  c.level_offsets[0].push_back(static_cast<int32_t>(c.coords.size() / 2));
}

inline void geoarrow_row(GeoArrowColumn& c, const Geo::MultiPoint& multipoint) {
  geoarrow_append_coords(c, multipoint);
  c.level_offsets[0].push_back(static_cast<int32_t>(c.coords.size() / 2));
}

inline void geoarrow_row(GeoArrowColumn& c, const Geo::Polygon& polygon) {
  const int64_t nrings = polygon.size();
  for (int64_t i = 0; i < nrings; ++i) {
    geoarrow_append_ring(c, polygon.getItem(i));
  }
  c.level_offsets[1].push_back(static_cast<int32_t>(c.level_offsets[0].size() - 1));
}

inline void geoarrow_row(GeoArrowColumn& c, const Geo::MultiLineString& multiline) {
  const int64_t nlines = multiline.size();
  for (int64_t i = 0; i < nlines; ++i) {
    geoarrow_append_coords(c, multiline.getItem(i));
    c.level_offsets[0].push_back(static_cast<int32_t>(c.coords.size() / 2));
  }
  c.level_offsets[1].push_back(static_cast<int32_t>(c.level_offsets[0].size() - 1));
}

inline void geoarrow_row(GeoArrowColumn& c, const Geo::MultiPolygon& multipolygon) {
  const int64_t npolys = multipolygon.size();
  for (int64_t i = 0; i < npolys; ++i) {
    const auto polygon = multipolygon.getItem(i);
    const int64_t nrings = polygon.size();
    for (int64_t j = 0; j < nrings; ++j) {
      geoarrow_append_ring(c, polygon.getItem(j));
    }
    c.level_offsets[1].push_back(static_cast<int32_t>(c.level_offsets[0].size() - 1));
  }
  c.level_offsets[2].push_back(static_cast<int32_t>(c.level_offsets[1].size() - 1));
}

// G2-C: append one ring from a raw interleaved xy span (+ closing vertex
// if open) — the packed output path's rings arrive as std::vector<double>,
// not Geo::LineString.
inline void geoarrow_append_ring_span(GeoArrowColumn& c,
                                      const double* xy,
                                      const size_t npts) {
  const size_t start = c.coords.size();
  c.coords.insert(c.coords.end(), xy, xy + 2 * npts);
  geoarrow_close_appended_ring(c, start);
  c.level_offsets[0].push_back(static_cast<int32_t>(c.coords.size() / 2));
}

// G2-C: append one multipolygon row stored as polys→rings→interleaved xy
// (the cuGeo overlay result shape).
inline void geoarrow_row(
    GeoArrowColumn& c,
    const std::vector<std::vector<std::vector<double>>>& multipolygon) {
  for (const auto& poly : multipolygon) {
    for (const auto& ring : poly) {
      geoarrow_append_ring_span(c, ring.data(), ring.size() / 2);
    }
    c.level_offsets[1].push_back(static_cast<int32_t>(c.level_offsets[0].size() - 1));
  }
  c.level_offsets[2].push_back(static_cast<int32_t>(c.level_offsets[1].size() - 1));
}

// G2-A counting pass: element/point totals for one geometry row so the
// column buffers can be reserved once instead of growing via doubling.
// Header-only reads — getRawBuffer/size() read flatbuffer metadata; no
// coordinate copies or decompression happen here.
struct GeoArrowRowCounts {
  int64_t points{0};          // leaf vertex count (before ring closing)
  int64_t parts[3]{0, 0, 0};  // element count per nested level
};

inline void geoarrow_count_leaf(GeoArrowRowCounts& n,
                                const Geo::GeoNestedArray<Geo::Point2D>& leaf) {
  int8_t* values;
  int64_t count;
  size_t value_size;
  bool is_null;
  leaf.getRawBuffer(values, count, value_size, is_null);
  if (!is_null && count > 0) {
    n.points += count;
  }
}

inline void geoarrow_count_row(GeoArrowRowCounts& n, const Geo::Point2D&) {
  // single vertex — fixed cost, no counting needed
}

inline void geoarrow_count_row(GeoArrowRowCounts& n, const Geo::LineString& line) {
  geoarrow_count_leaf(n, line);
  n.parts[0] += 1;
}

inline void geoarrow_count_row(GeoArrowRowCounts& n,
                               const Geo::MultiPoint& multipoint) {
  geoarrow_count_leaf(n, multipoint);
  n.parts[0] += 1;
}

inline void geoarrow_count_row(GeoArrowRowCounts& n, const Geo::Polygon& polygon) {
  const int64_t nrings = polygon.size();
  for (int64_t i = 0; i < nrings; ++i) {
    geoarrow_count_leaf(n, polygon.getItem(i));
    n.parts[0] += 1;
  }
  n.parts[1] += 1;
}

inline void geoarrow_count_row(GeoArrowRowCounts& n,
                               const Geo::MultiLineString& multiline) {
  const int64_t nlines = multiline.size();
  for (int64_t i = 0; i < nlines; ++i) {
    geoarrow_count_leaf(n, multiline.getItem(i));
    n.parts[0] += 1;
  }
  n.parts[1] += 1;
}

inline void geoarrow_count_row(GeoArrowRowCounts& n,
                               const Geo::MultiPolygon& multipolygon) {
  const int64_t npolys = multipolygon.size();
  for (int64_t i = 0; i < npolys; ++i) {
    const auto polygon = multipolygon.getItem(i);
    const int64_t nrings = polygon.size();
    for (int64_t j = 0; j < nrings; ++j) {
      geoarrow_count_leaf(n, polygon.getItem(j));
      n.parts[0] += 1;
    }
    n.parts[1] += 1;
  }
  n.parts[2] += 1;
}

// A NULL row contributes no elements; only the top-level mark advances
// (the row's element range is empty).
inline void geoarrow_null(GeoArrowColumn& c) {
  switch (c.depth) {
    case 0:
      // fixed_size_list children occupy slots even for null rows.
      c.coords.push_back(0.0);
      c.coords.push_back(0.0);
      break;
    case 1:
      c.level_offsets[0].push_back(static_cast<int32_t>(c.coords.size() / 2));
      break;
    case 2:
      c.level_offsets[1].push_back(static_cast<int32_t>(c.level_offsets[0].size() - 1));
      break;
    case 3:
      c.level_offsets[2].push_back(static_cast<int32_t>(c.level_offsets[1].size() - 1));
      break;
    default:
      break;
  }
}

template <typename T>
GeoArrowColumn column_to_geoarrow(const Column<T>& column) {
  // G2-B: the executor's cursor seam may hand us an already-packed GeoArrow
  // blob instead of a flatbuffer — adopt its buffers with zero copies.
  if (geoarrow_is_packed(column.flatbuffer_)) {
    return geoarrow_adopt(column.flatbuffer_);
  }
  using Element = std::decay_t<decltype(std::declval<const Column<T>&>()[0])>;
  GeoArrowColumn result;
  result.family = GeoArrowTraits<Element>::family;
  result.depth = GeoArrowTraits<Element>::depth;
  const int64_t rows = column.size();
  result.rows = rows;
  const size_t bitmap_bytes = static_cast<size_t>((rows + 7) / 8);
  result.validity.assign(bitmap_bytes, 0);
  result.empties.assign(bitmap_bytes, 0);

  // G2-A: counting pass — header-only reads, then size every buffer once.
  // The fill pass below then runs with zero reallocations.
  GeoArrowRowCounts counts;
  for (int64_t row = 0; row < rows; ++row) {
    if (!column.isNull(row)) {
      const auto geom = column[row];
      if (!geometry_is_empty(geom)) {
        geoarrow_count_row(counts, geom);
      }
    }
  }
  if (result.depth == 0) {
    // points occupy a slot per row (nulls push zeros)
    result.coords.reserve(2 * rows);
  } else {
    // +parts[0] slack: polygon rings may gain a closing vertex
    result.coords.reserve(2 * (counts.points + counts.parts[0]));
    for (int level = 0; level < result.depth; ++level) {
      const int64_t elems =
          (level == result.depth - 1) ? rows : counts.parts[level];
      result.level_offsets[level].reserve(elems + 1);
      result.level_offsets[level].push_back(0);
    }
  }
  for (int64_t row = 0; row < rows; ++row) {
    if (!column.isNull(row)) {
      const auto geom = column[row];
      if (geometry_is_empty(geom)) {
        result.empties[static_cast<size_t>(row) / 8] |=
            static_cast<uint8_t>(1u << (row % 8));
        geoarrow_null(result);
      } else {
        result.validity[static_cast<size_t>(row) / 8] |=
            static_cast<uint8_t>(1u << (row % 8));
        geoarrow_row(result, geom);
        if (result.coords.size() / 2 > std::numeric_limits<int32_t>::max()) {
          throw std::runtime_error("cuGeo GeoArrow coords exceed int32 offsets");
        }
      }
    } else {
      geoarrow_null(result);
    }
  }
  return result;
}

// Packed-aware row nullness: on a flatbuffer column this is isNull(); on a
// packed blob the row is SQL NULL ⟺ validity=0 AND empties=0 (empties are
// EMPTY, not NULL). Re-adopting per call is pure pointer arithmetic.
template <typename T>
inline bool cursor_geo_is_null(const Column<T>& column, const int64_t row) {
  if (geoarrow_is_packed(column.flatbuffer_)) {
    const auto adopted = geoarrow_adopt(column.flatbuffer_);
    return !adopted.is_valid(row) && !adopted.is_empty(row);
  }
  return column.isNull(row);
}

// Seam-side dispatch: marshal one flatbuffer geo column to GeoArrowColumn
// by type. Used by TableFunctionExecutionContext to pack the blob the TF
// will adopt.
inline GeoArrowColumn flatbuffer_column_to_geoarrow(const SQLTypeInfo& ti,
                                                    const int8_t* col_buf,
                                                    const int64_t num_rows) {
  int8_t* buf = const_cast<int8_t*>(col_buf);
  // The geo Column specializations are aggregates (the nested families
  // derive from flatbuffer::Column with no declared ctor), so the base
  // subobject needs its own braces.
  switch (ti.get_type()) {
    case kPOINT:
      return column_to_geoarrow(Column<GeoPoint>{buf, num_rows});
    case kLINESTRING:
      return column_to_geoarrow(Column<GeoLineString>{{buf, num_rows}});
    case kMULTIPOINT:
      return column_to_geoarrow(Column<GeoMultiPoint>{{buf, num_rows}});
    case kMULTILINESTRING:
      return column_to_geoarrow(Column<GeoMultiLineString>{{buf, num_rows}});
    case kPOLYGON:
      return column_to_geoarrow(Column<GeoPolygon>{{buf, num_rows}});
    case kMULTIPOLYGON:
      return column_to_geoarrow(Column<GeoMultiPolygon>{{buf, num_rows}});
    default:
      throw std::runtime_error("cuGeo packed columns: unsupported geo type " +
                               ti.get_type_name());
  }
}

}  // namespace cugeo_tf_detail

#endif
