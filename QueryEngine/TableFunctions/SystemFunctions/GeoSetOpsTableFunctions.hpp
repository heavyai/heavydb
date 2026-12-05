/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
  Geo set-operation table functions: aggregate-style set operations over
  geometry columns via the TF cursor mechanism. Emulates the PostGIS
  ST_Union / ST_Collect aggregates — which the grouped-aggregate machinery
  cannot carry (variable-length aggregate state, see ledger D2).

  Usage:
    SELECT * FROM TABLE(tf_geo_union(cursor(SELECT geom FROM parcels)));
    SELECT * FROM TABLE(tf_geo_collect(cursor(SELECT geom FROM parcels)));
    SELECT * FROM TABLE(tf_geo_extent(cursor(SELECT geom FROM parcels)));

  Input column type: tf_geo_union accepts GeoPolygon/GeoMultiPolygon (the
  dissolve case) -> single GeoMultiPolygon row (a union can split).
  tf_geo_collect/tf_geo_extent accept all six geo column types.
  All-null/empty input produces a single NULL row.

  GEOS is an optional runtime dependency: heavydb never links libgeos_c
  (GeosRuntime is JIT bitcode; GeosValidation dlopens it). This TF follows
  the same contract — symbols are resolved lazily from the already-loaded
  DSO (RTLD_DEFAULT) or a fresh dlopen of g_libgeos_so_filename, and the TF
  returns a controlled error if GEOS is unavailable.
*/

#pragma once

#include "../../heavydbTypes.h"

#ifndef __CUDACC__

#include <algorithm>
#include <iterator>
#include <utility>

namespace tf_geo_setops_detail {

// Exploded members of any geo element, partitioned by output type.
struct DumpMembers {
  std::vector<Geo::Point2D> pts;
  std::vector<std::vector<double>> lns;
  std::vector<std::vector<std::vector<double>>> pys;
  size_t size() const { return pts.size() + lns.size() + pys.size(); }
};

inline DumpMembers membersOf(const Geo::Point2D& p) {
  return {{p}, {}, {}};
}
inline DumpMembers membersOf(const Geo::MultiPoint& mp) {
  DumpMembers d;
  const auto flat = mp.toCoords();
  for (size_t i = 0; i + 1 < flat.size(); i += 2) {
    Geo::Point2D p;
    p.x = flat[i];
    p.y = flat[i + 1];
    d.pts.push_back(p);
  }
  return d;
}
inline DumpMembers membersOf(const Geo::LineString& l) {
  return {{}, {l.toCoords()}, {}};
}
inline DumpMembers membersOf(const Geo::MultiLineString& ml) {
  return {{}, ml.toCoords(), {}};
}
inline DumpMembers membersOf(const Geo::Polygon& p) {
  return {{}, {}, {p.toCoords()}};
}
inline DumpMembers membersOf(const Geo::MultiPolygon& mp) {
  return {{}, {}, mp.toCoords()};
}

// Polygon element -> list-of-polygons coords (always 3-level internally).
inline std::vector<std::vector<std::vector<double>>> asPolygonList(
    const Geo::Polygon& poly) {
  return {poly.toCoords()};
}
inline std::vector<std::vector<std::vector<double>>> asPolygonList(
    const Geo::MultiPolygon& mpoly) {
  return mpoly.toCoords();
}

// Running aggregate bbox. empty() means no coordinate was ever added.
struct Bounds {
  double xmin{std::numeric_limits<double>::infinity()};
  double ymin{std::numeric_limits<double>::infinity()};
  double xmax{-std::numeric_limits<double>::infinity()};
  double ymax{-std::numeric_limits<double>::infinity()};
  bool empty() const { return !(xmin <= xmax); }
  void add(double x, double y) {
    xmin = std::min(xmin, x);
    ymin = std::min(ymin, y);
    xmax = std::max(xmax, x);
    ymax = std::max(ymax, y);
  }
  void addFlat(const std::vector<double>& flat) {
    for (size_t i = 0; i + 1 < flat.size(); i += 2) {
      add(flat[i], flat[i + 1]);
    }
  }
  void addMembers(const DumpMembers& members) {
    for (const auto& p : members.pts) {
      add(p.x, p.y);
    }
    for (const auto& l : members.lns) {
      addFlat(l);
    }
    for (const auto& poly : members.pys) {
      for (const auto& ring : poly) {
        addFlat(ring);
      }
    }
  }
};

}  // namespace tf_geo_setops_detail

// clang-format off
/*
  UDTF: tf_geo_collect__cpu_template(TableFunctionManager,
  Cursor<Column<T> geoms>) ->
  Column<GeoMultiPoint> mpts, Column<GeoMultiLineString> mlns,
  Column<GeoMultiPolygon> mpys,
  T=[GeoPoint, GeoMultiPoint, GeoLineString, GeoMultiLineString,
     GeoPolygon, GeoMultiPolygon]

  ST_Collect analogue: concatenates all member components into one MULTI*
  with NO dissolving (overlap preserved). Pure coordinate repack — no GEOS
  dependency. One output row total; the column matching the input's
  geometry family is filled, the other two NULL (tf_geo_dump-style typed
  outputs — the type system has no GEOMETRYCOLLECTION, so mixed-family
  collection is not expressible; a geo column carries one subtype anyway).
*/
// clang-format on

template <typename T>
TEMPLATE_NOINLINE int32_t tf_geo_collect__cpu_template(
    TableFunctionManager& mgr,
    const Column<T>& geoms,
    Column<GeoMultiPoint>& mpts_out,
    Column<GeoMultiLineString>& mlns_out,
    Column<GeoMultiPolygon>& mpys_out) {
  tf_geo_setops_detail::DumpMembers collected;
  for (int64_t i = 0; i < geoms.size(); ++i) {
    if (geoms.isNull(i)) {
      continue;
    }
    try {
      auto members = tf_geo_setops_detail::membersOf(geoms[i]);
      collected.pts.insert(collected.pts.end(),
                           std::make_move_iterator(members.pts.begin()),
                           std::make_move_iterator(members.pts.end()));
      collected.lns.insert(collected.lns.end(),
                           std::make_move_iterator(members.lns.begin()),
                           std::make_move_iterator(members.lns.end()));
      collected.pys.insert(collected.pys.end(),
                           std::make_move_iterator(members.pys.begin()),
                           std::make_move_iterator(members.pys.end()));
    } catch (const std::exception& e) {
      return mgr.ERROR_MESSAGE(std::string("tf_geo_collect: toCoords failed: ") +
                               e.what());
    }
  }

  if (collected.size() == 0) {
    mgr.set_output_item_values_total_number(0, 0);
    mgr.set_output_item_values_total_number(1, 0);
    mgr.set_output_item_values_total_number(2, 0);
    mgr.set_output_row_size(1);
    mpts_out.setNull(0);
    mlns_out.setNull(0);
    mpys_out.setNull(0);
    return 1;
  }

  int64_t total_ln_pts = 0;
  for (const auto& l : collected.lns) {
    total_ln_pts += static_cast<int64_t>(l.size() / 2);
  }
  int64_t total_py_pts = 0;
  for (const auto& p : collected.pys) {
    for (const auto& r : p) {
      total_py_pts += static_cast<int64_t>(r.size() / 2);
    }
  }
  mgr.set_output_item_values_total_number(0, static_cast<int64_t>(collected.pts.size()));
  mgr.set_output_item_values_total_number(1, total_ln_pts);
  mgr.set_output_item_values_total_number(2, total_py_pts);
  mgr.set_output_row_size(1);

  // Exactly one family can be non-empty for a single-subtype input column;
  // the other two outputs are NULL.
  if (!collected.pts.empty()) {
    std::vector<double> flat;
    flat.reserve(collected.pts.size() * 2);
    for (const auto& p : collected.pts) {
      flat.push_back(p.x);
      flat.push_back(p.y);
    }
    const auto status = mpts_out[0].fromCoords(flat);
    if (status != FlatBufferManager::Status::Success) {
      return mgr.ERROR_MESSAGE("tf_geo_collect: multipoint fromCoords failed: " +
                               ::toString(status));
    }
  } else {
    mpts_out.setNull(0);
  }
  if (!collected.lns.empty()) {
    const auto status = mlns_out[0].fromCoords(collected.lns);
    if (status != FlatBufferManager::Status::Success) {
      return mgr.ERROR_MESSAGE("tf_geo_collect: multilinestring fromCoords failed: " +
                               ::toString(status));
    }
  } else {
    mlns_out.setNull(0);
  }
  if (!collected.pys.empty()) {
    const auto status = mpys_out[0].fromCoords(collected.pys);
    if (status != FlatBufferManager::Status::Success) {
      return mgr.ERROR_MESSAGE("tf_geo_collect: multipolygon fromCoords failed: " +
                               ::toString(status));
    }
  } else {
    mpys_out.setNull(0);
  }
  return 1;
}

// clang-format off
/*
  UDTF: tf_geo_extent__cpu_template(TableFunctionManager,
  Cursor<Column<T> geoms>) -> Column<GeoPolygon> extent,
  T=[GeoPoint, GeoMultiPoint, GeoLineString, GeoMultiLineString,
     GeoPolygon, GeoMultiPolygon]

  ST_Extent analogue: merges every non-null input's bbox into one aggregate
  extent, emitted as the axis-aligned POLYGON envelope (heavydb has no BOX
  type — the polygon is the composable shape: ST_XMin/ST_Intersects etc.
  all work on it). All-null/empty input yields one NULL row.
  Pure coordinate scan — no GEOS dependency.
*/
// clang-format on

template <typename T>
TEMPLATE_NOINLINE int32_t tf_geo_extent__cpu_template(
    TableFunctionManager& mgr,
    const Column<T>& geoms,
    Column<GeoPolygon>& extent) {
  tf_geo_setops_detail::Bounds bounds;
  for (int64_t i = 0; i < geoms.size(); ++i) {
    if (geoms.isNull(i)) {
      continue;
    }
    try {
      bounds.addMembers(tf_geo_setops_detail::membersOf(geoms[i]));
    } catch (const std::exception& e) {
      return mgr.ERROR_MESSAGE(std::string("tf_geo_extent: toCoords failed: ") +
                               e.what());
    }
  }

  if (bounds.empty()) {
    mgr.set_output_item_values_total_number(0, 0);
    mgr.set_output_row_size(1);
    extent.setNull(0);
    return 1;
  }

  // Closed 5-vertex ring: sw, se, ne, nw, sw.
  std::vector<std::vector<double>> ring{
      {bounds.xmin, bounds.ymin, bounds.xmax, bounds.ymin, bounds.xmax, bounds.ymax,
       bounds.xmin, bounds.ymax, bounds.xmin, bounds.ymin}};
  mgr.set_output_item_values_total_number(0, 5);
  mgr.set_output_row_size(1);
  const auto status = extent[0].fromCoords(ring);
  if (status != FlatBufferManager::Status::Success) {
    return mgr.ERROR_MESSAGE("tf_geo_extent: fromCoords failed: " +
                             ::toString(status));
  }
  return 1;
}

// clang-format off
/*
  UDTF: tf_geo_makeline__cpu_template(TableFunctionManager,
  Cursor<Column<T> points>) -> Column<GeoLineString> line, T=[GeoPoint]

  ST_MakeLine aggregate analogue: concatenates all non-null input points
  (in cursor scan order) into a single LINESTRING. NULL points skipped;
  all-NULL input yields one NULL row.
*/
// clang-format on

template <typename T>
TEMPLATE_NOINLINE int32_t tf_geo_makeline__cpu_template(
    TableFunctionManager& mgr,
    const Column<T>& points,
    Column<GeoLineString>& line) {
  std::vector<double> coords;
  for (int64_t i = 0; i < points.size(); ++i) {
    if (points.isNull(i)) {
      continue;
    }
    const auto p = points[i];
    coords.push_back(p.x);
    coords.push_back(p.y);
  }
  if (coords.size() < 4) {  // need at least two points
    mgr.set_output_item_values_total_number(0, 0);
    mgr.set_output_row_size(1);
    line.setNull(0);
    return 1;
  }
  mgr.set_output_item_values_total_number(0,
                                          static_cast<int64_t>(coords.size() / 2));
  mgr.set_output_row_size(1);
  const auto status = line[0].fromCoords(coords);
  if (status != FlatBufferManager::Status::Success) {
    return mgr.ERROR_MESSAGE("tf_geo_makeline: fromCoords failed: " +
                             ::toString(status));
  }
  return 1;
}

// clang-format off
/*
  UDTF: tf_geo_makeline_ordered__cpu_template(TableFunctionManager,
  Cursor<Column<GeoPoint> points, Column<T> order>) ->
  Column<GeoLineString> line, T=[int32_t, int64_t, double]

  Ordered variant: sorts non-null points by the order key before
  concatenating — the trajectory-building shape (ORDER BY time).
*/
// clang-format on

template <typename T>
TEMPLATE_NOINLINE int32_t tf_geo_makeline_ordered__cpu_template(
    TableFunctionManager& mgr,
    const Column<GeoPoint>& points,
    const Column<T>& order,
    Column<GeoLineString>& line) {
  std::vector<std::pair<T, int64_t>> keyed;
  keyed.reserve(static_cast<size_t>(points.size()));
  for (int64_t i = 0; i < points.size(); ++i) {
    if (points.isNull(i) || order.isNull(i)) {
      continue;
    }
    keyed.emplace_back(order[i], i);
  }
  std::sort(keyed.begin(), keyed.end());
  std::vector<double> coords;
  for (const auto& k : keyed) {
    const auto p = points[k.second];
    coords.push_back(p.x);
    coords.push_back(p.y);
  }
  if (coords.size() < 4) {
    mgr.set_output_item_values_total_number(0, 0);
    mgr.set_output_row_size(1);
    line.setNull(0);
    return 1;
  }
  mgr.set_output_item_values_total_number(0,
                                          static_cast<int64_t>(coords.size() / 2));
  mgr.set_output_row_size(1);
  const auto status = line[0].fromCoords(coords);
  if (status != FlatBufferManager::Status::Success) {
    return mgr.ERROR_MESSAGE("tf_geo_makeline_ordered: fromCoords failed: " +
                             ::toString(status));
  }
  return 1;
}

// clang-format off
/*
  UDTF: tf_geo_dump__cpu_template(TableFunctionManager,
  Cursor<Column<T> geoms>) ->
  Column<GeoPoint> pts, Column<GeoLineString> lns, Column<GeoPolygon> polys,
  Column<int32_t> n,
  T=[GeoPoint, GeoMultiPoint, GeoLineString, GeoMultiLineString,
     GeoPolygon, GeoMultiPolygon]

  ST_Dump analogue: explodes every input geometry into one output row per
  member. Each row fills exactly the column matching its member type
  (points -> pts, linestrings -> lns, polygons -> polys); the other two are
  NULL. Simple (non-multi) inputs pass through as a single row.
  n is the 1-based member ordinal within its source geometry — the flat
  equivalent of PostGIS's geometry_dump path[] (no nested collections in
  this type system, so path is always a single int); singles get n=1.

    SELECT polys, n FROM TABLE(tf_geo_dump(cursor(SELECT geom FROM t)))
    WHERE polys IS NOT NULL;
*/
// clang-format on

template <typename T>
TEMPLATE_NOINLINE int32_t tf_geo_dump__cpu_template(TableFunctionManager& mgr,
                                                  const Column<T>& geoms,
                                                  Column<GeoPoint>& pt_out,
                                                  Column<GeoLineString>& ln_out,
                                                  Column<GeoPolygon>& py_out,
                                                  Column<int32_t>& n_out) {
  // Accumulate members (single pass) then emit — item-value sizing needs
  // totals before set_output_row_size.
  std::vector<Geo::Point2D> pts;
  std::vector<std::vector<double>> lns;
  std::vector<std::vector<std::vector<double>>> pys;
  // per output row: which column it fills (0=pt,1=ln,2=py) + global member
  // slot + 1-based member ordinal within its source geometry
  std::vector<std::pair<int, size_t>> row_map;
  std::vector<int32_t> row_n;

  for (int64_t i = 0; i < geoms.size(); ++i) {
    if (geoms.isNull(i)) {
      continue;
    }
    tf_geo_setops_detail::DumpMembers members;
    try {
      members = tf_geo_setops_detail::membersOf(geoms[i]);
    } catch (const std::exception& e) {
      return mgr.ERROR_MESSAGE(std::string("tf_geo_dump: member extraction failed: ") +
                               e.what());
    }
    for (size_t m = 0; m < members.pts.size(); ++m) {
      row_map.emplace_back(0, pts.size());
      row_n.push_back(static_cast<int32_t>(m + 1));
      pts.push_back(members.pts[m]);
    }
    for (size_t m = 0; m < members.lns.size(); ++m) {
      row_map.emplace_back(1, lns.size());
      row_n.push_back(static_cast<int32_t>(m + 1));
      lns.push_back(members.lns[m]);
    }
    for (size_t m = 0; m < members.pys.size(); ++m) {
      row_map.emplace_back(2, pys.size());
      row_n.push_back(static_cast<int32_t>(m + 1));
      pys.push_back(members.pys[m]);
    }
  }

  if (row_map.empty()) {
    mgr.set_output_item_values_total_number(0, 0);
    mgr.set_output_item_values_total_number(1, 0);
    mgr.set_output_item_values_total_number(2, 0);
    mgr.set_output_row_size(0);
    return 0;
  }

  int64_t total_ln_pts = 0;
  for (const auto& l : lns) {
    total_ln_pts += static_cast<int64_t>(l.size() / 2);
  }
  int64_t total_py_pts = 0;
  for (const auto& p : pys) {
    for (const auto& r : p) {
      total_py_pts += static_cast<int64_t>(r.size() / 2);
    }
  }
  mgr.set_output_item_values_total_number(0, static_cast<int64_t>(pts.size()));
  mgr.set_output_item_values_total_number(1, total_ln_pts);
  mgr.set_output_item_values_total_number(2, total_py_pts);
  mgr.set_output_row_size(static_cast<int64_t>(row_map.size()));

  for (size_t r = 0; r < row_map.size(); ++r) {
    const auto& [col, idx] = row_map[r];
    n_out[static_cast<unsigned int>(r)] = row_n[r];
    if (col == 0) {
      pt_out.setItem(static_cast<int64_t>(r), pts[idx]);
      ln_out.setNull(static_cast<int64_t>(r));
      py_out.setNull(static_cast<int64_t>(r));
    } else if (col == 1) {
      pt_out.setNull(static_cast<int64_t>(r));
      const auto status = ln_out[static_cast<int64_t>(r)].fromCoords(lns[idx]);
      if (status != FlatBufferManager::Status::Success) {
        return mgr.ERROR_MESSAGE("tf_geo_dump: ln fromCoords failed: " +
                                 ::toString(status));
      }
      py_out.setNull(static_cast<int64_t>(r));
    } else {
      pt_out.setNull(static_cast<int64_t>(r));
      ln_out.setNull(static_cast<int64_t>(r));
      const auto status = py_out[static_cast<int64_t>(r)].fromCoords(pys[idx]);
      if (status != FlatBufferManager::Status::Success) {
        return mgr.ERROR_MESSAGE("tf_geo_dump: py fromCoords failed: " +
                                 ::toString(status));
      }
    }
  }
  return static_cast<int32_t>(row_map.size());
}

// clang-format off
/*
  UDTF: tf_geo_geometryn__cpu_template(TableFunctionManager,
  Cursor<Column<T> geoms, Column<int32_t> n>) ->
  Column<GeoPoint> pts, Column<GeoLineString> lns, Column<GeoPolygon> polys,
  T=[GeoPoint, GeoMultiPoint, GeoLineString, GeoMultiLineString,
     GeoPolygon, GeoMultiPolygon]

  ST_GeometryN analogue: n is 1-based per row; simple geometries return
  themselves at n=1. Out-of-range n or NULL input -> all-NULL row.
  Output lands in the column matching the member type, others NULL.
*/
// clang-format on

template <typename T>
TEMPLATE_NOINLINE int32_t tf_geo_geometryn__cpu_template(
    TableFunctionManager& mgr,
    const Column<T>& geoms,
    const Column<int32_t>& n_col,
    Column<GeoPoint>& pt_out,
    Column<GeoLineString>& ln_out,
    Column<GeoPolygon>& py_out) {
  std::vector<Geo::Point2D> pts;
  std::vector<std::vector<double>> lns;
  std::vector<std::vector<std::vector<double>>> pys;
  // per output row: which column + member index, or -1 for all-null
  std::vector<std::pair<int, size_t>> row_map;

  for (int64_t i = 0; i < geoms.size(); ++i) {
    if (!geoms.isNull(i) && !n_col.isNull(i)) {
      const int64_t n = n_col[i];
      tf_geo_setops_detail::DumpMembers members;
      try {
        members = tf_geo_setops_detail::membersOf(geoms[i]);
      } catch (const std::exception& e) {
        return mgr.ERROR_MESSAGE(
            std::string("tf_geo_geometryn: member extraction failed: ") + e.what());
      }
      const int64_t idx = n - 1;
      if (idx >= 0 && idx < static_cast<int64_t>(members.size())) {
        // locate which member list index `idx` lands in
        if (idx < static_cast<int64_t>(members.pts.size())) {
          row_map.emplace_back(0, pts.size());
          pts.push_back(members.pts[idx]);
        } else if (idx < static_cast<int64_t>(members.pts.size() + members.lns.size())) {
          row_map.emplace_back(1, lns.size());
          lns.push_back(members.lns[idx - members.pts.size()]);
        } else {
          row_map.emplace_back(2, pys.size());
          pys.push_back(members.pys[idx - members.pts.size() - members.lns.size()]);
        }
        continue;
      }
    }
    row_map.emplace_back(-1, 0);
  }

  int64_t total_ln_pts = 0;
  for (const auto& l : lns) {
    total_ln_pts += static_cast<int64_t>(l.size() / 2);
  }
  int64_t total_py_pts = 0;
  for (const auto& p : pys) {
    for (const auto& r : p) {
      total_py_pts += static_cast<int64_t>(r.size() / 2);
    }
  }
  mgr.set_output_item_values_total_number(0, static_cast<int64_t>(pts.size()));
  mgr.set_output_item_values_total_number(1, total_ln_pts);
  mgr.set_output_item_values_total_number(2, total_py_pts);
  mgr.set_output_row_size(static_cast<int64_t>(row_map.size()));

  for (size_t r = 0; r < row_map.size(); ++r) {
    const auto& [col, idx] = row_map[r];
    if (col == 0) {
      pt_out.setItem(static_cast<int64_t>(r), pts[idx]);
      ln_out.setNull(static_cast<int64_t>(r));
      py_out.setNull(static_cast<int64_t>(r));
    } else if (col == 1) {
      pt_out.setNull(static_cast<int64_t>(r));
      const auto status = ln_out[static_cast<int64_t>(r)].fromCoords(lns[idx]);
      if (status != FlatBufferManager::Status::Success) {
        return mgr.ERROR_MESSAGE("tf_geo_geometryn: ln fromCoords failed: " +
                                 ::toString(status));
      }
      py_out.setNull(static_cast<int64_t>(r));
    } else {
      pt_out.setNull(static_cast<int64_t>(r));
      ln_out.setNull(static_cast<int64_t>(r));
      if (col == 2) {
        const auto status = py_out[static_cast<int64_t>(r)].fromCoords(pys[idx]);
        if (status != FlatBufferManager::Status::Success) {
          return mgr.ERROR_MESSAGE("tf_geo_geometryn: py fromCoords failed: " +
                                   ::toString(status));
        }
      } else {
        py_out.setNull(static_cast<int64_t>(r));
      }
    }
  }
  return static_cast<int32_t>(row_map.size());
}

#endif  // !__CUDACC__

#if defined(ENABLE_GEOS) && !defined(__CUDACC__)

#include <dlfcn.h>
#include <memory>
#include <mutex>
#include <string>

#define GEOS_USE_ONLY_R_API
#include <geos_c.h>

// defined in Geospatial/GeosValidation.cpp
extern std::unique_ptr<std::string> g_libgeos_so_filename;

namespace tf_geo_setops_detail {

struct GeosApi {
  decltype(&GEOS_init_r) init_r;
  decltype(&GEOS_finish_r) finish_r;
  decltype(&GEOSCoordSeq_create_r) coordseq_create_r;
  decltype(&GEOSCoordSeq_setX_r) coordseq_setx_r;
  decltype(&GEOSCoordSeq_setY_r) coordseq_sety_r;
  decltype(&GEOSCoordSeq_getSize_r) coordseq_getsize_r;
  decltype(&GEOSCoordSeq_getX_r) coordseq_getx_r;
  decltype(&GEOSCoordSeq_getY_r) coordseq_gety_r;
  decltype(&GEOSGeom_getCoordSeq_r) geom_getcoordseq_r;
  decltype(&GEOSGeom_createLinearRing_r) geom_createlinearring_r;
  decltype(&GEOSGeom_createPolygon_r) geom_createpolygon_r;
  decltype(&GEOSGeom_createCollection_r) geom_createcollection_r;
  decltype(&GEOSUnaryUnion_r) unaryunion_r;
  decltype(&GEOSisEmpty_r) isempty_r;
  decltype(&GEOSGeomTypeId_r) geomtypeid_r;
  decltype(&GEOSGetExteriorRing_r) getexteriorring_r;
  decltype(&GEOSGetNumInteriorRings_r) getnuminteriorrings_r;
  decltype(&GEOSGetInteriorRingN_r) getinteriorringn_r;
  decltype(&GEOSGetNumGeometries_r) getnumgeometries_r;
  decltype(&GEOSGetGeometryN_r) getgeometryn_r;
  decltype(&GEOSGeom_destroy_r) geom_destroy_r;
};

inline const GeosApi* geos_api() {
  static GeosApi api{};
  static bool loaded = false;
  static std::once_flag once;
  std::call_once(once, [] {
    // The JIT geos path loads libgeos_c globally (getPermanentLibrary);
    // try the global table first, then dlopen ourselves.
    void* handle = nullptr;
    if (!dlsym(RTLD_DEFAULT, "GEOSversion")) {
      const char* filename = (g_libgeos_so_filename && !g_libgeos_so_filename->empty())
                                 ? g_libgeos_so_filename->c_str()
                                 : "libgeos_c.so";
      handle = dlopen(filename, RTLD_NOW | RTLD_GLOBAL);
      if (!handle) {
        return;
      }
    }
    auto resolve = [](const char* name) -> void* {
      return dlsym(RTLD_DEFAULT, name);
    };
    api.init_r = (decltype(api.init_r))resolve("GEOS_init_r");
    api.finish_r = (decltype(api.finish_r))resolve("GEOS_finish_r");
    api.coordseq_create_r =
        (decltype(api.coordseq_create_r))resolve("GEOSCoordSeq_create_r");
    api.coordseq_setx_r =
        (decltype(api.coordseq_setx_r))resolve("GEOSCoordSeq_setX_r");
    api.coordseq_sety_r =
        (decltype(api.coordseq_sety_r))resolve("GEOSCoordSeq_setY_r");
    api.coordseq_getsize_r =
        (decltype(api.coordseq_getsize_r))resolve("GEOSCoordSeq_getSize_r");
    api.coordseq_getx_r =
        (decltype(api.coordseq_getx_r))resolve("GEOSCoordSeq_getX_r");
    api.coordseq_gety_r =
        (decltype(api.coordseq_gety_r))resolve("GEOSCoordSeq_getY_r");
    api.geom_getcoordseq_r =
        (decltype(api.geom_getcoordseq_r))resolve("GEOSGeom_getCoordSeq_r");
    api.geom_createlinearring_r =
        (decltype(api.geom_createlinearring_r))resolve("GEOSGeom_createLinearRing_r");
    api.geom_createpolygon_r =
        (decltype(api.geom_createpolygon_r))resolve("GEOSGeom_createPolygon_r");
    api.geom_createcollection_r =
        (decltype(api.geom_createcollection_r))resolve("GEOSGeom_createCollection_r");
    api.unaryunion_r = (decltype(api.unaryunion_r))resolve("GEOSUnaryUnion_r");
    api.isempty_r = (decltype(api.isempty_r))resolve("GEOSisEmpty_r");
    api.geomtypeid_r = (decltype(api.geomtypeid_r))resolve("GEOSGeomTypeId_r");
    api.getexteriorring_r =
        (decltype(api.getexteriorring_r))resolve("GEOSGetExteriorRing_r");
    api.getnuminteriorrings_r =
        (decltype(api.getnuminteriorrings_r))resolve("GEOSGetNumInteriorRings_r");
    api.getinteriorringn_r =
        (decltype(api.getinteriorringn_r))resolve("GEOSGetInteriorRingN_r");
    api.getnumgeometries_r =
        (decltype(api.getnumgeometries_r))resolve("GEOSGetNumGeometries_r");
    api.getgeometryn_r =
        (decltype(api.getgeometryn_r))resolve("GEOSGetGeometryN_r");
    api.geom_destroy_r =
        (decltype(api.geom_destroy_r))resolve("GEOSGeom_destroy_r");
    loaded = api.init_r && api.finish_r && api.coordseq_create_r &&
             api.coordseq_setx_r && api.coordseq_sety_r && api.coordseq_getsize_r &&
             api.coordseq_getx_r && api.coordseq_gety_r && api.geom_getcoordseq_r &&
             api.geom_createlinearring_r && api.geom_createpolygon_r &&
             api.geom_createcollection_r && api.unaryunion_r && api.isempty_r &&
             api.geomtypeid_r && api.getexteriorring_r &&
             api.getnuminteriorrings_r && api.getinteriorringn_r &&
             api.getnumgeometries_r && api.getgeometryn_r && api.geom_destroy_r;
  });
  return loaded ? &api : nullptr;
}

inline GEOSGeometry* geosLinearRingFromFlatCoords(const GeosApi& g,
                                                GEOSContextHandle_t ctx,
                                                const std::vector<double>& ring) {
  const auto n = static_cast<unsigned int>(ring.size() / 2);
  if (n == 0) {
    return nullptr;
  }
  // GEOS LinearRing requires explicit closure (first == last); heavydb ring
  // coords may arrive unclosed.
  const bool closed = ring[0] == ring[2 * n - 2] && ring[1] == ring[2 * n - 1];
  auto* seq = g.coordseq_create_r(ctx, closed ? n : n + 1, 2);
  if (!seq) {
    return nullptr;
  }
  for (unsigned int i = 0; i < n; ++i) {
    if (g.coordseq_setx_r(ctx, seq, i, ring[2 * i]) == 0 ||
        g.coordseq_sety_r(ctx, seq, i, ring[2 * i + 1]) == 0) {
      return nullptr;
    }
  }
  if (!closed &&
      (g.coordseq_setx_r(ctx, seq, n, ring[0]) == 0 ||
       g.coordseq_sety_r(ctx, seq, n, ring[1]) == 0)) {
    return nullptr;
  }
  return g.geom_createlinearring_r(ctx, seq);
}

inline GEOSGeometry* geosPolygonFromRings(
    const GeosApi& g,
    GEOSContextHandle_t ctx,
    const std::vector<std::vector<double>>& rings) {
  if (rings.empty() || rings[0].size() < 8) {  // need at least a closed triangle
    return nullptr;
  }
  auto* shell = geosLinearRingFromFlatCoords(g, ctx, rings[0]);
  if (!shell) {
    return nullptr;
  }
  const auto nholes = static_cast<unsigned int>(rings.size() - 1);
  std::vector<GEOSGeometry*> holes(nholes, nullptr);
  for (unsigned int i = 0; i < nholes; ++i) {
    if (rings[i + 1].size() < 8) {
      g.geom_destroy_r(ctx, shell);
      for (unsigned int j = 0; j < i; ++j) {
        g.geom_destroy_r(ctx, holes[j]);
      }
      return nullptr;
    }
    holes[i] = geosLinearRingFromFlatCoords(g, ctx, rings[i + 1]);
    if (!holes[i]) {
      g.geom_destroy_r(ctx, shell);
      for (unsigned int j = 0; j < i; ++j) {
        g.geom_destroy_r(ctx, holes[j]);
      }
      return nullptr;
    }
  }
  return g.geom_createpolygon_r(ctx, shell, holes.data(), nholes);
}

inline std::vector<double> flatCoordsFromRing(const GeosApi& g,
                                              GEOSContextHandle_t ctx,
                                              const GEOSGeometry* ring) {
  const auto* seq = g.geom_getcoordseq_r(ctx, ring);
  unsigned int n = 0;
  if (!seq || g.coordseq_getsize_r(ctx, seq, &n) == 0) {
    return {};
  }
  std::vector<double> out(2 * n);
  double v = 0.0;
  for (unsigned int i = 0; i < n; ++i) {
    g.coordseq_getx_r(ctx, seq, i, &v);
    out[2 * i] = v;
    g.coordseq_gety_r(ctx, seq, i, &v);
    out[2 * i + 1] = v;
  }
  return out;
}

// Collect polygon coordinates (rings-of-flat-coords per polygon) from a
// POLYGON/MULTIPOLYGON/GEOMETRYCOLLECTION result. Non-polygon members of a
// collection are skipped — a polygon union can only yield point/line
// members on degenerate inputs, which carry no dissolve value.
inline void appendPolygonCoords(const GeosApi& g,
                                GEOSContextHandle_t ctx,
                                const GEOSGeometry* geom,
                                std::vector<std::vector<std::vector<double>>>& out) {
  if (!geom) {
    return;
  }
  switch (g.geomtypeid_r(ctx, geom)) {
    case GEOS_POLYGON: {
      std::vector<std::vector<double>> rings;
      const auto* shell = g.getexteriorring_r(ctx, geom);
      if (shell) {
        rings.push_back(flatCoordsFromRing(g, ctx, shell));
      }
      const int nholes = g.getnuminteriorrings_r(ctx, geom);
      for (int i = 0; i < nholes; ++i) {
        rings.push_back(
            flatCoordsFromRing(g, ctx, g.getinteriorringn_r(ctx, geom, i)));
      }
      if (!rings.empty() && !rings[0].empty()) {
        out.push_back(std::move(rings));
      }
      break;
    }
    case GEOS_MULTIPOLYGON:
    case GEOS_GEOMETRYCOLLECTION: {
      const int n = g.getnumgeometries_r(ctx, geom);
      for (int i = 0; i < n; ++i) {
        appendPolygonCoords(g, ctx, g.getgeometryn_r(ctx, geom, i), out);
      }
      break;
    }
    default:
      break;
  }
}

}  // namespace tf_geo_setops_detail

// clang-format off
/*
  UDTF: tf_geo_union__cpu_template(TableFunctionManager,
  Cursor<Column<T> geoms>) -> Column<GeoMultiPolygon> unioned,
  T=[GeoPolygon, GeoMultiPolygon]
*/
// clang-format on

template <typename T>
TEMPLATE_NOINLINE int32_t tf_geo_union__cpu_template(TableFunctionManager& mgr,
                                                   const Column<T>& geoms,
                                                   Column<GeoMultiPolygon>& unioned) {
  const auto* g = tf_geo_setops_detail::geos_api();
  if (!g) {
    return mgr.ERROR_MESSAGE(
        "tf_geo_union: GEOS library unavailable (libgeos_c not loaded)");
  }
  GEOSContextHandle_t ctx = g->init_r();
  if (!ctx) {
    return mgr.ERROR_MESSAGE("tf_geo_union: GEOS_init_r failed");
  }

  const auto fail = [&mgr, &g, &ctx](const std::string& msg) {
    g->finish_r(ctx);
    return mgr.ERROR_MESSAGE(msg);
  };

  // GEOS calls can throw geos::util::GEOSException across the C API; an
  // escaping exception unwinds through the generated call_table_function stub
  // (no unwind tables) and terminates the process. Everything GEOS-touching
  // must stay inside this try block; the ctx teardown in catch frees any
  // geometries owned by the context.
  std::vector<std::vector<std::vector<double>>> out;
  try {
    std::vector<GEOSGeometry*> parts;
    for (int64_t i = 0; i < geoms.size(); ++i) {
      if (geoms.isNull(i)) {
        continue;
      }
      std::vector<std::vector<std::vector<double>>> polys;
      try {
        polys = tf_geo_setops_detail::asPolygonList(geoms[i]);
      } catch (const std::exception& e) {
        for (auto* part : parts) {
          g->geom_destroy_r(ctx, part);
        }
        return fail(std::string("tf_geo_union: toCoords failed: ") + e.what());
      }
      for (const auto& rings : polys) {
        auto* geom = tf_geo_setops_detail::geosPolygonFromRings(*g, ctx, rings);
        if (geom) {
          parts.push_back(geom);
        }
      }
    }

    // Empty/all-null input -> single NULL row.
    if (parts.empty()) {
      g->finish_r(ctx);
      ctx = nullptr;
      mgr.set_output_item_values_total_number(0, 0);
      mgr.set_output_row_size(1);
      unioned.setNull(0);
      return 1;
    }

    auto* coll = g->geom_createcollection_r(
        ctx,
        GEOS_GEOMETRYCOLLECTION,
        parts.data(),
        static_cast<unsigned int>(parts.size()));
    if (!coll) {
      for (auto* part : parts) {
        g->geom_destroy_r(ctx, part);
      }
      return fail("tf_geo_union: GEOSGeom_createCollection failed");
    }
    // collection owns the parts on success
    auto* u = g->unaryunion_r(ctx, coll);
    g->geom_destroy_r(ctx, coll);
    if (!u) {
      return fail("tf_geo_union: GEOSUnaryUnion failed");
    }

    if (g->isempty_r(ctx, u) == 0) {
      tf_geo_setops_detail::appendPolygonCoords(*g, ctx, u, out);
    }
    g->geom_destroy_r(ctx, u);
    g->finish_r(ctx);
    ctx = nullptr;
  } catch (const std::exception& e) {
    if (ctx) {
      g->finish_r(ctx);
    }
    return mgr.ERROR_MESSAGE(std::string("tf_geo_union: GEOS error: ") + e.what());
  }

  if (out.empty()) {
    mgr.set_output_item_values_total_number(0, 0);
    mgr.set_output_row_size(1);
    unioned.setNull(0);
    return 1;
  }

  int64_t total_points = 0;
  for (const auto& poly : out) {
    for (const auto& ring : poly) {
      total_points += static_cast<int64_t>(ring.size() / 2);
    }
  }
  mgr.set_output_item_values_total_number(0, total_points);
  mgr.set_output_row_size(1);
  const auto status = unioned[0].fromCoords(out);
  if (status != FlatBufferManager::Status::Success) {
    return mgr.ERROR_MESSAGE("tf_geo_union: fromCoords failed: " + ::toString(status));
  }
  return 1;
}

#endif  // ENABLE_GEOS && !__CUDACC__
