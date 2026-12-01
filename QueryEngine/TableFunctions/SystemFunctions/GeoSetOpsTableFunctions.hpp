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

  Input column type: GeoPolygon or GeoMultiPolygon (the dissolve case).
  Output: a single row, GeoMultiPolygon (a polygon union can split).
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

// Polygon element -> list-of-polygons coords (always 3-level internally).
inline std::vector<std::vector<std::vector<double>>> asPolygonList(
    const Geo::Polygon& poly) {
  return {poly.toCoords()};
}
inline std::vector<std::vector<std::vector<double>>> asPolygonList(
    const Geo::MultiPolygon& mpoly) {
  return mpoly.toCoords();
}

}  // namespace tf_geo_setops_detail

// clang-format off
/*
  UDTF: tf_geo_collect__cpu_template(TableFunctionManager,
  Cursor<Column<T> geoms>) -> Column<GeoMultiPolygon> collected,
  T=[GeoPolygon, GeoMultiPolygon]

  ST_Collect analogue: concatenates all polygon components into one
  MULTIPOLYGON with NO dissolving (overlap preserved). Pure coordinate
  repack — no GEOS dependency.
*/
// clang-format on

template <typename T>
TEMPLATE_NOINLINE int32_t tf_geo_collect__cpu_template(
    TableFunctionManager& mgr,
    const Column<T>& geoms,
    Column<GeoMultiPolygon>& collected) {
  std::vector<std::vector<std::vector<double>>> out;
  for (int64_t i = 0; i < geoms.size(); ++i) {
    if (geoms.isNull(i)) {
      continue;
    }
    try {
      auto polys = tf_geo_setops_detail::asPolygonList(geoms[i]);
      out.insert(out.end(),
                 std::make_move_iterator(polys.begin()),
                 std::make_move_iterator(polys.end()));
    } catch (const std::exception& e) {
      return mgr.ERROR_MESSAGE(std::string("tf_geo_collect: toCoords failed: ") +
                               e.what());
    }
  }

  if (out.empty()) {
    mgr.set_output_item_values_total_number(0, 0);
    mgr.set_output_row_size(1);
    collected.setNull(0);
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
  const auto status = collected[0].fromCoords(out);
  if (status != FlatBufferManager::Status::Success) {
    return mgr.ERROR_MESSAGE("tf_geo_collect: fromCoords failed: " +
                             ::toString(status));
  }
  return 1;
}

// clang-format off
/*
  UDTF: tf_geo_makeline__cpu_(TableFunctionManager,
  Cursor<Column<GeoPoint> points>) -> Column<GeoLineString> line

  ST_MakeLine aggregate analogue: concatenates all non-null input points
  (in cursor scan order) into a single LINESTRING. NULL points skipped;
  all-NULL input yields one NULL row.
*/
// clang-format on

EXTENSION_NOINLINE int32_t tf_geo_makeline__cpu_(TableFunctionManager& mgr,
                                               const Column<GeoPoint>& points,
                                               Column<GeoLineString>& line) {
  std::vector<double> coords;
  for (int64_t i = 0; i < points.size(); ++i) {
    if (points.isNull(i)) {
      continue;
    }
    auto p = points[i].toCoords();
    coords.insert(coords.end(), p.begin(), p.end());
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
    auto p = points[k.second].toCoords();
    coords.insert(coords.end(), p.begin(), p.end());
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
  auto* seq = g.coordseq_create_r(ctx, n, 2);
  if (!seq) {
    return nullptr;
  }
  for (unsigned int i = 0; i < n; ++i) {
    g.coordseq_setx_r(ctx, seq, i, ring[2 * i]);
    g.coordseq_sety_r(ctx, seq, i, ring[2 * i + 1]);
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
    mgr.set_output_item_values_total_number(0, 0);
    mgr.set_output_row_size(1);
    unioned.setNull(0);
    return 1;
  }

  auto* coll = g->geom_createcollection_r(ctx,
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

  std::vector<std::vector<std::vector<double>>> out;
  if (g->isempty_r(ctx, u) == 0) {
    tf_geo_setops_detail::appendPolygonCoords(*g, ctx, u, out);
  }
  g->geom_destroy_r(ctx, u);
  g->finish_r(ctx);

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
