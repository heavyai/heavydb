/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
  Geo set-operation table functions: aggregate-style set operations over
  geometry columns via the TF cursor mechanism. Emulates the PostGIS
  ST_Union aggregate — dissolves all geometries in the input column into a
  single output geometry — which the grouped-aggregate machinery cannot
  carry (variable-length aggregate state, see ledger D2).

  Usage:
    SELECT * FROM TABLE(tf_geo_union(cursor(SELECT geom FROM parcels)));

  Input column type: GeoPolygon or GeoMultiPolygon (the dissolve case).
  Output: a single row, GeoMultiPolygon (a polygon union can split).
  All-null/empty input produces a single NULL row.
*/

#pragma once

#include "../../heavydbTypes.h"

#if defined(ENABLE_GEOS) && !defined(__CUDACC__)

#define GEOS_USE_ONLY_R_API
#include <geos_c.h>

namespace tf_geo_setops_detail {

inline GEOSGeometry* geosLinearRingFromFlatCoords(GEOSContextHandle_t ctx,
                                                const std::vector<double>& ring) {
  const auto n = static_cast<unsigned int>(ring.size() / 2);
  if (n == 0) {
    return nullptr;
  }
  auto* seq = GEOSCoordSeq_create_r(ctx, n, 2);
  if (!seq) {
    return nullptr;
  }
  for (unsigned int i = 0; i < n; ++i) {
    GEOSCoordSeq_setX_r(ctx, seq, i, ring[2 * i]);
    GEOSCoordSeq_setY_r(ctx, seq, i, ring[2 * i + 1]);
  }
  return GEOSGeom_createLinearRing_r(ctx, seq);
}

inline GEOSGeometry* geosPolygonFromRings(
    GEOSContextHandle_t ctx,
    const std::vector<std::vector<double>>& rings) {
  if (rings.empty() || rings[0].size() < 8) {  // need at least a closed triangle
    return nullptr;
  }
  auto* shell = geosLinearRingFromFlatCoords(ctx, rings[0]);
  if (!shell) {
    return nullptr;
  }
  const auto nholes = static_cast<unsigned int>(rings.size() - 1);
  std::vector<GEOSGeometry*> holes(nholes, nullptr);
  for (unsigned int i = 0; i < nholes; ++i) {
    holes[i] = geosLinearRingFromFlatCoords(ctx, rings[i + 1]);
    if (!holes[i]) {
      GEOSGeom_destroy_r(ctx, shell);
      for (unsigned int j = 0; j < i; ++j) {
        GEOSGeom_destroy_r(ctx, holes[j]);
      }
      return nullptr;
    }
  }
  return GEOSGeom_createPolygon_r(ctx, shell, holes.data(), nholes);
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

inline std::vector<double> flatCoordsFromRing(GEOSContextHandle_t ctx,
                                              const GEOSGeometry* ring) {
  const auto* seq = GEOSGeom_getCoordSeq_r(ctx, ring);
  unsigned int n = 0;
  if (!seq || GEOSCoordSeq_getSize_r(ctx, seq, &n) == 0) {
    return {};
  }
  std::vector<double> out(2 * n);
  double v = 0.0;
  for (unsigned int i = 0; i < n; ++i) {
    GEOSCoordSeq_getX_r(ctx, seq, i, &v);
    out[2 * i] = v;
    GEOSCoordSeq_getY_r(ctx, seq, i, &v);
    out[2 * i + 1] = v;
  }
  return out;
}

// Collect polygon coordinates (rings-of-flat-coords per polygon) from a
// POLYGON/MULTIPOLYGON/GEOMETRYCOLLECTION result. Non-polygon members of a
// collection are skipped — a polygon union can only yield point/line
// members on degenerate inputs, which carry no dissolve value.
inline void appendPolygonCoords(GEOSContextHandle_t ctx,
                                const GEOSGeometry* g,
                                std::vector<std::vector<std::vector<double>>>& out) {
  if (!g) {
    return;
  }
  switch (GEOSGeomTypeId_r(ctx, g)) {
    case GEOS_POLYGON: {
      std::vector<std::vector<double>> rings;
      const auto* shell = GEOSGetExteriorRing_r(ctx, g);
      if (shell) {
        rings.push_back(flatCoordsFromRing(ctx, shell));
      }
      const int nholes = GEOSGetNumInteriorRings_r(ctx, g);
      for (int i = 0; i < nholes; ++i) {
        rings.push_back(flatCoordsFromRing(ctx, GEOSGetInteriorRingN_r(ctx, g, i)));
      }
      if (!rings.empty() && !rings[0].empty()) {
        out.push_back(std::move(rings));
      }
      break;
    }
    case GEOS_MULTIPOLYGON:
    case GEOS_GEOMETRYCOLLECTION: {
      const int n = GEOSGetNumGeometries_r(ctx, g);
      for (int i = 0; i < n; ++i) {
        appendPolygonCoords(ctx, GEOSGetGeometryN_r(ctx, g, i), out);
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
  GEOSContextHandle_t ctx = GEOS_init_r();
  if (!ctx) {
    return mgr.ERROR_MESSAGE("tf_geo_union: GEOS_init_r failed");
  }

  const auto cleanup = [&ctx]() { GEOS_finish_r(ctx); };
  const auto fail = [&mgr, &cleanup](const std::string& msg) {
    cleanup();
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
      for (auto* g : parts) {
        GEOSGeom_destroy_r(ctx, g);
      }
      return fail(std::string("tf_geo_union: toCoords failed: ") + e.what());
    }
    for (const auto& rings : polys) {
      auto* g = tf_geo_setops_detail::geosPolygonFromRings(ctx, rings);
      if (g) {
        parts.push_back(g);
      }
    }
  }

  // Empty/all-null input -> single NULL row.
  if (parts.empty()) {
    cleanup();
    mgr.set_output_item_values_total_number(0, 0);
    mgr.set_output_row_size(1);
    unioned.setNull(0);
    return 1;
  }

  auto* coll = GEOSGeom_createCollection_r(ctx,
                                           GEOS_GEOMETRYCOLLECTION,
                                           parts.data(),
                                           static_cast<unsigned int>(parts.size()));
  if (!coll) {
    for (auto* g : parts) {
      GEOSGeom_destroy_r(ctx, g);
    }
    return fail("tf_geo_union: GEOSGeom_createCollection failed");
  }
  // collection owns the parts on success
  auto* u = GEOSUnaryUnion_r(ctx, coll);
  GEOSGeom_destroy_r(ctx, coll);
  if (!u) {
    return fail("tf_geo_union: GEOSUnaryUnion failed");
  }

  std::vector<std::vector<std::vector<double>>> out;
  if (GEOSisEmpty_r(ctx, u) == 0) {
    tf_geo_setops_detail::appendPolygonCoords(ctx, u, out);
  }
  GEOSGeom_destroy_r(ctx, u);
  cleanup();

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
