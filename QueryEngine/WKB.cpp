/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "Geospatial/Compression.h"
#include "Geospatial/Types.h"
#include "Shared/sqltypes.h"

#include "QueryEngine/WKB.h"

// NULL geometry input test shared by toWkb and the Geos_Wkb* entry points.
// A valid EMPTY geometry carries a non-null coords pointer, so this does not
// conflate the two.
bool is_null_geo_input(int32_t type,
                       const int8_t* coords,
                       int64_t coords_size,
                       int32_t ic) {
  if (!coords) {
    return true;
  }
  if (static_cast<SQLTypes>(type) == kPOINT) {
    if (ic == COMPRESSION_GEOINT32) {
      return coords_size >= static_cast<int64_t>(2 * sizeof(int32_t)) &&
             Geospatial::is_null_point_longitude_geoint32(
                 *reinterpret_cast<const int32_t*>(coords));
    }
    return coords_size >= static_cast<int64_t>(2 * sizeof(double)) &&
           *reinterpret_cast<const double*>(coords) == NULL_ARRAY_DOUBLE;
  }
  return false;
}

extern "C" RUNTIME_EXPORT NEVER_INLINE uint8_t* toWkb(
    size_t* wkb_size,
    int type,  // internal geometry type
    int8_t* coords,
    int64_t coords_size,
    int32_t* meta1,      // e.g. ring_sizes
    int64_t meta1_size,  // e.g. num_rings
    int32_t* meta2,      // e.g. rings (number of rings in each poly)
    int64_t meta2_size,  // e.g. num_polys
    int32_t ic,          // input compression
    int32_t srid_in,     // input srid
    int32_t srid_out,    // output srid
    int32_t* best_planar_srid_ptr) {
  *wkb_size = 0u;
  // NULL geometry input signals the caller to mark the result row NULL
  // instead of materializing a garbage degenerate geometry.
  if (is_null_geo_input(type, coords, coords_size, ic)) {
    return nullptr;
  }
  // decompressed double coords
  auto cv = Geospatial::decompress_coords<double, int32_t>(ic, coords, coords_size);
  auto execute_transform = (srid_in > 0 && srid_out > 0 && srid_in != srid_out);
  if (static_cast<SQLTypes>(type) == kPOINT) {
    Geospatial::GeoPoint point(*cv);
    if (execute_transform && !point.transform(srid_in, srid_out)) {
      return nullptr;
    }
    if (best_planar_srid_ptr) {
      // A non-NULL pointer signifies a request to find the best planar srid
      // to transform this WGS84 geometry to.
      *best_planar_srid_ptr = point.getBestPlanarSRID();
      if (!point.transform(4326, *best_planar_srid_ptr)) {
        return nullptr;
      }
    }
    return point.getWkb(*wkb_size);
  }
  if (static_cast<SQLTypes>(type) == kMULTIPOINT) {
    Geospatial::GeoMultiPoint multipoint(*cv);
    if (execute_transform && !multipoint.transform(srid_in, srid_out)) {
      return nullptr;
    }
    if (best_planar_srid_ptr) {
      // A non-NULL pointer signifies a request to find the best planar srid
      // to transform this WGS84 geometry to, based on geometry's centroid.
      *best_planar_srid_ptr = multipoint.getBestPlanarSRID();
      if (!multipoint.transform(4326, *best_planar_srid_ptr)) {
        return nullptr;
      }
    }
    return multipoint.getWkb(*wkb_size);
  }
  if (static_cast<SQLTypes>(type) == kLINESTRING) {
    Geospatial::GeoLineString linestring(*cv);
    if (execute_transform && !linestring.transform(srid_in, srid_out)) {
      return nullptr;
    }
    if (best_planar_srid_ptr) {
      // A non-NULL pointer signifies a request to find the best planar srid
      // to transform this WGS84 geometry to, based on geometry's centroid.
      *best_planar_srid_ptr = linestring.getBestPlanarSRID();
      if (!linestring.transform(4326, *best_planar_srid_ptr)) {
        return nullptr;
      }
    }
    return linestring.getWkb(*wkb_size);
  }
  std::vector<int32_t> meta1v(meta1, meta1 + meta1_size);
  if (static_cast<SQLTypes>(type) == kMULTILINESTRING) {
    Geospatial::GeoMultiLineString multilinestring(*cv, meta1v);
    if (execute_transform && !multilinestring.transform(srid_in, srid_out)) {
      return nullptr;
    }
    if (best_planar_srid_ptr) {
      // A non-NULL pointer signifies a request to find the best planar srid
      // to transform this WGS84 geometry to, based on geometry's centroid.
      *best_planar_srid_ptr = multilinestring.getBestPlanarSRID();
      if (!multilinestring.transform(4326, *best_planar_srid_ptr)) {
        return nullptr;
      }
    }
    return multilinestring.getWkb(*wkb_size);
  }
  if (static_cast<SQLTypes>(type) == kPOLYGON) {
    Geospatial::GeoPolygon poly(*cv, meta1v);
    if (execute_transform && !poly.transform(srid_in, srid_out)) {
      return nullptr;
    }
    if (best_planar_srid_ptr) {
      // A non-NULL pointer signifies a request to find the best planar srid
      // to transform this WGS84 geometry to, based on geometry's centroid.
      *best_planar_srid_ptr = poly.getBestPlanarSRID();
      if (!poly.transform(4326, *best_planar_srid_ptr)) {
        return nullptr;
      };
    }
    return poly.getWkb(*wkb_size);
  }
  std::vector<int32_t> meta2v(meta2, meta2 + meta2_size);
  if (static_cast<SQLTypes>(type) == kMULTIPOLYGON) {
    // Recognize GEOMETRYCOLLECTION EMPTY encoding
    // MULTIPOLYGON (((0 0,0.00000012345 0.0,0.0 0.00000012345,0 0)))
    // Used to pass along EMPTY from ST_Intersection to ST_IsEmpty for example
    if (meta1_size == 1 && meta2_size == 1) {
      const std::vector<double> ecv = {0.0, 0.0, 0.00000012345, 0.0, 0.0, 0.00000012345};
      if (*cv == ecv) {
        Geospatial::GeoGeometryCollection empty("GEOMETRYCOLLECTION EMPTY");
        return empty.getWkb(*wkb_size);
      }
    }
    Geospatial::GeoMultiPolygon mpoly(*cv, meta1v, meta2v);
    if (execute_transform && !mpoly.transform(srid_in, srid_out)) {
      return nullptr;
    }
    if (best_planar_srid_ptr) {
      // A non-NULL pointer signifies a request to find the best planar srid
      // to transform this WGS84 geometry to, based on geometry's centroid.
      *best_planar_srid_ptr = mpoly.getBestPlanarSRID();
      if (!mpoly.transform(4326, *best_planar_srid_ptr)) {
        return nullptr;
      };
    }
    return mpoly.getWkb(*wkb_size);
  }
  return nullptr;
}

// Conversion form wkb to internal vector representation.
// Each vector components is malloced, caller is reponsible for freeing.
extern "C" RUNTIME_EXPORT NEVER_INLINE bool fromWkb(const uint8_t* wkb_ptr,
                                                    const size_t wkb_size,
                                                    int* result_type,
                                                    int8_t** result_coords,
                                                    int64_t* result_coords_size,
                                                    int32_t** result_meta1,
                                                    int64_t* result_meta1_size,
                                                    int32_t** result_meta2,
                                                    int64_t* result_meta2_size,
                                                    int32_t result_srid_in,
                                                    int32_t result_srid_out,
                                                    int32_t* best_planar_srid_ptr,
                                                    int32_t declared_type) {
  Geospatial::WkbView wkb_view{wkb_ptr, wkb_size};
  auto result = Geospatial::GeoTypesFactory::createGeoType(wkb_view, false);
  if (!result->isEmpty()) {
    if (best_planar_srid_ptr) {
      // If original geometry has previously been projected to planar srid,
      // need to transform back to WGS84
      if (!result->transform(*best_planar_srid_ptr, 4326)) {
        return false;
      }
    }
    if (result_srid_in > 0 && result_srid_out > 0 and result_srid_in != result_srid_out) {
      if (!result->transform(result_srid_in, result_srid_out)) {
        return false;
      }
    }
  }

  // Get the column values
  std::vector<double> coords{};
  std::vector<int32_t> ring_sizes{};
  std::vector<int32_t> poly_rings{};
  std::vector<double> bounds{};

  // Forcing MULTIPOLYGON result until we can handle any geo.
  auto out_type = static_cast<int>(kMULTIPOLYGON);
  if (result->isEmpty()) {
    if (declared_type != static_cast<int>(kPOLYGON) &&
        declared_type != static_cast<int>(kMULTIPOLYGON)) {
      // Non-polygon declared output: emit honest empty columns of the
      // declared family rather than the polygon stand-in.
      out_type = declared_type;
    } else {
      // Generate a tiny polygon around POINT(0 0), make it a multipolygon
      // MULTIPOLYGON (((0 0,0.00000012345 0.0,0.0 0.00000012345,0 0)))
      // to simulate an empty result
      coords = {0.0, 0.0, 0.00000012345, 0.0, 0.0, 0.00000012345};
      ring_sizes.push_back(3);
      poly_rings.push_back(1);
    }
  } else if (auto result_point = dynamic_cast<Geospatial::GeoPoint*>(result.get())) {
    result_point->getColumns(coords);
    if (declared_type == static_cast<int>(kPOINT)) {
      // Honest POINT columns for point-declared outputs (member accessors
      // like ST_GeometryN / ST_LineInterpolatePoint).
      out_type = static_cast<int>(kPOINT);
    } else {
      // Polygon-family declared output: stand in with a tiny polygon
      // around the point, as a multipolygon.
      coords.push_back(coords[0] + 0.0000001);
      coords.push_back(coords[1]);
      coords.push_back(coords[0]);
      coords.push_back(coords[1] + 0.0000001);
      ring_sizes.push_back(3);
      poly_rings.push_back(ring_sizes.size());
    }
  } else if (auto result_poly = dynamic_cast<Geospatial::GeoPolygon*>(result.get())) {
    result_poly->getColumns(coords, ring_sizes, bounds);
    if (declared_type == static_cast<int>(kPOLYGON)) {
      out_type = static_cast<int>(kPOLYGON);
    } else {
      // Convert to a 1-polygon multipolygon
      poly_rings.push_back(ring_sizes.size());
    }
  } else if (auto result_mpoly =
                 dynamic_cast<Geospatial::GeoMultiPolygon*>(result.get())) {
    result_mpoly->getColumns(coords, ring_sizes, poly_rings, bounds);
  } else if (dynamic_cast<Geospatial::GeoLineString*>(result.get()) ||
             dynamic_cast<Geospatial::GeoMultiLineString*>(result.get()) ||
             dynamic_cast<Geospatial::GeoMultiPoint*>(result.get())) {
    // Non-polygon-family results: fill the component arrays per the actual
    // type and report it in result_type. LineStrings carry coords only,
    // MultiLineStrings coords + part sizes (in meta1), MultiPoints coords.
    // Whether the downstream consumer can use them depends on the declared
    // output type matching — enforced/validated by the caller.
    if (auto result_ls = dynamic_cast<Geospatial::GeoLineString*>(result.get())) {
      result_ls->getColumns(coords, bounds);
      *result_type = static_cast<int>(kLINESTRING);
    } else if (auto result_mls =
                   dynamic_cast<Geospatial::GeoMultiLineString*>(result.get())) {
      result_mls->getColumns(coords, ring_sizes, bounds);
      *result_type = static_cast<int>(kMULTILINESTRING);
    } else {
      auto* result_mp = dynamic_cast<Geospatial::GeoMultiPoint*>(result.get());
      result_mp->getColumns(coords, bounds);
      *result_type = static_cast<int>(kMULTIPOINT);
    }
    // fall through to a dedicated buffer-copy tail — the multipolygon
    // assignment below must not overwrite result_type
    *result_coords = nullptr;
    int64_t size = coords.size() * sizeof(double);
    if (size > 0) {
      auto* buf = malloc(size);
      if (!buf) {
        return false;
      }
      std::memcpy(buf, coords.data(), size);
      *result_coords = reinterpret_cast<int8_t*>(buf);
    }
    *result_coords_size = size;

    *result_meta1 = nullptr;
    size = ring_sizes.size() * sizeof(int32_t);
    if (size > 0) {
      auto* buf = malloc(size);
      if (!buf) {
        return false;
      }
      std::memcpy(buf, ring_sizes.data(), size);
      *result_meta1 = reinterpret_cast<int32_t*>(buf);
    }
    *result_meta1_size = ring_sizes.size();

    *result_meta2 = nullptr;
    *result_meta2_size = 0;
    return true;
  } else {
    return false;
  }

  // TODO: consider using a single buffer to hold all components,
  // instead of allocating and registering each component buffer separately

  *result_type = out_type;

  *result_coords = nullptr;
  int64_t size = coords.size() * sizeof(double);
  if (size > 0) {
    auto* buf = malloc(size);
    if (!buf) {
      return false;
    }
    std::memcpy(buf, coords.data(), size);
    *result_coords = reinterpret_cast<int8_t*>(buf);
  }
  *result_coords_size = size;

  *result_meta1 = nullptr;
  size = ring_sizes.size() * sizeof(int32_t);
  if (size > 0) {
    auto* buf = malloc(size);
    if (!buf) {
      return false;
    }
    std::memcpy(buf, ring_sizes.data(), size);
    *result_meta1 = reinterpret_cast<int32_t*>(buf);
  }
  *result_meta1_size = ring_sizes.size();

  *result_meta2 = nullptr;
  size = poly_rings.size() * sizeof(int32_t);
  if (size > 0) {
    auto* buf = malloc(size);
    if (!buf) {
      return false;
    }
    std::memcpy(buf, poly_rings.data(), size);
    *result_meta2 = reinterpret_cast<int32_t*>(buf);
  }
  *result_meta2_size = poly_rings.size();

  return true;
}
