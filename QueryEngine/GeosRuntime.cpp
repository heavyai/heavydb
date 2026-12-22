/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifdef ENABLE_GEOS

#ifndef __CUDACC__

#include <cstdarg>
#include <cstring>
#include <mutex>
#include <vector>

#ifdef NO_BOOST
#define SUPPRESS_NULL_LOGGER_DEPRECATION_WARNINGS
#endif

#include "Geospatial/Compression.h"
#include "Geospatial/Types.h"
#include "QueryEngine/GeosRuntime.h"
#include "QueryEngine/WKB.h"
#include "Shared/funcannotations.h"

#define GEOS_USE_ONLY_R_API
#include <geos_c.h>

using namespace Geospatial;

#define MAX_GEOS_MESSAGE_LEN 200

static std::mutex geos_log_info_mutex;
static std::mutex geos_log_error_mutex;

namespace {
struct FreeDeleter {
  void operator()(uint8_t* p) { free(p); }
};
using WkbUniquePtr = std::unique_ptr<uint8_t, FreeDeleter>;
}  // namespace

// called by GEOS on notice
static void geos_notice_handler(const char* fmt, ...) {
  char buffer[MAX_GEOS_MESSAGE_LEN];
  va_list args;
  va_start(args, fmt);
  vsnprintf(buffer, MAX_GEOS_MESSAGE_LEN, fmt, args);
  va_end(args);
  {
    std::lock_guard<std::mutex> guard(geos_log_info_mutex);
    LOG(INFO) << "GEOS Notice: " << std::string(buffer);
  }
}

// called by GEOS on error
static void geos_error_handler(const char* fmt, ...) {
  va_list args;
  char buffer[MAX_GEOS_MESSAGE_LEN];
  va_start(args, fmt);
  vsnprintf(buffer, MAX_GEOS_MESSAGE_LEN, fmt, args);
  va_end(args);
  {
    std::lock_guard<std::mutex> guard(geos_log_error_mutex);
    LOG(ERROR) << "GEOS Error: " << std::string(buffer);
  }
}

GEOSContextHandle_t create_context() {
#if GEOS_VERSION_MAJOR == 3 && GEOS_VERSION_MINOR < 5
  GEOSContextHandle_t context = initGEOS_r(geos_notice_handler, geos_error_handler);
  CHECK(context);
  return context;
#else
  GEOSContextHandle_t context = GEOS_init_r();
  CHECK(context);
  GEOSContext_setNoticeHandler_r(context, geos_notice_handler);
  GEOSContext_setErrorHandler_r(context, geos_error_handler);
  return context;
#endif
}

void destroy_context(GEOSContextHandle_t context) {
  CHECK(context);
#if GEOS_VERSION_MAJOR == 3 && GEOS_VERSION_MINOR < 5
  finishGEOS_r(context);
#else
  GEOS_finish_r(context);
#endif
}

GEOSGeometry* postprocess(GEOSContextHandle_t context, GEOSGeometry* g) {
  if (g && GEOSisEmpty_r(context, g) == 0) {
    auto type = GEOSGeomTypeId_r(context, g);
    if (type != -1) {
      if (type != GEOS_POINT && type != GEOS_POLYGON && type != GEOS_MULTIPOLYGON) {
        int quadsegs = 1;  // coarse
        double tiny_distance = 0.000000001;
        auto ng = GEOSBuffer_r(context, g, tiny_distance, quadsegs);
        GEOSGeom_destroy_r(context, g);
        return ng;
      }
    }
  }
  return g;
}

bool append_linestring_coords(GEOSContextHandle_t context,
                              const GEOSGeometry* geom,
                              std::vector<double>& coords,
                              std::vector<int32_t>& line_sizes) {
  if (GEOSisEmpty_r(context, geom) == 1) {
    return true;
  }
  const auto* seq = GEOSGeom_getCoordSeq_r(context, geom);
  if (!seq) {
    return false;
  }
  unsigned int npoints = 0;
  if (GEOSCoordSeq_getSize_r(context, seq, &npoints) != 1) {
    return false;
  }
  if (npoints < 2) {
    return true;
  }
  const auto size_index = line_sizes.size();
  line_sizes.push_back(static_cast<int32_t>(npoints));
  for (unsigned int i = 0; i < npoints; ++i) {
    double x = 0.0;
    double y = 0.0;
    if (GEOSCoordSeq_getX_r(context, seq, i, &x) != 1 ||
        GEOSCoordSeq_getY_r(context, seq, i, &y) != 1) {
      line_sizes.resize(size_index);
      return false;
    }
    coords.push_back(x);
    coords.push_back(y);
  }
  return true;
}

bool append_lineal_parts(GEOSContextHandle_t context,
                         const GEOSGeometry* geom,
                         std::vector<double>& coords,
                         std::vector<int32_t>& line_sizes) {
  if (!geom) {
    return false;
  }
  const auto type = GEOSGeomTypeId_r(context, geom);
  if (type == GEOS_LINESTRING || type == GEOS_LINEARRING) {
    return append_linestring_coords(context, geom, coords, line_sizes);
  }
  if (type == GEOS_MULTILINESTRING || type == GEOS_GEOMETRYCOLLECTION) {
    const auto ngeoms = GEOSGetNumGeometries_r(context, geom);
    if (ngeoms < 0) {
      return false;
    }
    for (int i = 0; i < ngeoms; ++i) {
      if (!append_lineal_parts(
              context, GEOSGetGeometryN_r(context, geom, i), coords, line_sizes)) {
        return false;
      }
    }
  }
  return true;
}

template <typename OutT>
bool copy_bytes(const void* src, const int64_t bytes, OutT** out, int64_t* out_size) {
  *out = nullptr;
  *out_size = bytes;
  if (bytes <= 0) {
    return true;
  }
  auto* buf = malloc(static_cast<size_t>(bytes));
  if (!buf) {
    return false;
  }
  std::memcpy(buf, src, static_cast<size_t>(bytes));
  *out = reinterpret_cast<OutT*>(buf);
  return true;
}

bool write_lineal_result(GEOSContextHandle_t context,
                         const GEOSGeometry* geom,
                         int32_t* result_type,
                         int8_t** result_coords,
                         int64_t* result_coords_size,
                         int32_t** result_meta1,
                         int64_t* result_meta1_size,
                         int32_t** result_meta2,
                         int64_t* result_meta2_size) {
  std::vector<double> coords;
  std::vector<int32_t> line_sizes;
  if (!append_lineal_parts(context, geom, coords, line_sizes)) {
    return false;
  }

  *result_type = static_cast<int32_t>(kMULTILINESTRING);
  *result_coords = nullptr;
  *result_coords_size = 0;
  *result_meta1 = nullptr;
  *result_meta1_size = 0;
  *result_meta2 = nullptr;
  *result_meta2_size = 0;

  if (coords.empty()) {
    return true;
  }

  if (!copy_bytes(coords.data(),
                  static_cast<int64_t>(coords.size() * sizeof(double)),
                  result_coords,
                  result_coords_size)) {
    return false;
  }
  if (!copy_bytes(line_sizes.data(),
                  static_cast<int64_t>(line_sizes.size() * sizeof(int32_t)),
                  result_meta1,
                  result_meta1_size)) {
    free(*result_coords);
    *result_coords = nullptr;
    *result_coords_size = 0;
    return false;
  }
  *result_meta1_size = static_cast<int64_t>(line_sizes.size());
  return true;
}
#endif

extern "C" RUNTIME_EXPORT bool Geos_Wkb_Wkb(
    int32_t op,
    int32_t arg1_type,
    int8_t* arg1_coords,
    int64_t arg1_coords_size,
    int32_t* arg1_meta1,
    int64_t arg1_meta1_size,
    int32_t* arg1_meta2,
    int64_t arg1_meta2_size,
    // TODO: add meta3 args to support generic geometries
    int32_t arg1_ic,
    int32_t arg1_srid_in,
    int32_t arg1_srid_out,
    int32_t arg2_type,
    int8_t* arg2_coords,
    int64_t arg2_coords_size,
    int32_t* arg2_meta1,
    int64_t arg2_meta1_size,
    int32_t* arg2_meta2,
    int64_t arg2_meta2_size,
    // TODO: add meta3 args to support generic geometries
    int32_t arg2_ic,
    int32_t arg2_srid_in,
    int32_t arg2_srid_out,
    // TODO: add transform args
    int32_t* result_type,
    int8_t** result_coords,
    int64_t* result_coords_size,
    int32_t** result_meta1,
    int64_t* result_meta1_size,
    int32_t** result_meta2,
    int64_t* result_meta2_size,
    // TODO: add support for output compression
    int32_t result_srid_out) {
#ifndef __CUDACC__
  // Get the result geo
  // What if intersection is not a POLYGON? POINT? LINESTRING, MULTIPOLYGON?
  // What if intersection is empty? Return null buffer pointers? Return false?
  // What if geos fails?

  int32_t* best_planar_srid_ptr = nullptr;
  if (arg1_srid_out == 4326 &&
      static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kINTERSECTION) {
    // Use the best (location-based) planar transform to project 4326 argument before
    // running geos operation, back-project the result of the operation to 4326
    // TODO: Turn on automatic planar transform for Intersection, other binary ops
    // best_planar_srid_ptr = &best_planar_srid;
  }
  size_t wkb1_size{};
  WkbUniquePtr wkb1_ptr(toWkb(&wkb1_size,
                              arg1_type,
                              arg1_coords,
                              arg1_coords_size,
                              arg1_meta1,
                              arg1_meta1_size,
                              arg1_meta2,
                              arg1_meta2_size,
                              arg1_ic,
                              arg1_srid_in,
                              arg1_srid_out,
                              best_planar_srid_ptr));
  if (!wkb1_ptr) {
    return false;
  }
  size_t wkb2_size{};
  WkbUniquePtr wkb2_ptr(toWkb(&wkb2_size,
                              arg2_type,
                              arg2_coords,
                              arg2_coords_size,
                              arg2_meta1,
                              arg2_meta1_size,
                              arg2_meta2,
                              arg2_meta2_size,
                              arg2_ic,
                              arg2_srid_in,
                              arg2_srid_out,
                              best_planar_srid_ptr));
  if (!wkb2_ptr) {
    return false;
  }
  auto status = false;
  auto context = create_context();
  if (!context) {
    return status;
  }
  auto* g1 = GEOSGeomFromWKB_buf_r(context, wkb1_ptr.get(), wkb1_size);
  if (g1) {
    auto* g2 = GEOSGeomFromWKB_buf_r(context, wkb2_ptr.get(), wkb2_size);
    if (g2) {
      GEOSGeometry* g = nullptr;
      if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kINTERSECTION ||
          static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kLINEINTERSECTION) {
        g = GEOSIntersection_r(context, g1, g2);
      } else if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kDIFFERENCE) {
        g = GEOSDifference_r(context, g1, g2);
      } else if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kUNION) {
        g = GEOSUnion_r(context, g1, g2);
      }
      if (g && static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kLINEINTERSECTION) {
        if (result_srid_out == arg1_srid_out) {
          status = write_lineal_result(context,
                                       g,
                                       result_type,
                                       result_coords,
                                       result_coords_size,
                                       result_meta1,
                                       result_meta1_size,
                                       result_meta2,
                                       result_meta2_size);
        }
        GEOSGeom_destroy_r(context, g);
      } else {
        g = postprocess(context, g);
        if (g) {
          size_t wkb_size = 0ULL;
          WkbUniquePtr wkb_unique_ptr(GEOSGeomToWKB_buf_r(context, g, &wkb_size));
          if (wkb_unique_ptr.get() && wkb_size) {
            status = fromWkb(wkb_unique_ptr.get(),
                             wkb_size,
                             result_type,
                             result_coords,
                             result_coords_size,
                             result_meta1,
                             result_meta1_size,
                             result_meta2,
                             result_meta2_size,
                             /* result_srid_in = */ arg1_srid_out,
                             result_srid_out,
                             best_planar_srid_ptr);
          }
          GEOSGeom_destroy_r(context, g);
        }
      }
      GEOSGeom_destroy_r(context, g2);
    }
    GEOSGeom_destroy_r(context, g1);
  }
  destroy_context(context);
  return status;
#else
  return false;
#endif
}

extern "C" RUNTIME_EXPORT bool Geos_Wkb_Wkb_Predicate(
    int op,
    int arg1_type,
    int8_t* arg1_coords,
    int64_t arg1_coords_size,
    int32_t* arg1_meta1,
    int64_t arg1_meta1_size,
    int32_t* arg1_meta2,
    int64_t arg1_meta2_size,
    // TODO: add meta3 args to support generic geometries
    int32_t arg1_ic,
    int32_t arg1_srid_in,
    int32_t arg1_srid_out,
    int arg2_type,
    int8_t* arg2_coords,
    int64_t arg2_coords_size,
    int32_t* arg2_meta1,
    int64_t arg2_meta1_size,
    int32_t* arg2_meta2,
    int64_t arg2_meta2_size,
    // TODO: add meta3 args to support generic geometries
    int32_t arg2_ic,
    int32_t arg2_srid_in,
    int32_t arg2_srid_out,
    bool* result) {
#ifndef __CUDACC__
  size_t wkb1_size{};
  WkbUniquePtr wkb1_ptr(toWkb(&wkb1_size,
                              arg1_type,
                              arg1_coords,
                              arg1_coords_size,
                              arg1_meta1,
                              arg1_meta1_size,
                              arg1_meta2,
                              arg1_meta2_size,
                              arg1_ic,
                              arg1_srid_in,
                              arg1_srid_out,
                              nullptr));
  if (!wkb1_ptr) {
    return false;
  }
  size_t wkb2_size{};
  WkbUniquePtr wkb2_ptr(toWkb(&wkb2_size,
                              arg2_type,
                              arg2_coords,
                              arg2_coords_size,
                              arg2_meta1,
                              arg2_meta1_size,
                              arg2_meta2,
                              arg2_meta2_size,
                              arg2_ic,
                              arg2_srid_in,
                              arg2_srid_out,
                              nullptr));
  if (!wkb2_ptr) {
    return false;
  }
  auto status = false;
  auto context = create_context();
  if (!context) {
    return status;
  }
  auto* g1 = GEOSGeomFromWKB_buf_r(context, wkb1_ptr.get(), wkb1_size);
  if (g1) {
    auto* g2 = GEOSGeomFromWKB_buf_r(context, wkb2_ptr.get(), wkb2_size);
    if (g2) {
      if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kEQUALS) {
        if (arg1_ic != arg2_ic &&
            (arg1_ic == COMPRESSION_GEOINT32 || arg2_ic == COMPRESSION_GEOINT32)) {
          *result = GEOSEqualsExact_r(context, g1, g2, TOLERANCE_GEOINT32);
        } else {
          *result = GEOSEquals_r(context, g1, g2);
        }
        status = true;
      }
      GEOSGeom_destroy_r(context, g2);
    }
    GEOSGeom_destroy_r(context, g1);
  }
  destroy_context(context);
  return status;
#else
  return false;
#endif
}

extern "C" RUNTIME_EXPORT bool Geos_Wkb_double(
    int op,
    int arg1_type,
    int8_t* arg1_coords,
    int64_t arg1_coords_size,
    int32_t* arg1_meta1,
    int64_t arg1_meta1_size,
    int32_t* arg1_meta2,
    int64_t arg1_meta2_size,
    // TODO: add meta3 args to support generic geometries
    int32_t arg1_ic,
    int32_t arg1_srid_in,
    int32_t arg1_srid_out,
    double arg2,
    // TODO: add transform args
    int* result_type,
    int8_t** result_coords,
    int64_t* result_coords_size,
    int32_t** result_meta1,
    int64_t* result_meta1_size,
    int32_t** result_meta2,
    int64_t* result_meta2_size,
    // TODO: add support for output compression
    int32_t result_srid_out) {
#ifndef __CUDACC__
  int32_t best_planar_srid;
  int32_t* best_planar_srid_ptr = nullptr;
  if (arg1_srid_out == 4326 &&
      static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kBUFFER && arg2 != 0.0) {
    // Use the best (location-based) planar transform to project 4326 argument before
    // running geos operation, back-project the result of the operation to 4326
    best_planar_srid_ptr = &best_planar_srid;
  }
  size_t wkb_size{};
  WkbUniquePtr wkb_ptr(toWkb(&wkb_size,
                             arg1_type,
                             arg1_coords,
                             arg1_coords_size,
                             arg1_meta1,
                             arg1_meta1_size,
                             arg1_meta2,
                             arg1_meta2_size,
                             arg1_ic,
                             arg1_srid_in,
                             arg1_srid_out,
                             best_planar_srid_ptr));
  if (!wkb_ptr) {
    return false;
  }
  auto status = false;
  auto context = create_context();
  if (!context) {
    return status;
  }
  auto* g1 = GEOSGeomFromWKB_buf_r(context, wkb_ptr.get(), wkb_size);
  if (g1) {
    GEOSGeometry* g = nullptr;
    if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kBUFFER) {
      if (arg2 != 0.0) {
        int quadsegs = 8;  // default
        g = GEOSBuffer_r(context, g1, arg2, quadsegs);
      } else {
        g = GEOSGeom_clone_r(context, g1);
      }
    } else if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kCONCAVEHULL) {
#if (GEOS_VERSION_MAJOR > 3) || (GEOS_VERSION_MAJOR == 3 && GEOS_VERSION_MINOR >= 11)
      constexpr bool allow_holes = false;
      g = GEOSConcaveHull_r(context, g1, arg2, allow_holes);
#endif
    } else if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kCONVEXHULL) {
      g = GEOSConvexHull_r(context, g1);
    }
    g = postprocess(context, g);
    if (g) {
      size_t wkb_size = 0ULL;
      WkbUniquePtr wkb_unique_ptr(GEOSGeomToWKB_buf_r(context, g, &wkb_size));
      if (wkb_unique_ptr.get() && wkb_size) {
        // Back-project the result from planar to 4326 if necessary
        status = fromWkb(wkb_unique_ptr.get(),
                         wkb_size,
                         result_type,
                         result_coords,
                         result_coords_size,
                         result_meta1,
                         result_meta1_size,
                         result_meta2,
                         result_meta2_size,
                         /* result_srid_in = */ arg1_srid_out,
                         result_srid_out,
                         best_planar_srid_ptr);
      }
      GEOSGeom_destroy_r(context, g);
    }
    GEOSGeom_destroy_r(context, g1);
  }
  destroy_context(context);
  return status;
#else
  return false;
#endif
}

extern "C" RUNTIME_EXPORT bool Geos_Wkb(
    int op,
    int arg_type,
    int8_t* arg_coords,
    int64_t arg_coords_size,
    int32_t* arg_meta1,
    int64_t arg_meta1_size,
    int32_t* arg_meta2,
    int64_t arg_meta2_size,
    // TODO: add meta3 args to support generic geometries
    int32_t arg_ic,
    int32_t arg_srid_in,
    int32_t arg_srid_out,
    bool* result) {
#ifndef __CUDACC__
  if (!result) {
    return false;
  }
  size_t wkb_size{};
  WkbUniquePtr wkb_ptr(toWkb(&wkb_size,
                             arg_type,
                             arg_coords,
                             arg_coords_size,
                             arg_meta1,
                             arg_meta1_size,
                             arg_meta2,
                             arg_meta2_size,
                             arg_ic,
                             arg_srid_in,
                             arg_srid_out,
                             nullptr));
  if (!wkb_ptr) {
    return false;
  }
  bool status = false;
  auto context = create_context();
  if (!context) {
    return status;
  }
  auto* g1 = GEOSGeomFromWKB_buf_r(context, wkb_ptr.get(), wkb_size);
  if (g1) {
    if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kISEMPTY) {
      *result = GEOSisEmpty_r(context, g1);
      status = true;
    } else if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kISVALID) {
      *result = GEOSisValid_r(context, g1);
      status = true;
    }
    GEOSGeom_destroy_r(context, g1);
  }
  destroy_context(context);
  return status;
#else
  return false;
#endif
}

#endif
