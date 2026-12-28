/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifdef ENABLE_GEOS

#ifndef __CUDACC__

#include <cstdarg>
#include <cmath>
#include <cstring>
#include <mutex>

#ifdef NO_BOOST
#define SUPPRESS_NULL_LOGGER_DEPRECATION_WARNINGS
#endif

#include "Geospatial/Compression.h"
#include "Geospatial/Types.h"
#include "QueryEngine/GeosRuntime.h"
#include "QueryEngine/WKB.h"
#include "Shared/InlineNullValues.h"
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

// NULL-input propagation markers for the Geos_Wkb* entry points (Phase 3.2).
// Constructors: a null coords pointer is the detected null downstream
// (codegenIsNull checks the leading buffer lv against nullptr, and the
// result-set geo target passes a null datum through), while the inline-null
// int size lets chained native geo operators — which key null detection on
// the coords-size lv — propagate NULL through constructor chains.
void set_null_geo_result(int32_t* result_type,
                         int8_t** result_coords,
                         int64_t* result_coords_size,
                         int32_t** result_meta1,
                         int64_t* result_meta1_size,
                         int32_t** result_meta2,
                         int64_t* result_meta2_size) {
  if (result_type) {
    *result_type = -1;
  }
  if (result_coords) {
    *result_coords = nullptr;
  }
  if (result_coords_size) {
    *result_coords_size = static_cast<int64_t>(NULL_INT);
  }
  if (result_meta1) {
    *result_meta1 = nullptr;
  }
  if (result_meta1_size) {
    *result_meta1_size = static_cast<int64_t>(NULL_INT);
  }
  if (result_meta2) {
    *result_meta2 = nullptr;
  }
  if (result_meta2_size) {
    *result_meta2_size = static_cast<int64_t>(NULL_INT);
  }
}

// Predicates: NULL_BOOLEAN is the engine's three-valued-logic sentinel —
// codegenIsNull detects it, toBool() maps it to false (rows filter out), and
// the logical_and/or/not runtime helpers carry it through Boolean algebra.
void set_null_geo_predicate_result(bool* result) {
  *reinterpret_cast<int8_t*>(result) = static_cast<int8_t>(NULL_BOOLEAN);
}

// Scalar arg null probe. Nullable trailing scalars (buffer distance,
// ring/member index, affine coefficients, envelope bounds) codegen as a
// plain double load with no pre-call null check, so a NULL arrives as the
// NULL_DOUBLE sentinel. The stored null-geo coord pair carries
// {NULL_ARRAY_DOUBLE, NULL_DOUBLE}, and accessors over a null row leak
// those as values, so either sentinel marks a null scalar.
bool is_null_scalar_arg(const double v) {
  return v == NULL_DOUBLE || v == NULL_ARRAY_DOUBLE;
}

// Emit the null result in the encoding the declared output type expects.
// POINT is a fixed-size column whose native null encoding is the sentinel
// coord pair, not a null pointer — consumers (accessors like ST_X,
// predicates via is_null_geo_input) load coords eagerly and would
// dereference a null pointer. Every other declared type detects null via
// the null coords pointer + inline-null sizes. Returns false on alloc
// failure so the caller surfaces the usual error status.
bool set_null_geo_result_for_declared(const int32_t declared_type,
                                      int32_t* result_type,
                                      int8_t** result_coords,
                                      int64_t* result_coords_size,
                                      int32_t** result_meta1,
                                      int64_t* result_meta1_size,
                                      int32_t** result_meta2,
                                      int64_t* result_meta2_size) {
  if (declared_type == static_cast<int32_t>(kPOINT)) {
    auto* buf = static_cast<double*>(malloc(2 * sizeof(double)));
    if (!buf) {
      return false;
    }
    buf[0] = NULL_ARRAY_DOUBLE;
    buf[1] = NULL_DOUBLE;
    *result_type = static_cast<int32_t>(kPOINT);
    *result_coords = reinterpret_cast<int8_t*>(buf);
    *result_coords_size = 2 * sizeof(double);
    *result_meta1 = nullptr;
    *result_meta1_size = 0;
    *result_meta2 = nullptr;
    *result_meta2_size = 0;
    return true;
  }
  set_null_geo_result(result_type,
                      result_coords,
                      result_coords_size,
                      result_meta1,
                      result_meta1_size,
                      result_meta2,
                      result_meta2_size);
  return true;
}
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
    int32_t result_srid_out,
    int32_t declared_type) {
#ifndef __CUDACC__
  // Get the result geo
  // What if intersection is not a POLYGON? POINT? LINESTRING, MULTIPOLYGON?
  // What if intersection is empty? Return null buffer pointers? Return false?
  // What if geos fails?

  // NULL in -> NULL out: either operand null produces a null row rather than
  // materializing garbage or failing the query.
  if (is_null_geo_input(
          arg1_type, arg1_coords, arg1_coords_size, arg1_ic) ||
      is_null_geo_input(
          arg2_type, arg2_coords, arg2_coords_size, arg2_ic)) {
    set_null_geo_result(result_type,
                        result_coords,
                        result_coords_size,
                        result_meta1,
                        result_meta1_size,
                        result_meta2,
                        result_meta2_size);
    return true;
  }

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
      if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kINTERSECTION) {
        g = GEOSIntersection_r(context, g1, g2);
      } else if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kDIFFERENCE) {
        g = GEOSDifference_r(context, g1, g2);
      } else if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kUNION) {
        g = GEOSUnion_r(context, g1, g2);
      } else if (static_cast<GeoBase::GeoOp>(op) ==
                 GeoBase::GeoOp::kSYMDIFFERENCE) {
        g = GEOSSymDifference_r(context, g1, g2);
      } else if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kCOLLECT) {
        // Binary ST_Collect(a, b): same-family inputs -> flat MULTI* of that
        // family (multi args contribute their children; nested collections
        // are not representable). Mixed families would need
        // GEOMETRYCOLLECTION — the translator rejects them upstream, and
        // the defense here is a failed status (controlled error).
        const auto family_of = [](int geos_type) -> int {
          switch (geos_type) {
            case GEOS_POINT:
            case GEOS_MULTIPOINT:
              return GEOS_MULTIPOINT;
            case GEOS_LINESTRING:
            case GEOS_MULTILINESTRING:
              return GEOS_MULTILINESTRING;
            case GEOS_POLYGON:
            case GEOS_MULTIPOLYGON:
              return GEOS_MULTIPOLYGON;
            default:
              return GEOS_GEOMETRYCOLLECTION;
          }
        };
        const int coll_type = family_of(GEOSGeomTypeId_r(context, g1));
        if (coll_type == GEOS_GEOMETRYCOLLECTION ||
            family_of(GEOSGeomTypeId_r(context, g2)) != coll_type) {
          g = nullptr;
        } else {
          std::vector<GEOSGeometry*> parts;
          for (GEOSGeometry* gi : {g1, g2}) {
            if (GEOSGeomTypeId_r(context, gi) == coll_type) {
              const int n = GEOSGetNumGeometries_r(context, gi);
              for (int k = 0; k < n; ++k) {
                parts.push_back(GEOSGeom_clone_r(
                    context, GEOSGetGeometryN_r(context, gi, k)));
              }
            } else {
              parts.push_back(GEOSGeom_clone_r(context, gi));
            }
          }
          bool parts_ok = true;
          for (auto* p : parts) {
            parts_ok &= (p != nullptr);
          }
          if (parts_ok) {
            g = GEOSGeom_createCollection_r(
                context, coll_type, parts.data(), parts.size());
          }
          if (!g) {
            for (auto* p : parts) {
              if (p) {
                GEOSGeom_destroy_r(context, p);
              }
            }
          }
        }
      }
      // postprocess() buffers non-polygon results into polygon
      // approximations — correct for the polygon-family set ops, wrong for
      // COLLECT's point/line family outputs (op_bypasses_postprocess is not
      // visible this early in the file; inline the same condition).
      if (static_cast<GeoBase::GeoOp>(op) != GeoBase::GeoOp::kCOLLECT) {
        g = postprocess(context, g);
      }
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
                           best_planar_srid_ptr,
                           declared_type);
        }
        GEOSGeom_destroy_r(context, g);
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

// Scalar-args -> geo ctor: kMAKEENVELOPE emits the axis-aligned polygon
// ring (sw,se,ne,nw,sw) directly as WKB — no GEOS call needed.
extern "C" RUNTIME_EXPORT bool Geos_4d(
    int32_t op,
    double arg1,
    double arg2,
    double arg3,
    double arg4,
    int32_t arg_srid_in,
    int32_t* result_type,
    int8_t** result_coords,
    int64_t* result_coords_size,
    int32_t** result_meta1,
    int64_t* result_meta1_size,
    int32_t** result_meta2,
    int64_t* result_meta2_size,
    int32_t result_srid_out,
    int32_t declared_type) {
#ifndef __CUDACC__
  if (static_cast<GeoBase::GeoOp>(op) != GeoBase::GeoOp::kMAKEENVELOPE) {
    return false;
  }
  // NULL bound (e.g. MIN over an all-null group) -> null envelope.
  if (is_null_scalar_arg(arg1) || is_null_scalar_arg(arg2) ||
      is_null_scalar_arg(arg3) || is_null_scalar_arg(arg4)) {
    set_null_geo_result(result_type,
                        result_coords,
                        result_coords_size,
                        result_meta1,
                        result_meta1_size,
                        result_meta2,
                        result_meta2_size);
    return true;
  }
  uint8_t wkb[1 + 4 + 4 + 4 + 5 * 2 * 8];
  uint8_t* p = wkb;
  const auto put_u32 = [&p](uint32_t v) {
    std::memcpy(p, &v, 4);
    p += 4;
  };
  const auto put_d = [&p](double v) {
    std::memcpy(p, &v, 8);
    p += 8;
  };
  *p++ = 1;    // little-endian
  put_u32(3);  // wkbPolygon
  put_u32(1);  // num rings
  put_u32(5);  // ring vertex count
  const double xs[5] = {arg1, arg3, arg3, arg1, arg1};
  const double ys[5] = {arg2, arg2, arg4, arg4, arg2};
  for (int i = 0; i < 5; ++i) {
    put_d(xs[i]);
    put_d(ys[i]);
  }
  return fromWkb(wkb,
                 sizeof(wkb),
                 result_type,
                 result_coords,
                 result_coords_size,
                 result_meta1,
                 result_meta1_size,
                 result_meta2,
                 result_meta2_size,
                 /* result_srid_in = */ arg_srid_in,
                 result_srid_out,
                 /* best_planar_srid_ptr = */ nullptr,
                 declared_type);
#else
  return false;
#endif
}

extern "C" RUNTIME_EXPORT bool Geos_Wkb_Wkb_RelatePattern(
    int op,
    int arg1_type,
    int8_t* arg1_coords,
    int64_t arg1_coords_size,
    int32_t* arg1_meta1,
    int64_t arg1_meta1_size,
    int32_t* arg1_meta2,
    int64_t arg1_meta2_size,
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
    int32_t arg2_ic,
    int32_t arg2_srid_in,
    int32_t arg2_srid_out,
    int8_t* pattern,
    bool* result) {
#ifndef __CUDACC__
  // NULL in -> NULL out: a null geo arg or a null pattern yields a null
  // predicate row rather than an error.
  if (is_null_geo_input(
          arg1_type, arg1_coords, arg1_coords_size, arg1_ic) ||
      is_null_geo_input(
          arg2_type, arg2_coords, arg2_coords_size, arg2_ic) ||
      !pattern) {
    set_null_geo_predicate_result(result);
    return true;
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
  auto* g2 = GEOSGeomFromWKB_buf_r(context, wkb2_ptr.get(), wkb2_size);
  if (g1 && g2) {
    const char match =
        GEOSRelatePattern_r(context, g1, g2, reinterpret_cast<const char*>(pattern));
    if (match == 0 || match == 1) {
      *result = (match == 1);
      status = true;
    }
    // match == 2 (exception in GEOS) falls through as status=false
  }
  if (g1) {
    GEOSGeom_destroy_r(context, g1);
  }
  if (g2) {
    GEOSGeom_destroy_r(context, g2);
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
  if (is_null_geo_input(
          arg1_type, arg1_coords, arg1_coords_size, arg1_ic) ||
      is_null_geo_input(
          arg2_type, arg2_coords, arg2_coords_size, arg2_ic)) {
    set_null_geo_predicate_result(result);
    return true;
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

// geo x geo -> scalar (double) ops. Null inputs write the engine's
// NULL_DOUBLE sentinel and return success — same contract as the
// predicate entry's NULL_BOOLEAN.
extern "C" RUNTIME_EXPORT bool Geos_Wkb_Wkb_Scalar(
    int op,
    int arg1_type,
    int8_t* arg1_coords,
    int64_t arg1_coords_size,
    int32_t* arg1_meta1,
    int64_t arg1_meta1_size,
    int32_t* arg1_meta2,
    int64_t arg1_meta2_size,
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
    int32_t arg2_ic,
    int32_t arg2_srid_in,
    int32_t arg2_srid_out,
    double* result) {
#ifndef __CUDACC__
  if (is_null_geo_input(
          arg1_type, arg1_coords, arg1_coords_size, arg1_ic) ||
      is_null_geo_input(
          arg2_type, arg2_coords, arg2_coords_size, arg2_ic)) {
    *result = NULL_DOUBLE;
    return true;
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
      if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kLINELOCATEPOINT) {
        // PostGIS: fraction [0,1] of line length where the point's nearest
        // on-line location lies. GEOSProjectNormalized is exactly that.
        // Strict type contract matches PostGIS: LINESTRING x POINT only.
        if (GEOSGeomTypeId_r(context, g1) == GEOS_LINESTRING &&
            GEOSGeomTypeId_r(context, g2) == GEOS_POINT) {
          const auto fraction = GEOSProjectNormalized_r(context, g1, g2);
          if (fraction >= 0.0 && fraction <= 1.0) {
            *result = fraction;
            status = true;
          }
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

namespace {

// Affine/snap coordinate transforms ride GEOSGeom_transformXY (GEOS 3.11+).
// The callbacks return 1 on success per the GEOS API contract.

struct AffineParams {
  double a, b, c, d;
};

// Full 2D affine (PostGIS ST_Affine): params are (a,b,c,d,e,f) packed as
// a=x-scale/b=y-shear terms in matrix order:
//   x' = a*x + b*y + c
//   y' = d*x + e*y + f
struct Affine6Params {
  double a, b, c, d, e, f;
};

int transform_affine6_cb(double* x, double* y, void* userdata) {
  const auto* p = static_cast<const Affine6Params*>(userdata);
  const double inx = *x, iny = *y;
  *x = p->a * inx + p->b * iny + p->c;
  *y = p->d * inx + p->e * iny + p->f;
  return 1;
}

int transform_rotate_cb(double* x, double* y, void* userdata) {
  const auto* p = static_cast<const AffineParams*>(userdata);
  const double inx = *x, iny = *y;
  *x = inx * p->a - iny * p->b;
  *y = inx * p->b + iny * p->a;
  return 1;
}

int transform_translate_scale_cb(double* x, double* y, void* userdata) {
  const auto* p = static_cast<const AffineParams*>(userdata);
  *x = *x * p->a + p->c;
  *y = *y * p->b + p->d;
  return 1;
}

int transform_snap_cb(double* x, double* y, void* userdata) {
  const auto* p = static_cast<const AffineParams*>(userdata);
  *x = std::round(*x / p->a) * p->a;
  *y = std::round(*y / p->a) * p->a;
  return 1;
}

// Normalize a GEOS result into a type heavydb's columnar WKB import can
// store. GEOS freely returns GEOMETRYCOLLECTION (Polygonize always,
// MakeValid/UnaryUnion on mixed input) which the import factory cannot
// represent; extract same-family members into the declared multi type.
// LineMerge may collapse a MULTILINESTRING input to a single LINESTRING —
// rewrap so the declared multi output type holds.
GEOSGeometry* coerce_to_declared_type(GEOSContextHandle_t context,
                                      GEOSGeometry* g,
                                      const int32_t declared_type) {
  if (!g) {
    return g;
  }
  const auto tid = GEOSGeomTypeId_r(context, g);
  int target_collection = -1, target_member = -1;
  if (declared_type == kMULTIPOLYGON && tid == GEOS_GEOMETRYCOLLECTION) {
    target_collection = GEOS_MULTIPOLYGON;
    target_member = GEOS_POLYGON;
  } else if (declared_type == kMULTILINESTRING && tid == GEOS_LINESTRING) {
    GEOSGeometry* lines[] = {g};
    return GEOSGeom_createCollection_r(context, GEOS_MULTILINESTRING, lines, 1);
  }
  if (target_collection < 0) {
    return g;
  }
  const auto n = GEOSGetNumGeometries_r(context, g);
  std::vector<GEOSGeometry*> members;
  for (int i = 0; i < n; i++) {
    const auto* sub = GEOSGetGeometryN_r(context, g, i);
    if (sub && GEOSGeomTypeId_r(context, sub) == target_member) {
      members.push_back(GEOSGeom_clone_r(context, sub));
    }
  }
  auto* wrapped = GEOSGeom_createCollection_r(
      context, target_collection, members.data(), members.size());
  GEOSGeom_destroy_r(context, g);
  return wrapped;
}

// ST_CollectionExtract(geom, type): gather members of the requested type
// (1=POINT, 2=LINESTRING, 3=POLYGON) into the matching multi collection;
// type 0 is the unary-form sentinel (arg2's dummy-double slot) mapping to
// PostGIS's 1-arg default of 3. Single matching input wraps into a
// multi-of-1; non-matching input/members yield the empty multi.
GEOSGeometry* extract_collection_members(GEOSContextHandle_t context,
                                       GEOSGeometry* g1,
                                       const int type) {
  int member_tid, multi_tid;
  switch (type) {
    case 0:  // unary-arity form: dummy scalar slot, default is polygon
    case 3:
      member_tid = GEOS_POLYGON;
      multi_tid = GEOS_MULTIPOLYGON;
      break;
    case 1:
      member_tid = GEOS_POINT;
      multi_tid = GEOS_MULTIPOINT;
      break;
    case 2:
      member_tid = GEOS_LINESTRING;
      multi_tid = GEOS_MULTILINESTRING;
      break;
    default:
      return nullptr;
  }
  const auto tid = GEOSGeomTypeId_r(context, g1);
  if (tid == multi_tid) {
    return GEOSGeom_clone_r(context, g1);
  }
  std::vector<GEOSGeometry*> members;
  if (tid == member_tid) {
    members.push_back(GEOSGeom_clone_r(context, g1));
  } else if (tid == GEOS_MULTIPOINT || tid == GEOS_MULTILINESTRING ||
             tid == GEOS_MULTIPOLYGON || tid == GEOS_GEOMETRYCOLLECTION) {
    const auto n = GEOSGetNumGeometries_r(context, g1);
    for (int i = 0; i < n; i++) {
      const auto* sub = GEOSGetGeometryN_r(context, g1, i);
      if (sub && GEOSGeomTypeId_r(context, sub) == member_tid) {
        members.push_back(GEOSGeom_clone_r(context, sub));
      }
    }
  }
  return GEOSGeom_createCollection_r(
      context, multi_tid, members.data(), members.size());
}

// ops that preserve the input geometry type (affine transforms, snap) — or
// yield non-polygon types by design (boundary, rings) — must not pass through
// postprocess(), which buffers non-polygon results into polygon approximations
bool op_bypasses_postprocess(const int op) {
  const auto geoop = static_cast<GeoBase::GeoOp>(op);
  switch (geoop) {
    case GeoBase::GeoOp::kBOUNDARY:
    case GeoBase::GeoOp::kENVELOPE:
    case GeoBase::GeoOp::kEXTERIORRING:
    case GeoBase::GeoOp::kINTERIORRINGN:
    case GeoBase::GeoOp::kROTATE:
    case GeoBase::GeoOp::kSNAPTOGRID:
    case GeoBase::GeoOp::kTRANSLATE:
    case GeoBase::GeoOp::kSCALE:
    case GeoBase::GeoOp::kAFFINE:
    case GeoBase::GeoOp::kMAKEVALID:
    case GeoBase::GeoOp::kUNARYUNION:
    case GeoBase::GeoOp::kLINEMERGE:
    case GeoBase::GeoOp::kPOLYGONIZE:
    case GeoBase::GeoOp::kGEOMETRYN:
    case GeoBase::GeoOp::kCOLLECTIONEXTRACT:
    case GeoBase::GeoOp::kREVERSE:
    case GeoBase::GeoOp::kCOLLECT:
      return true;
    default:
      return false;
  }
}

GEOSGeometry* make_expanded_envelope(GEOSContextHandle_t context,
                                     const GEOSGeometry* g1,
                                     const double delta) {
  double xmin = 0.0, ymin = 0.0, xmax = 0.0, ymax = 0.0;
  if (!GEOSGeom_getXMin_r(context, g1, &xmin) ||
      !GEOSGeom_getXMax_r(context, g1, &xmax) ||
      !GEOSGeom_getYMin_r(context, g1, &ymin) ||
      !GEOSGeom_getYMax_r(context, g1, &ymax)) {
    return nullptr;
  }
  xmin -= delta;
  xmax += delta;
  ymin -= delta;
  ymax += delta;
  try {
    auto* cs = GEOSCoordSeq_create_r(context, 5, 2);
    if (!cs) {
      return nullptr;
    }
    const double xs[5] = {xmin, xmax, xmax, xmin, xmin};
    const double ys[5] = {ymin, ymin, ymax, ymax, ymin};
    for (int i = 0; i < 5; ++i) {
      GEOSCoordSeq_setX_r(context, cs, i, xs[i]);
      GEOSCoordSeq_setY_r(context, cs, i, ys[i]);
    }
    auto* ring = GEOSGeom_createLinearRing_r(context, cs);
    if (!ring) {
      return nullptr;
    }
    return GEOSGeom_createPolygon_r(context, ring, nullptr, 0);
  } catch (...) {
    // createLinearRing can throw GEOSException for degenerate boxes
    // (negative deltas past collapse); treat as null result.
    return nullptr;
  }
}

}  // namespace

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
    int32_t result_srid_out,
    int32_t declared_type) {
#ifndef __CUDACC__
  // NULL in -> NULL out: the geo arg is probed by is_null_geo_input and
  // the trailing scalar by sentinel. A null scalar must not reach GEOS —
  // NULL_DOUBLE is DBL_MIN, which ST_Buffer would take as a real distance
  // (degenerate polygon instead of NULL) and the index ops would
  // static_cast to an unchecked ring/member index.
  if (is_null_geo_input(arg1_type, arg1_coords, arg1_coords_size, arg1_ic) ||
      is_null_scalar_arg(arg2)) {
    return set_null_geo_result_for_declared(declared_type,
                                            result_type,
                                            result_coords,
                                            result_coords_size,
                                            result_meta1,
                                            result_meta1_size,
                                            result_meta2,
                                            result_meta2_size);
  }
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
    } else if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kBOUNDARY) {
      g = GEOSBoundary_r(context, g1);
    } else if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kPOINTONSURFACE) {
      g = GEOSPointOnSurface_r(context, g1);
    } else if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kENVELOPE) {
      g = GEOSEnvelope_r(context, g1);
    } else if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kEXTERIORRING) {
      // returns a borrowed reference — clone before the owner is destroyed
      g = GEOSGeom_clone_r(context, GEOSGetExteriorRing_r(context, g1));
    } else if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kINTERIORRINGN) {
      // PostGIS N is 1-indexed, GEOS index is 0-based. Bound-checked
      // explicitly: GEOS' interior-ring accessor is an unchecked index into
      // the holes array, so an out-of-range N is UB rather than a null
      // return. The miss leaves g null -> SQL NULL below (PostGIS
      // semantics for a missing ring).
      const auto n = static_cast<int>(arg2);
      if (n >= 1 && n <= GEOSGetNumInteriorRings_r(context, g1)) {
        g = GEOSGeom_clone_r(
            context, GEOSGetInteriorRingN_r(context, g1, n - 1));
      }
    } else if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kSIMPLIFY) {
      g = GEOSSimplify_r(context, g1, arg2);
    } else if (static_cast<GeoBase::GeoOp>(op) ==
               GeoBase::GeoOp::kSIMPLIFYPRESERVETOPOLOGY) {
      g = GEOSTopologyPreserveSimplify_r(context, g1, arg2);
    } else if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kROTATE) {
      // counterclockwise rotation about the origin, radians (PostGIS-aligned)
      AffineParams p{std::cos(arg2), std::sin(arg2), 0.0, 0.0};
      g = GEOSGeom_transformXY_r(context, g1, transform_rotate_cb, &p);
    } else if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kSNAPTOGRID) {
      if (arg2 == 0.0) {
        g = GEOSGeom_clone_r(context, g1);
      } else {
        AffineParams p{arg2, 0.0, 0.0, 0.0};
        g = GEOSGeom_transformXY_r(context, g1, transform_snap_cb, &p);
      }
    } else if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kEXPAND) {
      g = make_expanded_envelope(context, g1, arg2);
    } else if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kMAKEVALID) {
      g = coerce_to_declared_type(
          context, GEOSMakeValid_r(context, g1), kMULTIPOLYGON);
    } else if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kUNARYUNION) {
      g = coerce_to_declared_type(
          context, GEOSUnaryUnion_r(context, g1), kMULTIPOLYGON);
    } else if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kLINEMERGE) {
      g = coerce_to_declared_type(
          context, GEOSLineMerge_r(context, g1), arg1_type);
    } else if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kPOLYGONIZE) {
      const GEOSGeometry* linework[] = {g1};
      g = coerce_to_declared_type(
          context, GEOSPolygonize_r(context, linework, 1), kMULTIPOLYGON);
    } else if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kREVERSE) {
      g = GEOSReverse_r(context, g1);
    } else if (static_cast<GeoBase::GeoOp>(op) ==
               GeoBase::GeoOp::kLINEINTERPOLATEPOINT) {
      // PostGIS fraction semantics == GEOS normalized distance
      g = GEOSInterpolateNormalized_r(context, g1, arg2);
    } else if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kGEOMETRYN) {
      // 1-based member index (PostGIS). Singles return themselves at n=1 —
      // handled explicitly because GEOSGetGeometryN only indexes real
      // collections (ids >= GEOS_MULTIPOINT). An out-of-range index leaves
      // g null -> SQL NULL below (PostGIS semantics); the null encoding
      // bypasses WKB import, which could not represent an absent member
      // anyway.
      const auto n = static_cast<int>(arg2);
      if (n >= 1) {
        if (GEOSGeomTypeId_r(context, g1) < GEOS_MULTIPOINT) {
          if (n == 1) {
            g = GEOSGeom_clone_r(context, g1);
          }
        } else if (n <= GEOSGetNumGeometries_r(context, g1)) {
          // Bound-checked explicitly: GEOSGetGeometryN has UB (segfault)
          // on out-of-range indices rather than returning null.
          const auto* sub = GEOSGetGeometryN_r(context, g1, n - 1);
          if (sub) {
            g = GEOSGeom_clone_r(context, sub);
          }
        }
      }
    } else if (static_cast<GeoBase::GeoOp>(op) ==
               GeoBase::GeoOp::kCOLLECTIONEXTRACT) {
      g = extract_collection_members(context, g1, static_cast<int>(arg2));
    }
    // postprocess() buffers any non-POINT/POLYGON/MULTIPOLYGON result into a
    // polygon approximation — correct for constructors declared
    // polygon-family, wrong for ops whose whole point is a non-polygon or
    // type-preserving result (Boundary -> linestring/multipoint, rings ->
    // linestring, affine transforms preserve the input type).
    if (!op_bypasses_postprocess(op)) {
      g = postprocess(context, g);
    }
    if (!g &&
        (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kGEOMETRYN ||
         static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kINTERIORRINGN)) {
      // Out-of-range member/ring index is SQL NULL (PostGIS), not a query
      // error — emit the declared type's null encoding.
      status = set_null_geo_result_for_declared(declared_type,
                                                result_type,
                                                result_coords,
                                                result_coords_size,
                                                result_meta1,
                                                result_meta1_size,
                                                result_meta2,
                                                result_meta2_size);
    } else if (g) {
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
                         best_planar_srid_ptr,
                         declared_type);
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

extern "C" RUNTIME_EXPORT bool Geos_Wkb_double_double(
    int op,
    int arg1_type,
    int8_t* arg1_coords,
    int64_t arg1_coords_size,
    int32_t* arg1_meta1,
    int64_t arg1_meta1_size,
    int32_t* arg1_meta2,
    int64_t arg1_meta2_size,
    int32_t arg1_ic,
    int32_t arg1_srid_in,
    int32_t arg1_srid_out,
    double arg2,
    double arg3,
    int* result_type,
    int8_t** result_coords,
    int64_t* result_coords_size,
    int32_t** result_meta1,
    int64_t* result_meta1_size,
    int32_t** result_meta2,
    int64_t* result_meta2_size,
    int32_t result_srid_out,
    int32_t declared_type) {
#ifndef __CUDACC__
  // NULL in -> NULL out, geo arg or either scalar arg.
  if (is_null_geo_input(arg1_type, arg1_coords, arg1_coords_size, arg1_ic) ||
      is_null_scalar_arg(arg2) || is_null_scalar_arg(arg3)) {
    return set_null_geo_result_for_declared(declared_type,
                                            result_type,
                                            result_coords,
                                            result_coords_size,
                                            result_meta1,
                                            result_meta1_size,
                                            result_meta2,
                                            result_meta2_size);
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
                             nullptr));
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
    if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kTRANSLATE) {
      AffineParams p{1.0, 1.0, arg2, arg3};
      g = GEOSGeom_transformXY_r(context, g1, transform_translate_scale_cb, &p);
    } else if (static_cast<GeoBase::GeoOp>(op) == GeoBase::GeoOp::kSCALE) {
      AffineParams p{arg2, arg3, 0.0, 0.0};
      g = GEOSGeom_transformXY_r(context, g1, transform_translate_scale_cb, &p);
    }
    if (!op_bypasses_postprocess(op)) {
      g = postprocess(context, g);
    }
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
                         nullptr,
                         declared_type);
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

extern "C" RUNTIME_EXPORT bool Geos_Wkb_affine(
    int op,
    int arg1_type,
    int8_t* arg1_coords,
    int64_t arg1_coords_size,
    int32_t* arg1_meta1,
    int64_t arg1_meta1_size,
    int32_t* arg1_meta2,
    int64_t arg1_meta2_size,
    int32_t arg1_ic,
    int32_t arg1_srid_in,
    int32_t arg1_srid_out,
    double a,
    double b,
    double c,
    double d,
    double e,
    double f,
    int* result_type,
    int8_t** result_coords,
    int64_t* result_coords_size,
    int32_t** result_meta1,
    int64_t* result_meta1_size,
    int32_t** result_meta2,
    int64_t* result_meta2_size,
    int32_t result_srid_out,
    int32_t declared_type) {
#ifndef __CUDACC__
  // NULL in -> NULL out, geo arg or any matrix coefficient.
  if (is_null_geo_input(arg1_type, arg1_coords, arg1_coords_size, arg1_ic) ||
      is_null_scalar_arg(a) || is_null_scalar_arg(b) ||
      is_null_scalar_arg(c) || is_null_scalar_arg(d) ||
      is_null_scalar_arg(e) || is_null_scalar_arg(f)) {
    return set_null_geo_result_for_declared(declared_type,
                                            result_type,
                                            result_coords,
                                            result_coords_size,
                                            result_meta1,
                                            result_meta1_size,
                                            result_meta2,
                                            result_meta2_size);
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
                             nullptr));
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
    Affine6Params p{a, b, c, d, e, f};
    GEOSGeometry* g =
        GEOSGeom_transformXY_r(context, g1, transform_affine6_cb, &p);
    if (!op_bypasses_postprocess(op)) {
      g = postprocess(context, g);
    }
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
                         nullptr,
                         declared_type);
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
  if (is_null_geo_input(arg_type, arg_coords, arg_coords_size, arg_ic)) {
    set_null_geo_predicate_result(result);
    return true;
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
