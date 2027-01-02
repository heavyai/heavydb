/*
 * SPDX-FileCopyrightText: Copyright (c) 2018-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "Geospatial/Compression.h"
#include "Geospatial/CompressionRuntime.h"
#include "Geospatial/Types.h"
#include "Geospatial/Utm.h"

#ifndef __CUDACC__
#include <iomanip>
#include <string>
#include "Shared/likely.h"
#else
#define LIKELY
#define UNLIKELY
#endif

#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type-c-linkage"
#endif

// #define DEBUG_STMT(x) x;
#define DEBUG_STMT(x)

namespace {
struct CoordData {
  int8_t* ptr{nullptr};
  int64_t size{0};
};
}  // namespace

// Adjustable tolerance, determined by compression mode.
// The criteria is to still recognize a compressed+decompressed number.
// For example 1.0 longitude compressed with GEOINT32 and then decompressed
// comes back as 0.99999994086101651, which is still within GEOINT32
// tolerance val 0.0000001
DEVICE ALWAYS_INLINE double tol(int32_t ic) {
  if (ic == COMPRESSION_GEOINT32) {
    return TOLERANCE_GEOINT32;
  }
  return TOLERANCE_DEFAULT;
}

// Combine tolerances for two-component calculations
DEVICE ALWAYS_INLINE double tol(const int32_t ic1, const int32_t ic2) {
  return fmax(tol(ic1), tol(ic2));
}

DEVICE ALWAYS_INLINE bool tol_zero(const double x,
                                   const double tolerance = TOLERANCE_DEFAULT) {
  return (-tolerance <= x) && (x <= tolerance);
}

DEVICE ALWAYS_INLINE bool tol_eq(const double x,
                                 const double y,
                                 const double tolerance = TOLERANCE_DEFAULT) {
  auto diff = x - y;
  return (-tolerance <= diff) && (diff <= tolerance);
}

DEVICE ALWAYS_INLINE bool tol_le(const double x,
                                 const double y,
                                 const double tolerance = TOLERANCE_DEFAULT) {
  return x <= (y + tolerance);
}

DEVICE ALWAYS_INLINE bool tol_ge(const double x,
                                 const double y,
                                 const double tolerance = TOLERANCE_DEFAULT) {
  return (x + tolerance) >= y;
}

namespace {
enum Coords {
  None = 0,
  Y,  // 01
  X,  // 10
  XY  // 11
};

struct Point2D {
  double x{std::numeric_limits<double>::quiet_NaN()};
  double y{std::numeric_limits<double>::quiet_NaN()};
};
}  // namespace

// x_index is always of the x coordinate, y is assumed to be at x_index + 1.
template <Coords C>
DEVICE ALWAYS_INLINE double decompress_coord(const int8_t* data,
                                             const int32_t x_index,
                                             const int32_t ic) {
  static_assert(C == Coords::X || C == Coords::Y);
  const int32_t adjusted_index = x_index + (C == Coords::Y);
  if (ic == COMPRESSION_GEOINT32) {
    auto compressed_coords = reinterpret_cast<const int32_t*>(data);
    auto compressed_coord = compressed_coords[adjusted_index];
    if constexpr (C == Coords::X) {
      return Geospatial::decompress_longitude_coord_geoint32(compressed_coord);
    } else {
      return Geospatial::decompress_latitude_coord_geoint32(compressed_coord);
    }
  }
  auto double_coords = reinterpret_cast<const double*>(data);
  return double_coords[adjusted_index];
}

DEVICE ALWAYS_INLINE int32_t compression_unit_size(const int32_t ic) {
  if (ic == COMPRESSION_GEOINT32) {
    return 4;
  }
  return 8;
}

template <Coords C>
DEVICE ALWAYS_INLINE Point2D conv_4326_900913(const Point2D point) {
  Point2D retval;
  if constexpr (static_cast<bool>(C & Coords::X)) {
    retval.x = conv_4326_900913_x(point.x);
  }
  if constexpr (static_cast<bool>(C & Coords::Y)) {
    retval.y = conv_4326_900913_y(point.y);
  }
  return retval;
}

template <Coords C>
DEVICE ALWAYS_INLINE Point2D conv_4326_utm(const Point2D point, const int32_t utm_srid) {
  Point2D retval;
  Transform4326ToUTM const utm(utm_srid, point.x, point.y);
  if constexpr (static_cast<bool>(C & Coords::X)) {
    retval.x = utm.calculateX();
  }
  if constexpr (static_cast<bool>(C & Coords::Y)) {
    retval.y = utm.calculateY();
  }
  return retval;
}

template <Coords C>
DEVICE ALWAYS_INLINE Point2D conv_utm_4326(const Point2D point, const int32_t utm_srid) {
  Point2D retval;
  TransformUTMTo4326 const wgs84(utm_srid, point.x, point.y);
  if constexpr (static_cast<bool>(C & Coords::X)) {
    retval.x = wgs84.calculateX();
  }
  if constexpr (static_cast<bool>(C & Coords::Y)) {
    retval.y = wgs84.calculateY();
  }
  return retval;
}

// C = Coordinate(s) to calculate.
// isr = input SRID
// osr = output SRID
// return: Point2D where only the coordinates C are calculated.
template <Coords C>
DEVICE ALWAYS_INLINE Point2D transform_point(const Point2D point,
                                             const int32_t isr,
                                             const int32_t osr) {
  if (isr == osr || osr == 0) {
    return point;
  } else if (isr == 4326) {
    if (osr == 900913) {
      return conv_4326_900913<C>(point);  // WGS 84 --> Web Mercator
#ifdef ENABLE_UTM_TRANSFORM
    } else if (is_utm_srid(osr)) {
      return conv_4326_utm<C>(point, osr);  // WGS 84 --> UTM
    }
  } else if (is_utm_srid(isr)) {
    if (osr == 4326) {
      return conv_utm_4326<C>(point, osr);  // UTM --> WGS 84
#endif
    }
  }
#ifdef __CUDACC__
  return {};  // (NaN,NaN)
#else
  throw std::runtime_error("Unhandled geo transformation from " + std::to_string(isr) +
                           " to " + std::to_string(osr) + '.');
#endif
}

// Return false iff osr(x) depends only on isr(x), and same with y.
DEVICE ALWAYS_INLINE bool x_and_y_are_dependent(const int32_t isr, const int32_t osr) {
#ifdef ENABLE_UTM_TRANSFORM
  return isr != osr && (is_utm_srid(isr) || is_utm_srid(osr));
#else
  return false;
#endif
}

// Point2D accessor handling on-the-fly decompression and transforms.
// x_index is always of the x coordinate, y is assumed to be at x_index + 1.
DEVICE ALWAYS_INLINE Point2D get_point(const int8_t* data,
                                       const int32_t x_index,
                                       const int32_t ic,
                                       const int32_t isr,
                                       const int32_t osr) {
  Point2D const decompressed{decompress_coord<X>(data, x_index, ic),
                             decompress_coord<Y>(data, x_index, ic)};
  return transform_point<XY>(decompressed, isr, osr);
}

// Point2D accessor handling on-the-fly decompression and transforms for x or y.
// x_index is always of the x coordinate, y is assumed to be at x_index + 1.
template <Coords C>
DEVICE ALWAYS_INLINE Point2D coord(const int8_t* data,
                                   const int32_t x_index,
                                   const int32_t ic,
                                   const int32_t isr,
                                   const int32_t osr) {
  Point2D decompressed;
  static_assert(C == Coords::X || C == Coords::Y, "Use get_point() instead of XY.");
  if (x_and_y_are_dependent(isr, osr)) {
    decompressed = {decompress_coord<X>(data, x_index, ic),
                    decompress_coord<Y>(data, x_index, ic)};
  } else {
    if constexpr (C == Coords::X) {
      decompressed.x = decompress_coord<X>(data, x_index, ic);
    } else {
      decompressed.y = decompress_coord<Y>(data, x_index, ic);
    }
  }
  return transform_point<C>(decompressed, isr, osr);
}

// coord accessor for compressed coords at location index
DEVICE ALWAYS_INLINE int32_t compressed_coord(const int8_t* data, const int32_t index) {
  const auto compressed_coords = reinterpret_cast<const int32_t*>(data);
  return compressed_coords[index];
}

// Cartesian distance between points, squared
DEVICE ALWAYS_INLINE double distance_point_point_squared(double p1x,
                                                         double p1y,
                                                         double p2x,
                                                         double p2y) {
  auto x = p1x - p2x;
  auto y = p1y - p2y;
  auto x2 = x * x;
  auto y2 = y * y;
  // This used to snap d2 <= TOLERANCE_DEFAULT_SQUARED (1e-18) to 0 — the
  // measured cause of distances like (0,0)-(0,1e-9) reporting exactly 0
  // while PostGIS reports 1e-9. Sub-epsilon distance is a real
  // measurement, not contact; sqrt handles any d2 >= 0.
  return x2 + y2;
}

// Cartesian distance between points
DEVICE ALWAYS_INLINE double distance_point_point(double p1x,
                                                 double p1y,
                                                 double p2x,
                                                 double p2y) {
  auto d2 = distance_point_point_squared(p1x, p1y, p2x, p2y);
  return sqrt(d2);
}

// Cartesian distance between a point and a line segment
DEVICE
double distance_point_line(double px,
                           double py,
                           double l1x,
                           double l1y,
                           double l2x,
                           double l2y) {
  double length = distance_point_point(l1x, l1y, l2x, l2y);
  if (tol_zero(length)) {
    return distance_point_point(px, py, l1x, l1y);
  }

  // Find projection of point P onto the line segment AB:
  // Line containing that segment: A + k * (B - A)
  // Projection of point P onto the line touches it at
  //   k = dot(P-A,B-A) / length^2
  // AB segment is represented by k = [0,1]
  // Clamping k to [0,1] will give the shortest distance from P to AB segment
  double dotprod = (px - l1x) * (l2x - l1x) + (py - l1y) * (l2y - l1y);
  double k = dotprod / (length * length);
  k = fmax(0.0, fmin(1.0, k));
  double projx = l1x + k * (l2x - l1x);
  double projy = l1y + k * (l2y - l1y);
  return distance_point_point(px, py, projx, projy);
}

// Cartesian distance between a point and a line segment
DEVICE
double distance_point_line_squared(double px,
                                   double py,
                                   double l1x,
                                   double l1y,
                                   double l2x,
                                   double l2y) {
  double length = distance_point_point_squared(l1x, l1y, l2x, l2y);
  if (tol_zero(length, TOLERANCE_DEFAULT_SQUARED)) {
    return distance_point_point_squared(px, py, l1x, l1y);
  }

  // Find projection of point P onto the line segment AB:
  // Line containing that segment: A + k * (B - A)
  // Projection of point P onto the line touches it at
  //   k = dot(P-A,B-A) / length^2
  // AB segment is represented by k = [0,1]
  // Clamping k to [0,1] will give the shortest distance from P to AB segment
  double dotprod = (px - l1x) * (l2x - l1x) + (py - l1y) * (l2y - l1y);
  double k = dotprod / (length * length);
  k = fmax(0.0, fmin(1.0, k));
  double projx = l1x + k * (l2x - l1x);
  double projy = l1y + k * (l2y - l1y);
  return distance_point_point_squared(px, py, projx, projy);
}

// Given three colinear points p, q, r, the function checks if
// point q lies on line segment 'pr'
DEVICE ALWAYS_INLINE bool on_segment(double px,
                                     double py,
                                     double qx,
                                     double qy,
                                     double rx,
                                     double ry) {
  return (tol_le(qx, fmax(px, rx)) && tol_ge(qx, fmin(px, rx)) &&
          tol_le(qy, fmax(py, ry)) && tol_ge(qy, fmin(py, ry)));
}

// ---- Exact-sign escalation (Phase 4.1) ----
// These predicates historically SNAPPED to an answer inside tolerance bands
// (tol_zero/is_left with absolute 1e-9 or 0.003*|e|^2 relative epsilons).
// Corpus-measured consequence: a point 1e-9 inside an edge read as
// on-boundary (contains=FALSE, intersects=TRUE) and the yray vertex-touch
// check swallowed real crossings, losing strictly-interior points near
// vertices (PostGIS oracle: exact arithmetic, opposite answers).
// Now: tolerance remains only as a fast-path filter; inside the band the
// sign is recovered exactly via error-free transformations (TwoProdFMA +
// TwoSum folds). Everything is plain double arithmetic — device-safe,
// deterministic, no long double (collapses to double under nvcc anyway)
// and no library dependencies.

// Error term of s = a + b (Knuth TwoSum): a + b == s + err exactly.
DEVICE ALWAYS_INLINE double two_sum_err(const double a, const double b,
                                        const double s) {
  const double bp = s - a;
  return (a - (s - bp)) + (b - bp);
}

// Exact sign of a*b - c*d for double inputs.
// a*b == p1 + e1 and c*d == p2 + e2 exactly (fma), so
// a*b - c*d == (p1 - p2) + (e1 - e2) == s + es + e1 - e2 exactly.
// The four representable components {s, es, e1, -e2} are folded pairwise;
// the surviving head's sign is the true sign except in a ~2^-100 residual
// band where the deterministic tail decides.
DEVICE ALWAYS_INLINE int exact_sign_ad_minus_cd(const double a, const double b,
                                                const double c, const double d) {
  const double p1 = a * b;
  const double e1 = fma(a, b, -p1);
  const double p2 = c * d;
  const double e2 = fma(c, d, -p2);
  const double s = p1 - p2;
  const double es = two_sum_err(p1, -p2, s);
  // Fold the small terms: (r1, l1) = es + e1 exactly; (r2, l2) = r1 - e2.
  const double r1 = es + e1;
  const double l1 = two_sum_err(es, e1, r1);
  const double r2 = r1 - e2;
  const double l2 = two_sum_err(r1, -e2, r2);
  // value = s + r2 + l1 + l2 exactly. Head first:
  const double h = s + r2;
  const double lh = two_sum_err(s, r2, h);
  // |h| clears the tail bound -> certain; else fold the tail once more.
  const double tail = lh + l1 + l2;
  if (h != 0.0 && fabs(h) > fabs(tail)) {
    return (h > 0.0) ? 1 : -1;
  }
  const double v = h + tail;
  return (v > 0.0) - (v < 0.0);
}

// Error term of an exact difference: s = fl(a - b) satisfies
// a - b == s + err exactly (Shewchuk TwoDiff).
DEVICE ALWAYS_INLINE double two_diff_err(const double a, const double b,
                                         const double s) {
  const double bvirt = a - s;
  const double avirt = s + bvirt;
  const double bround = bvirt - b;
  const double around = a - avirt;
  return around + bround;
}

// Insert b into nonoverlapping expansion e (ascending magnitude). Every
// emitted component is disjoint in significance, so the leading component's
// sign is the expansion's sign.
DEVICE ALWAYS_INLINE int expansion_grow(double* e, const int n, const double b) {
  double q = b;
  int m = 0;
  for (int i = 0; i < n; i++) {
    const double qn = e[i] + q;
    const double lo = two_sum_err(e[i], q, qn);
    if (lo != 0.0) {
      e[m++] = lo;
    }
    q = qn;
  }
  if (q != 0.0) {
    e[m++] = q;
  }
  return m;
}

// Exact sign of (a1-a2)*(b1-b2) - (c1-c2)*(d1-d2) on double inputs.
// exact_sign_ad_minus_cd is exact only GIVEN its operands — the coordinate
// differences are themselves rounded, which loses the sign whenever the
// true determinant is ~1ulp of the operands (measured on decimal-grid edge
// cases: exactly-collinear points classified I/O instead of boundary).
// Here each difference is expanded hi+lo via TwoDiff and every product
// hi+lo via TwoProdFMA; all 16 limbs fold into a nonoverlapping expansion
// whose head sign is exact for any double inputs.
DEVICE ALWAYS_INLINE int cross_sign_exact8(const double a1, const double a2,
                                           const double b1, const double b2,
                                           const double c1, const double c2,
                                           const double d1, const double d2) {
  const double ad = a1 - a2, ae = two_diff_err(a1, a2, ad);
  const double bd = b1 - b2, be = two_diff_err(b1, b2, bd);
  const double cd = c1 - c2, ce = two_diff_err(c1, c2, cd);
  const double dd = d1 - d2, de = two_diff_err(d1, d2, dd);
  const double prod[8][3] = {{ad, bd, 1.0}, {ae, bd, 1.0},
                             {ad, be, 1.0}, {ae, be, 1.0},
                             {cd, dd, -1.0}, {ce, dd, -1.0},
                             {cd, de, -1.0}, {ce, de, -1.0}};
  double e[32];
  int n = 0;
  for (const auto& t : prod) {
    const double p = t[0] * t[1];
    n = expansion_grow(e, n, t[2] * p);
    const double pe = fma(t[0], t[1], -p);
    if (pe != 0.0) {
      n = expansion_grow(e, n, t[2] * pe);
    }
  }
  return n == 0 ? 0 : (e[n - 1] > 0.0 ? 1 : -1);
}

// Sign of a*b - c*d, exact for compressed (integer) inputs: operands are
// int32-valued coordinates so products fit int64 without rounding.
template <typename T>
DEVICE ALWAYS_INLINE int orientation_sign_exact(const T a, const T b, const T c,
                                                const T d) {
  if constexpr (std::is_floating_point<T>::value) {
    return exact_sign_ad_minus_cd(a, b, c, d);
  } else {
    const T v = a * b - c * d;
    return (v > T(0)) - (v < T(0));
  }
}

// Exact on-segment test: is (px,py) on the closed segment (e0,e1)?
// Boundary membership is an exact predicate — no tolerance. This single
// helper replaces THREE historical bug sites:
//  (1) the winding-number on-segment early-out was gated to
//      kIncludePointOnEdge only, so contains-mode never saw boundary
//      points on edges horizontal at py (pip.on_edge read TRUE);
//  (2) the xray covers impl asked tol_zero(distance_point_line) — a 1e-9
//      absolute snap that pulled strictly-exterior points onto the edge;
//  (3) both paths disagreed with each other (hole-edge contradiction).
template <typename T>
DEVICE ALWAYS_INLINE bool point_on_segment_exact(const T px, const T py,
                                                 const T e0x, const T e0y,
                                                 const T e1x, const T e1y) {
  const T ex = e1x - e0x;
  const T ey = e1y - e0y;
  const T dx = px - e0x;
  const T dy = py - e0y;
  if constexpr (std::is_floating_point<T>::value) {
    const T m2 = ex * ex + ey * ey;
    if (m2 <= T(0)) {
      return px == e0x && py == e0y;  // degenerate edge: coincident vertex only
    }
    if (cross_sign_exact8(e1x, e0x, py, e0y, px, e0x, e1y, e0y) != 0) {
      return false;  // ex*dy - dx*ey != 0 -> strictly off the line
    }
    const T dot = dx * ex + dy * ey;
    return dot >= T(0) && dot <= m2;
  } else {
    // Compressed int coords: differences reach 2^33 so every product here
    // (m2, the orientation determinant, dot) overflows int64 — the old code
    // wrapped and could report on-segment for strictly-off points or drop a
    // real boundary hit. The operands are exactly representable as doubles:
    // the orientation sign via the double expansion is exact, and dot/m2 in
    // double are only ambiguous at ulp level — ties land on the endpoints,
    // where both sides round identically.
    const double exd = (double)ex;
    const double eyd = (double)ey;
    const double m2d = exd * exd + eyd * eyd;
    if (m2d <= 0.0) {
      return px == e0x && py == e0y;  // degenerate edge: coincident vertex
    }
    const double dxd = (double)dx;
    const double dyd = (double)dy;
    if (exact_sign_ad_minus_cd(exd, dyd, dxd, eyd) != 0) {
      return false;  // ex*dy - dx*ey != 0 -> strictly off the line
    }
    const double dotd = dxd * exd + dyd * eyd;
    return dotd >= 0.0 && dotd <= m2d;
  }
}

DEVICE ALWAYS_INLINE int16_t
orientation(double px, double py, double qx, double qy, double rx, double ry) {
  auto val = ((qy - py) * (rx - qx) - (qx - px) * (ry - qy));
  int sgn;
  if (tol_zero(val)) {
    // Inside the tolerance band: recover the exact sign (Phase 4.1) rather
    // than snapping to colinear — a point 1e-9 off the line is strictly off.
    sgn = cross_sign_exact8(qy, py, rx, qx, qx, px, ry, qy);
  } else {
    sgn = (val > 0.0) - (val < 0.0);
  }
  if (sgn == 0) {
    return 0;  // Points p, q and r are colinear
  }
  if (sgn > 0) {
    return 1;  // Clockwise point orientation
  }
  return 2;  // Counterclockwise point orientation
}

// Cartesian intersection of two line segments l11-l12 and l21-l22
DEVICE
bool line_intersects_line(double l11x,
                          double l11y,
                          double l12x,
                          double l12y,
                          double l21x,
                          double l21y,
                          double l22x,
                          double l22y) {
  auto o1 = orientation(l11x, l11y, l12x, l12y, l21x, l21y);
  auto o2 = orientation(l11x, l11y, l12x, l12y, l22x, l22y);
  auto o3 = orientation(l21x, l21y, l22x, l22y, l11x, l11y);
  auto o4 = orientation(l21x, l21y, l22x, l22y, l12x, l12y);

  // General case
  if (o1 != o2 && o3 != o4) {
    return true;
  }

  // Special Cases
  // l11, l12 and l21 are colinear and l21 lies on segment l11-l12
  if (o1 == 0 && on_segment(l11x, l11y, l21x, l21y, l12x, l12y)) {
    return true;
  }

  // l11, l12 and l21 are colinear and l22 lies on segment l11-l12
  if (o2 == 0 && on_segment(l11x, l11y, l22x, l22y, l12x, l12y)) {
    return true;
  }

  // l21, l22 and l11 are colinear and l11 lies on segment l21-l22
  if (o3 == 0 && on_segment(l21x, l21y, l11x, l11y, l22x, l22y)) {
    return true;
  }

  // l21, l22 and l12 are colinear and l12 lies on segment l21-l22
  if (o4 == 0 && on_segment(l21x, l21y, l12x, l12y, l22x, l22y)) {
    return true;
  }

  return false;
}

DEVICE
bool linestring_intersects_line(int8_t* l,
                                int32_t lnum_coords,
                                double l1x,
                                double l1y,
                                double l2x,
                                double l2y,
                                int32_t ic1,
                                int32_t isr1,
                                int32_t osr) {
  Point2D e1 = get_point(l, 0, ic1, isr1, osr);
  for (int64_t i = 2; i < lnum_coords; i += 2) {
    Point2D e2 = get_point(l, i, ic1, isr1, osr);
    if (line_intersects_line(e1.x, e1.y, e2.x, e2.y, l1x, l1y, l2x, l2y)) {
      return true;
    }
    e1 = e2;
  }
  return false;
}

DEVICE
bool ring_intersects_line(int8_t* ring,
                          int32_t ring_num_coords,
                          double l1x,
                          double l1y,
                          double l2x,
                          double l2y,
                          int32_t ic1,
                          int32_t isr1,
                          int32_t osr) {
  Point2D e1 = get_point(ring, ring_num_coords - 2, ic1, isr1, osr);
  Point2D e2 = get_point(ring, 0, ic1, isr1, osr);
  if (line_intersects_line(e1.x, e1.y, e2.x, e2.y, l1x, l1y, l2x, l2y)) {
    return true;
  }
  return linestring_intersects_line(
      ring, ring_num_coords, l1x, l1y, l2x, l2y, ic1, isr1, osr);
}

DEVICE
bool linestring_intersects_linestring(int8_t* l,
                                      int32_t lnum_coords,
                                      double l1x,
                                      double l1y,
                                      double l2x,
                                      double l2y,
                                      int32_t ic1,
                                      int32_t isr1,
                                      int32_t osr) {
  Point2D e1 = get_point(l, 0, ic1, isr1, osr);
  for (int64_t i = 2; i < lnum_coords; i += 2) {
    Point2D e2 = get_point(l, i, ic1, isr1, osr);
    if (line_intersects_line(e1.x, e1.y, e2.x, e2.y, l1x, l1y, l2x, l2y)) {
      return true;
    }
    e1 = e2;
  }
  return false;
}

// Cartesian distance between two line segments l11-l12 and l21-l22
DEVICE
double distance_line_line(double l11x,
                          double l11y,
                          double l12x,
                          double l12y,
                          double l21x,
                          double l21y,
                          double l22x,
                          double l22y) {
  if (line_intersects_line(l11x, l11y, l12x, l12y, l21x, l21y, l22x, l22y)) {
    return 0.0;
  }
  double dist12 = fmin(distance_point_line(l11x, l11y, l21x, l21y, l22x, l22y),
                       distance_point_line(l12x, l12y, l21x, l21y, l22x, l22y));
  double dist21 = fmin(distance_point_line(l21x, l21y, l11x, l11y, l12x, l12y),
                       distance_point_line(l22x, l22y, l11x, l11y, l12x, l12y));
  return fmin(dist12, dist21);
}

// Cartesian squared distance between two line segments l11-l12 and l21-l22
DEVICE
double distance_line_line_squared(double l11x,
                                  double l11y,
                                  double l12x,
                                  double l12y,
                                  double l21x,
                                  double l21y,
                                  double l22x,
                                  double l22y) {
  if (line_intersects_line(l11x, l11y, l12x, l12y, l21x, l21y, l22x, l22y)) {
    return 0.0;
  }
  double dist12 = fmin(distance_point_line_squared(l11x, l11y, l21x, l21y, l22x, l22y),
                       distance_point_line_squared(l12x, l12y, l21x, l21y, l22x, l22y));
  double dist21 = fmin(distance_point_line_squared(l21x, l21y, l11x, l11y, l12x, l12y),
                       distance_point_line_squared(l22x, l22y, l11x, l11y, l12x, l12y));
  return fmin(dist12, dist21);
}

DEVICE
double distance_ring_linestring(int8_t* ring,
                                int32_t ring_num_coords,
                                int8_t* l,
                                int32_t lnum_coords,
                                int32_t ic1,
                                int32_t isr1,
                                int32_t ic2,
                                int32_t isr2,
                                int32_t osr,
                                double threshold) {
  double min_distance = 0.0;

  Point2D re1 = get_point(ring, ring_num_coords - 2, ic1, isr1, osr);
  for (int32_t i = 0; i < ring_num_coords; i += 2) {
    Point2D re2 = get_point(ring, i, ic1, isr1, osr);
    Point2D le1 = get_point(l, 0, ic2, isr2, osr);
    for (int32_t j = 2; j < lnum_coords; j += 2) {
      Point2D le2 = get_point(l, j, ic2, isr2, osr);
      auto distance =
          distance_line_line(re1.x, re1.y, re2.x, re2.y, le1.x, le1.y, le2.x, le2.y);
      if ((i == 0 && j == 2) || min_distance > distance) {
        min_distance = distance;
        if (tol_zero(min_distance)) {
          return 0.0;
        }
        if (min_distance <= threshold) {
          return min_distance;
        }
      }
      le1 = le2;
    }
    re1 = re2;
  }
  return min_distance;
}

DEVICE
double distance_ring_ring(int8_t* ring1,
                          int32_t ring1_num_coords,
                          int8_t* ring2,
                          int32_t ring2_num_coords,
                          int32_t ic1,
                          int32_t isr1,
                          int32_t ic2,
                          int32_t isr2,
                          int32_t osr,
                          double threshold) {
  double min_distance = 0.0;
  Point2D e11 = get_point(ring1, ring1_num_coords - 2, ic1, isr1, osr);
  for (int32_t i = 0; i < ring1_num_coords; i += 2) {
    Point2D e12 = get_point(ring1, i, ic1, isr1, osr);
    Point2D e21 = get_point(ring2, ring2_num_coords - 2, ic2, isr2, osr);
    for (int32_t j = 0; j < ring2_num_coords; j += 2) {
      Point2D e22 = get_point(ring2, j, ic2, isr2, osr);
      auto distance =
          distance_line_line(e11.x, e11.y, e12.x, e12.y, e21.x, e21.y, e22.x, e22.y);
      if ((i == 0 && j == 0) || min_distance > distance) {
        min_distance = distance;
        if (tol_zero(min_distance)) {
          return 0.0;
        }
        if (min_distance <= threshold) {
          return min_distance;
        }
      }
      e21 = e22;
    }
    e11 = e12;
  }
  return min_distance;
}

/**
 * Tests if a point is left, on, or to the right of a 2D line
 * @return >0 if p is left of l, 0 if p is on l, and < 0 if p is right of l
 */
template <typename T>
DEVICE ALWAYS_INLINE T
is_left(const T lx0, const T ly0, const T lx1, const T ly1, const T px, const T py) {
  return ((lx1 - lx0) * (py - ly0) - (px - lx0) * (ly1 - ly0));
}

template <typename T>
DEVICE ALWAYS_INLINE bool tol_zero_template(const T x,
                                            const T tolerance = TOLERANCE_DEFAULT) {
  if constexpr (!std::is_floating_point<T>::value) {
    return x == 0;  // assume integer 0s are always 0
  }
  return (-tolerance <= x) && (x <= tolerance);
}

enum class EdgeBehavior { kIncludePointOnEdge, kExcludePointOnEdge };

/**
 * Computes whether the point p is inside the polygon poly using the winding number
 * algorithm.
 * The winding number algorithm efficiently computes the winding number, which is the
 * number of revolutions made around a point P while traveling around the polygon. If
 * the winding number is non-zero, then P must be inside the polygon. The actual algorithm
 * loops over all edges in the polygon, and determines the location of  the crossing
 * between a ray from the point P and each edge E of the polygon. In the implementation
 * below, this crossing calculation is performed by assigning a fixed orientation to each
 * edge, then computing the location of the point with respect to that edge. The parameter
 * `include_point_on_edge` allows the algorithm to work for both point-inside-polygon, or
 * point-on-polygon calculations. The original source and additional detail for this
 * implementation is here: http://geomalgorithms.com/a03-_inclusion.html */
template <typename T, EdgeBehavior TEdgeBehavior>
DEVICE ALWAYS_INLINE bool point_in_polygon_winding_number(const int8_t* poly,
                                                          const int32_t poly_num_coords,
                                                          const T px,
                                                          const T py,
                                                          const int32_t ic1,
                                                          const int32_t isr1,
                                                          const int32_t osr) {
  int32_t wn = 0;

  constexpr bool include_point_on_edge =
      TEdgeBehavior == EdgeBehavior::kIncludePointOnEdge;

  auto get_x_coord = [=](const auto data, const auto index) -> T {
    if constexpr (std::is_floating_point<T>::value) {
      return get_point(data, index, ic1, isr1, osr).x;
    } else {
      return compressed_coord(data, index);
    }
    return T{};  // https://stackoverflow.com/a/64561686/2700898
  };

  auto get_y_coord = [=](const auto data, const auto index) -> T {
    if constexpr (std::is_floating_point<T>::value) {
      return get_point(data, index, ic1, isr1, osr).y;
    } else {
      return compressed_coord(data, index + 1);
    }
    return T{};  // https://stackoverflow.com/a/64561686/2700898
  };

  DEBUG_STMT(printf("Poly num coords: %d\n", poly_num_coords));
  const int64_t num_edges = poly_num_coords / 2;

  int64_t e0_index = 0;
  T e0x = get_x_coord(poly, e0_index * 2);
  T e0y = get_y_coord(poly, e0_index * 2);

  int64_t e1_index;
  T e1x, e1y;
  bool saw_nondegenerate_edge = false;
  bool saw_degenerate_vertex = false;

  for (int64_t edge = 1; edge <= num_edges; edge++) {
    DEBUG_STMT(printf("Edge %ld\n", edge));
    // build the edge
    e1_index = edge % num_edges;
    e1x = get_x_coord(poly, e1_index * 2);
    e1y = get_y_coord(poly, e1_index * 2);

    DEBUG_STMT(printf("edge 0: %ld : %f, %f\n", e0_index, (double)e0x, (double)e0y));
    DEBUG_STMT(printf("edge 1: %ld : %f, %f\n", e1_index, (double)e1x, (double)e1y));

    auto get_epsilon = [=]() -> T {
      if constexpr (std::is_floating_point<T>::value) {
        const T edge_vec_magnitude =
            (e1x - e0x) * (e1x - e0x) + (e1y - e0y) * (e1y - e0y);
        return 0.003 * edge_vec_magnitude;
      } else {
        return T(0);
      }
      return T{};  // https://stackoverflow.com/a/64561686/2700898
    };

    const T epsilon = get_epsilon();
    DEBUG_STMT(printf("using epsilon value %e\n", (double)epsilon));

    // On-segment test — runs in BOTH edge modes (this is the fix for
    // pip.on_edge contains=TRUE): for kExcludePointOnEdge an on-boundary
    // point must report "not inside" just as clearly. Two prior bugs sat
    // here: the check was gated `if constexpr (include_point_on_edge)` so
    // contains-mode skipped it entirely, AND it lived inside the crossing
    // branches which never engage for edges horizontal at py — the point
    // fell through and the winding count scored it as interior.
    // Membership is exact (cross==0 via point_on_segment_exact): an early
    // version reused the 0.003*|e|^2 relative epsilon here and swallowed
    // strictly-interior points up to ~3% of edge length from the boundary.
    const T ex = e1x - e0x;
    const T ey = e1y - e0y;
    // Degeneracy is ex==0 && ey==0 — do NOT measure ex*ex+ey*ey: for
    // compressed int64 coords the squares overflow and wrap negative,
    // which flipped real edges to "degenerate" and emptied whole rings.
    const bool nondegenerate_edge = (ex != T(0)) || (ey != T(0));
    if (point_on_segment_exact(px, py, e0x, e0y, e1x, e1y)) {
      if (nondegenerate_edge) {
        return include_point_on_edge;
      }
      // Zero-length edge (repeated vertex): record, decide after the loop —
      // a fully-degenerate ring resolves as empty.
      saw_degenerate_vertex = true;
    }
    saw_nondegenerate_edge |= nondegenerate_edge;

    if (e0y <= py) {
      if (e1y > py) {
        // upward crossing
        DEBUG_STMT(printf("upward crossing\n"));
        // The epsilon is a fast-path filter, NOT a snap: inside the band,
        // recover the exact orientation sign. The old code returned
        // "on edge" here — that is what lost pip.near_vertex_in (a point
        // 1e-9 inside, treated as boundary -> contains FALSE) and inverted
        // tri.hyp_eps_in/out on the slanted edge.
        // Integer (compressed) path: coordinate differences reach 2^32 so
        // is_left's products overflow int64 — its sign is garbage and even
        // orientation_sign_exact's int64 a*b - c*d wraps. The differences
        // are exactly representable as doubles, so the expansion sign of
        // ex*(py-e0y) - (px-e0x)*ey is exact; use it unconditionally.
        int is_left_sgn;
        if constexpr (std::is_floating_point<T>::value) {
          const auto is_left_val = is_left(e0x, e0y, e1x, e1y, px, py);
          is_left_sgn =
              tol_zero_template(is_left_val, epsilon)
                  ? cross_sign_exact8(e1x, e0x, py, e0y, px, e0x, e1y, e0y)
                  : (is_left_val > T(0) ? 1 : (is_left_val < T(0) ? -1 : 0));
        } else {
          is_left_sgn = exact_sign_ad_minus_cd((double)ex,
                                               (double)(py - e0y),
                                               (double)(px - e0x),
                                               (double)ey);
        }
        DEBUG_STMT(printf("Left sgn %d\n", is_left_sgn));
        if (UNLIKELY(is_left_sgn == 0)) {
          // p is exactly on the edge
          return include_point_on_edge;
        } else if (is_left_sgn > 0) {  // p left of edge
          // valid up intersection
          DEBUG_STMT(printf("++wn\n"));
          ++wn;
        }
      }
    } else if (e1y <= py) {
      // downward crossing
      DEBUG_STMT(printf("downward crossing\n"));
      // Same filter-then-escalate pattern as the upward branch, and the
      // same int64-overflow workaround for compressed coordinates.
      int is_left_sgn;
      if constexpr (std::is_floating_point<T>::value) {
        const auto is_left_val = is_left(e0x, e0y, e1x, e1y, px, py);
        is_left_sgn =
            tol_zero_template(is_left_val, epsilon)
                ? cross_sign_exact8(e1x, e0x, py, e0y, px, e0x, e1y, e0y)
                : (is_left_val > T(0) ? 1 : (is_left_val < T(0) ? -1 : 0));
      } else {
        is_left_sgn = exact_sign_ad_minus_cd((double)ex,
                                             (double)(py - e0y),
                                             (double)(px - e0x),
                                             (double)ey);
      }
      DEBUG_STMT(printf("Left sgn %d\n", is_left_sgn));
      if (UNLIKELY(is_left_sgn == 0)) {
        // p is exactly on the edge
        return include_point_on_edge;
      } else if (is_left_sgn < 0) {  // p right of edge
        // valid down intersection
        DEBUG_STMT(printf("--wn\n"));
        --wn;
      }
    }

    e0_index = e1_index;
    e0x = e1x;
    e0y = e1y;
  }
  DEBUG_STMT(printf("wn: %d\n", wn));
  if (!saw_nondegenerate_edge) {
    // Fully-degenerate ring (all edges zero-length): the polygon has no
    // boundary to sit on and no interior — classify as empty.
    // (deg.point_ring: PostGIS answers intersects=FALSE; heavydb used to
    // report the coincident vertex as a boundary hit -> TRUE.)
    // Note: ST_Disjoint on such input answers TRUE via the translator's
    // !ST_Intersects rewrite — PostGIS itself answers disjoint=FALSE here,
    // an incoherent pair (intersects=FALSE ∧ disjoint=FALSE) that no
    // consistent semantics reproduces; documented divergence.
    return false;
  }
  if (saw_degenerate_vertex) {
    // Point coincides with a repeated-vertex on an otherwise real ring —
    // that vertex is boundary, resolve by edge behavior.
    return include_point_on_edge;
  }
  // wn == 0 --> P is outside the polygon
  return !(wn == 0);
}

// Hole-aware point-in-polygon test. kIncludePointOnEdge answers "in interior
// or on boundary" (the polygon's closure); kExcludePointOnEdge answers
// "strictly inside the interior". A point strictly inside a hole is outside;
// a point on a hole edge is on the polygon's boundary and resolves to the
// edge behavior.
// This function is the fix for the cataloged hole contradiction
// (hole.on_hole_edge: contains=TRUE AND intersects=FALSE simultaneously):
// previously each predicate walked rings independently — contains ran the
// exclude-mode winding for shell AND holes, so a point on a hole edge read
// "not-in-hole" -> not excluded -> contains=TRUE, while the include-mode
// read gave intersects=FALSE. The dual-mode loop below detects the hole
// edge explicitly (in-hole under include but not under exclude => on the
// hole's boundary) so all four predicates answer from ONE test.
template <typename T, EdgeBehavior TEdgeBehavior>
DEVICE ALWAYS_INLINE bool point_in_polygon_impl(const int8_t* poly_coords,
                                                const int64_t poly_coords_size,
                                                const int32_t* poly_ring_sizes,
                                                const int64_t poly_num_rings,
                                                const T px,
                                                const T py,
                                                const int32_t ic1,
                                                const int32_t isr1,
                                                const int32_t osr) {
  const auto poly_num_coords = poly_coords_size / compression_unit_size(ic1);
  auto exterior_ring_num_coords =
      poly_num_rings > 0 ? poly_ring_sizes[0] * 2 : poly_num_coords;

  auto poly = poly_coords;
  if (!point_in_polygon_winding_number<T, TEdgeBehavior>(
          poly, exterior_ring_num_coords, px, py, ic1, isr1, osr)) {
    return false;
  }
  // Inside the exterior ring — check that no hole's interior has the point.
  poly += exterior_ring_num_coords * compression_unit_size(ic1);
  for (auto r = 1; r < poly_num_rings; r++) {
    const int64_t interior_ring_num_coords = poly_ring_sizes[r] * 2;
    if (point_in_polygon_winding_number<T, EdgeBehavior::kIncludePointOnEdge>(
            poly, interior_ring_num_coords, px, py, ic1, isr1, osr)) {
      if (point_in_polygon_winding_number<T, EdgeBehavior::kExcludePointOnEdge>(
              poly, interior_ring_num_coords, px, py, ic1, isr1, osr)) {
        // Strictly inside a hole: outside the polygon.
        return false;
      }
      // On a hole edge: on the polygon's boundary — resolve per edge behavior.
      return TEdgeBehavior == EdgeBehavior::kIncludePointOnEdge;
    }
    poly += interior_ring_num_coords * compression_unit_size(ic1);
  }
  return true;
}

// Checks if a simple polygon (no holes) contains a point.
//
// Poly coords are extracted from raw data, based on compression (ic1) and input/output
// SRIDs (isr1/osr).
//
// Shoot a ray from point P to the right, register intersections with any of polygon's
// edges. Each intersection means entrance into or exit from the polygon. Odd number of
// intersections means the polygon does contain P. Account for special cases: touch+cross,
// touch+leave, touch+overlay+cross, touch+overlay+leave, on edge, etc.
//
// Secondary ray is shot from point P down for simple redundancy, to reduce main probe's
// chance of error. No intersections means P is outside, irrespective of main probe's
// result.
//
DEVICE ALWAYS_INLINE bool polygon_contains_point(const int8_t* poly,
                                                 const int32_t poly_num_coords,
                                                 const double px,
                                                 const double py,
                                                 const int32_t ic1,
                                                 const int32_t isr1,
                                                 const int32_t osr) {
  bool result = false;
  int xray_touch = 0;
  bool horizontal_edge = false;
  bool yray_intersects = false;

  Point2D e1 = get_point(poly, poly_num_coords - 2, ic1, isr1, osr);
  for (int64_t i = 0; i < poly_num_coords; i += 2) {
    Point2D e2 = get_point(poly, i, ic1, isr1, osr);

    // Check if point sits on an edge — exact membership (Phase 4.1): the
    // old tol_zero(distance_point_line) snapped points within ~1e-9 of an
    // edge onto the boundary, which made distance-to-polygon report 0 for
    // strictly-exterior points (pip.eps_out.distance measured 0 vs
    // oracle 1e-9).
    if (point_on_segment_exact(px, py, e1.x, e1.y, e2.x, e2.y)) {
      return true;
    }

    // Before flipping the switch, check if xray hit a horizontal edge
    // - If an edge lays on the xray, one of the previous edges touched it
    //   so while moving horizontally we're in 'xray_touch' state
    // - Last edge that touched xray at (e2.x,e2.y) didn't register intersection
    // - Next edge that diverges from xray at (e1,e1y) will register intersection
    // - Can have several horizontal edges, one after the other, keep moving though
    //   in 'xray_touch' state without flipping the switch
    // "Edge lies on the xray" is an exact predicate — e.y == py, not
    // tol_eq. The old tol_eq(1e-9 band) flagged near-ray edges as
    // horizontal and silently skipped their intersections.
    horizontal_edge = (xray_touch != 0) && (e1.y == py) && (e2.y == py);

    // Main probe: xray
    // Overshoot the xray to detect an intersection if there is one.
    double xray = fmax(e2.x, e1.x) + 1.0;
    if (px <= xray &&        // Only check for intersection if the edge is on the right
        !horizontal_edge &&  // Keep moving through horizontal edges
        line_intersects_line(px,  // xray shooting from point p to the right
                             py,
                             xray,
                             py,
                             e1.x,  // polygon edge
                             e1.y,
                             e2.x,
                             e2.y)) {
      // Register intersection
      result = !result;

      // Adjust for special cases
      if (xray_touch == 0) {
        // Xray goes through the edge's second vertex — exact test:
        // e2.y == py AND e2 inside the ray's extent (e2.x <= xray holds
        // by construction). The old tol_zero(distance_point_line) test
        // snapped vertices up to 1e-9 off the ray height onto it, which
        // un-registered REAL crossings and classified pip.near_vertex_in
        // as outside (distance 1e-9 vs oracle 0).
        if (e2.y == py && e2.x >= px) {
          // Xray goes through the edge's second vertex, unregister intersection -
          // that vertex will be crossed again when we look at the following edge(s)
          result = !result;
          // Enter the xray-touch state:
          // (1) - xray was touched by the edge from above, (-1) from below
          xray_touch = (e1.y > py) ? 1 : -1;
        }
      } else {
        // Previous edge touched the xray, intersection hasn't been registered,
        // it has to be registered now if this edge continues across the xray.
        if (xray_touch > 0) {
          // Previous edge touched the xray from above
          if (e2.y <= py) {
            // Current edge crosses under xray: intersection is already registered
          } else {
            // Current edge just touched the xray and pulled up: unregister intersection
            result = !result;
          }
        } else {
          // Previous edge touched the xray from below
          if (e2.y > py) {
            // Current edge crosses over xray: intersection is already registered
          } else {
            // Current edge just touched the xray and pulled down: unregister intersection
            result = !result;
          }
        }
        // Exit the xray-touch state
        xray_touch = 0;
      }
    }

    // Redundancy: vertical yray down
    // Main probe xray may hit multiple complex fragments which increases a chance of
    // error. Perform a simple secondary check for edge intersections to see if point is
    // outside.
    if (!yray_intersects) {  // Continue checking on yray until intersection is found
      double yray = fmin(e2.y, e1.y) - 1.0;
      if (yray <= py) {  // Only check for yray intersection if point P is above the edge
        yray_intersects = line_intersects_line(px,  // yray shooting from point P down
                                               py,
                                               px,
                                               yray,
                                               e1.x,  // polygon edge
                                               e1.y,
                                               e2.x,
                                               e2.y);
      }
    }

    // Advance to the next vertex
    e1 = e2;
  }
  if (!yray_intersects) {
    // yray has zero intersections - point is outside the polygon
    return false;
  }
  // Otherwise rely on the main probe
  return result;
}

// True iff segment l1->l2 crosses segment e1->e2 transversally (a "proper"
// crossing). Endpoint touches and collinear overlaps do not count: a curve
// hugging the polygon boundary does not escape it.
DEVICE ALWAYS_INLINE bool line_properly_crosses_line(const double l1x,
                                                     const double l1y,
                                                     const double l2x,
                                                     const double l2y,
                                                     const double e1x,
                                                     const double e1y,
                                                     const double e2x,
                                                     const double e2y) {
  const auto o1 = orientation(l1x, l1y, l2x, l2y, e1x, e1y);
  const auto o2 = orientation(l1x, l1y, l2x, l2y, e2x, e2y);
  const auto o3 = orientation(e1x, e1y, e2x, e2y, l1x, l1y);
  const auto o4 = orientation(e1x, e1y, e2x, e2y, l2x, l2y);
  return o1 != 0 && o2 != 0 && o3 != 0 && o4 != 0 && o1 != o2 && o3 != o4;
}

// Smallest parameter t in (t_lo, 1) at which the open segment a->b touches
// the polygon's boundary: a ring vertex lying on the segment (covers touches
// at ring vertices AND the endpoints of collinear edge/segment overlaps —
// both kinds are vertex events) or a transversal edge crossing. Returns
// 2.0 when no contact remains above t_lo. Every boundary contact of a
// straight segment is one of these two forms, so iterating this scan walks
// the segment through every point where its interior/exterior status can
// change — the sampling hole in the old midpoint/transversal check, which
// missed exits through a ring vertex (hole diagonal) and transits over a
// notch mouth between boundary vertices.
DEVICE ALWAYS_INLINE double polygon_rings_segment_next_contact(
    const int8_t* poly_coords,
    const int64_t poly_num_coords,
    const int32_t* poly_ring_sizes,
    const int64_t poly_num_rings,
    const double ax,
    const double ay,
    const double bx,
    const double by,
    const double t_lo,
    const int32_t ic1,
    const int32_t isr1,
    const int32_t osr) {
  const double dx = bx - ax;
  const double dy = by - ay;
  const double dd = dx * dx + dy * dy;  // > 0: caller rejects degenerate segs
  double best = 2.0;
  auto ring = poly_coords;
  const int64_t num_rings = poly_num_rings > 0 ? poly_num_rings : 1;
  for (auto r = 0; r < num_rings; r++) {
    const int64_t ring_num_coords =
        poly_num_rings > 0 ? poly_ring_sizes[r] * 2 : poly_num_coords;
    Point2D e1 = get_point(ring, ring_num_coords - 2, ic1, isr1, osr);
    for (int64_t i = 0; i < ring_num_coords; i += 2) {
      Point2D e2 = get_point(ring, i, ic1, isr1, osr);
      if (line_properly_crosses_line(ax, ay, bx, by, e1.x, e1.y, e2.x, e2.y)) {
        // Transversal crossing interior to both: solve a + t*d = e1 + s*e.
        const double ex = e2.x - e1.x;
        const double ey = e2.y - e1.y;
        const double t =
            ((e1.x - ax) * ey - (e1.y - ay) * ex) / (dx * ey - dy * ex);
        if (t > t_lo && t < 1.0 && t < best) {
          best = t;
        }
      }
      if (point_on_segment_exact(e2.x, e2.y, ax, ay, bx, by)) {
        // Ring vertex on the segment: its projection parameter.
        const double t = ((e2.x - ax) * dx + (e2.y - ay) * dy) / dd;
        if (t > t_lo && t < 1.0 && t < best) {
          best = t;
        }
      }
      e1 = e2;
    }
    ring += ring_num_coords * compression_unit_size(ic1);
  }
  return best;
}

// True iff the open interior of segment a->b stays in the polygon's closure,
// updating *interior_hit when an interval is found strictly inside. Boundary
// contacts split the segment into open intervals; each lies fully in the
// interior, on the boundary, or in the exterior, so classifying one midpoint
// per interval is exact — unlike fixed-fraction sampling, which can skip a
// narrow exit between two close contacts. Intervals are walked by repeated
// next-contact scans: O(contacts x ring edges) and no scratch storage, so it
// stays device-compilable. A probe that lands ulp-adjacent to a contact (two
// events computed a hair apart) is still a valid witness: a strictly-exterior
// midpoint means the segment truly leaves the closure there.
DEVICE ALWAYS_INLINE bool segment_respects_polygon_closure(
    const int8_t* poly_coords,
    const int64_t poly_coords_size,
    const int32_t* poly_ring_sizes,
    const int64_t poly_num_rings,
    const double ax,
    const double ay,
    const double bx,
    const double by,
    const int32_t ic1,
    const int32_t isr1,
    const int32_t osr,
    bool* interior_hit) {
  const auto poly_num_coords = poly_coords_size / compression_unit_size(ic1);
  if (ax == bx && ay == by) {
    return true;  // degenerate segment: its vertex was already classified
  }
  double t_lo = 0.0;
  while (true) {
    const double t_next =
        polygon_rings_segment_next_contact(poly_coords,
                                           poly_num_coords,
                                           poly_ring_sizes,
                                           poly_num_rings,
                                           ax,
                                           ay,
                                           bx,
                                           by,
                                           t_lo,
                                           ic1,
                                           isr1,
                                           osr);
    const double t_hi = t_next < 1.0 ? t_next : 1.0;
    if (t_hi > t_lo) {
      const double tm = 0.5 * (t_lo + t_hi);
      const double mx = ax + tm * (bx - ax);
      const double my = ay + tm * (by - ay);
      if (!point_in_polygon_impl<double, EdgeBehavior::kIncludePointOnEdge>(
              poly_coords,
              poly_coords_size,
              poly_ring_sizes,
              poly_num_rings,
              mx,
              my,
              ic1,
              isr1,
              osr)) {
        return false;
      }
      if (!*interior_hit &&
          point_in_polygon_impl<double, EdgeBehavior::kExcludePointOnEdge>(
              poly_coords,
              poly_coords_size,
              poly_ring_sizes,
              poly_num_rings,
              mx,
              my,
              ic1,
              isr1,
              osr)) {
        *interior_hit = true;
      }
    }
    if (t_next >= 1.0) {
      return true;
    }
    t_lo = t_next;
  }
}

// The curve lies in the polygon's closure: every vertex is inside or on the
// boundary (holes-aware), and every segment's interior intervals stay in the
// closure — real segment classification catches exits through ring vertices
// and notch mouths, not just transversal crossings. `closed` treats the
// vertex list as a ring and also classifies the last->first closing edge,
// which heavydb does not store explicitly.
// interior_hit reports whether the curve also reaches the strict interior —
// OGC Contains requires it for curves, which can lie entirely on the boundary
// (a polygon's own ring as the curve needs no such check: its interior is
// then automatically enclosed).
DEVICE
bool polygon_covers_linestring(const int8_t* poly_coords,
                               const int64_t poly_coords_size,
                               const int32_t* poly_ring_sizes,
                               const int64_t poly_num_rings,
                               int8_t* l,
                               const int64_t lnum_coords,
                               const int32_t ic1,
                               const int32_t isr1,
                               const int32_t ic2,
                               const int32_t isr2,
                               const int32_t osr,
                               const bool closed,
                               bool* interior_hit) {
  if (lnum_coords <= 0) {
    // Empty curve operand: nothing is covered and no interior point exists.
    *interior_hit = false;
    return false;
  }
  bool hit = false;
  const Point2D l_first = get_point(l, 0, ic2, isr2, osr);
  Point2D l1 = l_first;
  for (int64_t i = 0; i < lnum_coords; i += 2) {
    Point2D l2 = get_point(l, i, ic2, isr2, osr);
    if (!point_in_polygon_impl<double, EdgeBehavior::kIncludePointOnEdge>(
            poly_coords,
            poly_coords_size,
            poly_ring_sizes,
            poly_num_rings,
            l2.x,
            l2.y,
            ic1,
            isr1,
            osr)) {
      return false;
    }
    if (!hit && point_in_polygon_impl<double, EdgeBehavior::kExcludePointOnEdge>(
                    poly_coords,
                    poly_coords_size,
                    poly_ring_sizes,
                    poly_num_rings,
                    l2.x,
                    l2.y,
                    ic1,
                    isr1,
                    osr)) {
      hit = true;
    }
    if (i > 0 && !segment_respects_polygon_closure(poly_coords,
                                                   poly_coords_size,
                                                   poly_ring_sizes,
                                                   poly_num_rings,
                                                   l1.x,
                                                   l1.y,
                                                   l2.x,
                                                   l2.y,
                                                   ic1,
                                                   isr1,
                                                   osr,
                                                   &hit)) {
      return false;
    }
    l1 = l2;
  }
  if (closed && lnum_coords > 2 &&
      !segment_respects_polygon_closure(poly_coords,
                                        poly_coords_size,
                                        poly_ring_sizes,
                                        poly_num_rings,
                                        l1.x,
                                        l1.y,
                                        l_first.x,
                                        l_first.y,
                                        ic1,
                                        isr1,
                                        osr,
                                        &hit)) {
    return false;
  }
  *interior_hit = hit;
  return true;
}

DEVICE ALWAYS_INLINE bool box_contains_point(const double* bounds,
                                             const int64_t bounds_size,
                                             const double px,
                                             const double py) {
  // TODO: mixed spatial references
  return (tol_ge(px, bounds[0]) && tol_ge(py, bounds[1]) && tol_le(px, bounds[2]) &&
          tol_le(py, bounds[3]));
}

EXTENSION_NOINLINE bool Point_Overlaps_Box(double* bounds,
                                           int64_t bounds_size,
                                           double px,
                                           double py) {
  // TODO: mixed spatial references
  return box_contains_point(bounds, bounds_size, px, py);
}

DEVICE ALWAYS_INLINE bool box_contains_box(double* bounds1,
                                           int64_t bounds1_size,
                                           double* bounds2,
                                           int64_t bounds2_size) {
  // TODO: mixed spatial references
  return (
      box_contains_point(
          bounds1, bounds1_size, bounds2[0], bounds2[1]) &&  // box1 <- box2: xmin, ymin
      box_contains_point(
          bounds1, bounds1_size, bounds2[2], bounds2[3]));  // box1 <- box2: xmax, ymax
}

DEVICE ALWAYS_INLINE bool box_contains_box_vertex(double* bounds1,
                                                  int64_t bounds1_size,
                                                  double* bounds2,
                                                  int64_t bounds2_size) {
  // TODO: mixed spatial references
  return (
      box_contains_point(
          bounds1, bounds1_size, bounds2[0], bounds2[1]) ||  // box1 <- box2: xmin, ymin
      box_contains_point(
          bounds1, bounds1_size, bounds2[2], bounds2[3]) ||  // box1 <- box2: xmax, ymax
      box_contains_point(
          bounds1, bounds1_size, bounds2[0], bounds2[3]) ||  // box1 <- box2: xmin, ymax
      box_contains_point(
          bounds1, bounds1_size, bounds2[2], bounds2[1]));  // box1 <- box2: xmax, ymin
}

DEVICE ALWAYS_INLINE bool box_overlaps_box(double* bounds1,
                                           int64_t bounds1_size,
                                           double* bounds2,
                                           int64_t bounds2_size) {
  // TODO: tolerance
  // TODO: mixed spatial references
  if (bounds1[2] < bounds2[0] ||  // box1 is left of box2:  box1.xmax < box2.xmin
      bounds1[0] > bounds2[2] ||  // box1 is right of box2: box1.xmin > box2.xmax
      bounds1[3] < bounds2[1] ||  // box1 is below box2:    box1.ymax < box2.ymin
      bounds1[1] > bounds2[3]) {  // box1 is above box2:    box1.ymin > box1.ymax
    return false;
  }
  return true;
}

DEVICE ALWAYS_INLINE bool point_dwithin_box(int8_t* p1,
                                            int64_t p1size,
                                            int32_t ic1,
                                            int32_t isr1,
                                            double* bounds2,
                                            int64_t bounds2_size,
                                            int32_t isr2,
                                            int32_t osr,
                                            double distance) {
  // TODO: tolerance

  // Point has to be uncompressed and transformed to output SR.
  // Bounding box has to be transformed to output SR.
  Point2D p = get_point(p1, 0, ic1, isr1, osr);
  Point2D const lb = transform_point<XY>({bounds2[0], bounds2[1]}, isr2, osr);
  Point2D const rt = transform_point<XY>({bounds2[2], bounds2[3]}, isr2, osr);
  if (p.x < lb.x - distance ||  // point is left of box2:  px < box2.xmin - distance
      p.x > rt.x + distance ||  // point is right of box2: px > box2.xmax + distance
      p.y < lb.y - distance ||  // point is below box2:    py < box2.ymin - distance
      p.y > rt.y + distance) {  // point is above box2:    py > box2.ymax + distance
    return false;
  }
  return true;
}

DEVICE ALWAYS_INLINE bool box_dwithin_box(double* bounds1,
                                          int64_t bounds1_size,
                                          int32_t isr1,
                                          double* bounds2,
                                          int64_t bounds2_size,
                                          int32_t isr2,
                                          int32_t osr,
                                          double distance) {
  // TODO: tolerance

  // Bounds come in corresponding input spatial references.
  // For example, here the first bounding box may come in 4326, second in 900913:
  //   ST_DWithin(ST_Transform(linestring4326, 900913), linestring900913, 10)
  // Distance is given in osr spatial reference units, in this case 10 meters.
  // Bounds should be converted to osr before calculations, if isr != osr.

  // TODO: revise all other functions that process bounds

  Point2D const lb1 = transform_point<XY>({bounds1[0], bounds1[1]}, isr1, osr);
  Point2D const rt1 = transform_point<XY>({bounds1[2], bounds1[3]}, isr1, osr);
  Point2D const lb2 = transform_point<XY>({bounds2[0], bounds2[1]}, isr2, osr);
  Point2D const rt2 = transform_point<XY>({bounds2[2], bounds2[3]}, isr2, osr);
  if (
      // box1 is left of box2:  box1.xmax + distance < box2.xmin
      rt1.x + distance < lb2.x ||
      // box1 is right of box2: box1.xmin - distance > box2.xmax
      lb1.x - distance > rt2.x ||
      // box1 is below box2:    box1.ymax + distance < box2.ymin
      rt1.y + distance < lb2.y ||
      // box1 is above box2:    box1.ymin - distance > box1.ymax
      lb1.y - distance > rt2.y) {
    return false;
  }
  return true;
}

DEVICE ALWAYS_INLINE CoordData trim_linestring_to_buffered_box(int8_t* l1,
                                                               int64_t l1size,
                                                               int32_t ic1,
                                                               int32_t isr1,
                                                               double* bounds2,
                                                               int64_t bounds2_size,
                                                               int32_t isr2,
                                                               int32_t osr,
                                                               double distance) {
  // TODO: tolerance

  // Bounds come in corresponding input spatial references.
  // For example, here the first bounding box may come in 4326, second in 900913:
  //   ST_DWithin(ST_Transform(linestring4326, 900913), linestring900913, 10)
  // Distance is given in osr spatial reference units, in this case 10 meters.
  // Bounds should be converted to osr before calculations, if isr != osr.

  Point2D const lb = transform_point<XY>({bounds2[0], bounds2[1]}, isr2, osr);
  Point2D const rt = transform_point<XY>({bounds2[2], bounds2[3]}, isr2, osr);
  CoordData l1_relevant_section;
  // Interate through linestring segments.
  // Mark the start of the relevant section FIRST TIME WE ENTER the buffered box.
  // Set the size of the relevant section the LAST TIME WE GET OUT of the box.
  auto l1_num_coords = l1size / compression_unit_size(ic1);
  Point2D l11 = get_point(l1, 0, ic1, isr1, osr);
  for (int32_t i1 = 2; i1 < l1_num_coords; i1 += 2) {
    Point2D l12 = get_point(l1, i1, ic1, isr1, osr);
    // Check for overlap between the line box and the buffered box
    if (
        // line box is left of buffered box
        fmax(l11.x, l12.x) + distance < lb.x ||
        // line box is right of buffered box
        fmin(l11.x, l12.x) - distance > rt.x ||
        // line box is below buffered box
        fmax(l11.y, l12.y) + distance < lb.y ||
        // line box is above buffered box
        fmin(l11.y, l12.y) - distance > rt.y) {
      // No overlap
      if (l1_relevant_section.ptr && l1_relevant_section.size == 0) {
        // Can finalize relevant section size
        l1_relevant_section.size =
            l1 + i1 * compression_unit_size(ic1) - l1_relevant_section.ptr;
      }
    } else {
      // Overlap
      if (!l1_relevant_section.ptr) {
        // Start tracking relevant section
        l1_relevant_section.ptr = l1 + (i1 - 2) * compression_unit_size(ic1);
      }
      // Keep relevant section size unfinalized while there is overlap,
      // linestring may reenter the buffered box.
      l1_relevant_section.size = 0;
    }
    // Advance to the next line segment.
    l11.x = l12.x;
    l11.y = l12.y;
  }
  if (l1_relevant_section.ptr && l1_relevant_section.size == 0) {
    // If we did start tracking the relevant section (i.e. entered the buffered bbox)
    // and haven't finalized the size (i.e. stayed in the bbox until the end)
    // finalize now based on the last point.
    l1_relevant_section.size = l1size - (l1_relevant_section.ptr - l1);
  }
  if (l1_relevant_section.ptr &&
      (l1_relevant_section.size < 4 * compression_unit_size(ic1))) {
    // Haven't found a section with at least 1 segment: zoom out
    l1_relevant_section = {l1, l1size};
  }

  return l1_relevant_section;
}

EXTENSION_NOINLINE
double ST_X_Point(int8_t* p, int64_t psize, int32_t ic, int32_t isr, int32_t osr) {
  return coord<X>(p, 0, ic, isr, osr).x;
}

EXTENSION_NOINLINE
double ST_Y_Point(int8_t* p, int64_t psize, int32_t ic, int32_t isr, int32_t osr) {
  return coord<Y>(p, 0, ic, isr, osr).y;
}

EXTENSION_NOINLINE
double ST_XMin(int8_t* coords, int64_t size, int32_t ic, int32_t isr, int32_t osr) {
  if (!coords) {
    return NULL_DOUBLE;
  }
  auto num_coords = size / compression_unit_size(ic);
  double xmin = 0.0;
  for (int32_t i = 0; i < num_coords; i += 2) {
    double x = coord<X>(coords, i, ic, isr, osr).x;
    if (i == 0 || x < xmin) {
      xmin = x;
    }
  }
  return xmin;
}

EXTENSION_NOINLINE
double ST_YMin(int8_t* coords, int64_t size, int32_t ic, int32_t isr, int32_t osr) {
  if (!coords) {
    return NULL_DOUBLE;
  }
  auto num_coords = size / compression_unit_size(ic);
  double ymin = 0.0;
  for (int32_t i = 0; i < num_coords; i += 2) {
    double y = coord<Y>(coords, i, ic, isr, osr).y;
    if (i == 0 || y < ymin) {
      ymin = y;
    }
  }
  return ymin;
}

EXTENSION_NOINLINE
double ST_XMax(int8_t* coords, int64_t size, int32_t ic, int32_t isr, int32_t osr) {
  if (!coords) {
    return NULL_DOUBLE;
  }
  auto num_coords = size / compression_unit_size(ic);
  double xmax = 0.0;
  for (int32_t i = 0; i < num_coords; i += 2) {
    double x = coord<X>(coords, i, ic, isr, osr).x;
    if (i == 0 || x > xmax) {
      xmax = x;
    }
  }
  return xmax;
}

EXTENSION_NOINLINE
double ST_YMax(int8_t* coords, int64_t size, int32_t ic, int32_t isr, int32_t osr) {
  if (!coords) {
    return NULL_DOUBLE;
  }
  auto num_coords = size / compression_unit_size(ic);
  double ymax = 0.0;
  for (int32_t i = 0; i < num_coords; i += 2) {
    double y = coord<Y>(coords, i, ic, isr, osr).y;
    if (i == 0 || y > ymax) {
      ymax = y;
    }
  }
  return ymax;
}

EXTENSION_INLINE
double ST_XMin_Bounds(double* bounds, int64_t size, int32_t isr, int32_t osr) {
  if (!bounds) {
    return NULL_DOUBLE;
  }
  return transform_point<X>({bounds[0], bounds[1]}, isr, osr).x;
}

EXTENSION_INLINE
double ST_YMin_Bounds(double* bounds, int64_t size, int32_t isr, int32_t osr) {
  if (!bounds) {
    return NULL_DOUBLE;
  }
  return transform_point<Y>({bounds[0], bounds[1]}, isr, osr).y;
}

EXTENSION_INLINE
double ST_XMax_Bounds(double* bounds, int64_t size, int32_t isr, int32_t osr) {
  if (!bounds) {
    return NULL_DOUBLE;
  }
  return transform_point<X>({bounds[2], bounds[3]}, isr, osr).x;
}

EXTENSION_INLINE
double ST_YMax_Bounds(double* bounds, int64_t size, int32_t isr, int32_t osr) {
  if (!bounds) {
    return NULL_DOUBLE;
  }
  return transform_point<Y>({bounds[2], bounds[3]}, isr, osr).y;
}

//
// ST_Length
//

DEVICE ALWAYS_INLINE double length_linestring(int8_t* l,
                                              int32_t lsize,
                                              int32_t ic,
                                              int32_t isr,
                                              int32_t osr,
                                              bool geodesic,
                                              bool check_closed) {
  auto l_num_coords = lsize / compression_unit_size(ic);

  double length = 0.0;

  Point2D l0 = get_point(l, 0, ic, isr, osr);
  Point2D l2 = l0;
  for (int32_t i = 2; i < l_num_coords; i += 2) {
    Point2D l1 = l2;
    l2 = get_point(l, i, ic, isr, osr);
    double ldist = geodesic ? distance_in_meters(l1.x, l1.y, l2.x, l2.y)
                            : distance_point_point(l1.x, l1.y, l2.x, l2.y);
    length += ldist;
  }
  if (check_closed) {
    double ldist = geodesic ? distance_in_meters(l2.x, l2.y, l0.x, l0.y)
                            : distance_point_point(l2.x, l2.y, l0.x, l0.y);
    length += ldist;
  }
  return length;
}

EXTENSION_NOINLINE
double ST_Length_LineString(int8_t* coords,
                            int64_t coords_sz,
                            int32_t ic,
                            int32_t isr,
                            int32_t osr) {
  return length_linestring(coords, coords_sz, ic, isr, osr, false, false);
}

EXTENSION_NOINLINE
double ST_Length_LineString_Geodesic(int8_t* coords,
                                     int64_t coords_sz,
                                     int32_t ic,
                                     int32_t isr,
                                     int32_t osr) {
  return length_linestring(coords, coords_sz, ic, isr, osr, true, false);
}

EXTENSION_NOINLINE
double ST_Length_MultiLineString(int8_t* coords,
                                 int64_t coords_sz,
                                 int8_t* linestring_sizes_in,
                                 int64_t linestring_sizes_sz,
                                 int32_t ic,
                                 int32_t isr,
                                 int32_t osr) {
  if (linestring_sizes_sz <= 0) {
    return 0.0;
  }
  double mls_length = 0.0;

  auto next_linestring_coords = coords;

  for (int64_t l = 0; l < linestring_sizes_sz; l++) {
    auto linestring_coords = next_linestring_coords;
    auto linestring_sizes = reinterpret_cast<int32_t*>(linestring_sizes_in);
    auto linestring_num_points = linestring_sizes[l];
    auto linestring_num_coords = 2 * linestring_num_points;
    auto linestring_coords_size = linestring_num_coords * compression_unit_size(ic);
    next_linestring_coords += linestring_coords_size;
    double ls_length = length_linestring(
        linestring_coords, linestring_coords_size, ic, isr, osr, false, false);
    mls_length += ls_length;
  }

  return mls_length;
}

//
// ST_Perimeter
//

EXTENSION_NOINLINE
double ST_Perimeter_Polygon(int8_t* poly,
                            int32_t polysize,
                            int8_t* poly_ring_sizes,
                            int32_t poly_num_rings,
                            int32_t ic,
                            int32_t isr,
                            int32_t osr) {
  if (poly_num_rings <= 0) {
    return 0.0;
  }

  // Perimeter counts every ring, outer and inner (PostGIS convention).
  // Two prior bugs: the old code measured only poly_ring_sizes[0] (the
  // shell — unary.hole_area answered 40 vs oracle 48), and it read that
  // size through the int8_t* parameter directly, so rings with >127
  // vertices produced a garbage ring size.
  double perimeter = 0.0;
  auto ring_coords = poly;
  auto ring_sizes = reinterpret_cast<int32_t*>(poly_ring_sizes);
  for (auto r = 0; r < poly_num_rings; r++) {
    auto ring_coords_size = ring_sizes[r] * 2 * compression_unit_size(ic);
    perimeter +=
        length_linestring(ring_coords, ring_coords_size, ic, isr, osr, false, true);
    ring_coords += ring_coords_size;
  }
  return perimeter;
}

EXTENSION_NOINLINE
double ST_Perimeter_Polygon_Geodesic(int8_t* poly,
                                     int32_t polysize,
                                     int8_t* poly_ring_sizes_in,
                                     int32_t poly_num_rings,
                                     int32_t ic,
                                     int32_t isr,
                                     int32_t osr) {
  if (poly_num_rings <= 0) {
    return 0.0;
  }

  auto poly_ring_sizes = reinterpret_cast<int32_t*>(poly_ring_sizes_in);

  double perimeter = 0.0;
  auto ring_coords = poly;
  for (auto r = 0; r < poly_num_rings; r++) {
    auto ring_coords_size = poly_ring_sizes[r] * 2 * compression_unit_size(ic);
    perimeter += length_linestring(ring_coords, ring_coords_size, ic, isr, osr, true, true);
    ring_coords += ring_coords_size;
  }
  return perimeter;
}

DEVICE ALWAYS_INLINE double perimeter_multipolygon(int8_t* mpoly_coords,
                                                   int32_t mpoly_coords_size,
                                                   int8_t* mpoly_ring_sizes_in,
                                                   int32_t mpoly_num_rings,
                                                   int8_t* mpoly_poly_sizes,
                                                   int32_t mpoly_num_polys,
                                                   int32_t ic,
                                                   int32_t isr,
                                                   int32_t osr,
                                                   bool geodesic) {
  if (mpoly_num_polys <= 0 || mpoly_num_rings <= 0) {
    return 0.0;
  }

  double perimeter = 0.0;

  auto mpoly_ring_sizes = reinterpret_cast<int32_t*>(mpoly_ring_sizes_in);

  // Set specific poly pointers as we move through the coords/ringsizes/polyrings arrays.
  auto next_poly_coords = mpoly_coords;
  auto next_poly_ring_sizes = mpoly_ring_sizes;

  for (int32_t poly = 0; poly < mpoly_num_polys; poly++) {
    auto poly_coords = next_poly_coords;
    auto poly_ring_sizes = next_poly_ring_sizes;
    auto poly_num_rings = reinterpret_cast<int32_t*>(mpoly_poly_sizes)[poly];
    // Count number of coords in all of poly's rings, advance ring size pointer.
    int32_t poly_num_coords = 0;
    for (int32_t ring = 0; ring < poly_num_rings; ring++) {
      poly_num_coords += 2 * *next_poly_ring_sizes++;
    }
    auto poly_coords_size = poly_num_coords * compression_unit_size(ic);
    next_poly_coords += poly_coords_size;

    // Count every ring of the polygon, outer and inner.
    auto ring_coords = poly_coords;
    for (int32_t r = 0; r < poly_num_rings; r++) {
      auto ring_coords_size = poly_ring_sizes[r] * 2 * compression_unit_size(ic);
      perimeter +=
          length_linestring(ring_coords, ring_coords_size, ic, isr, osr, geodesic, true);
      ring_coords += ring_coords_size;
    }
  }

  return perimeter;
}

EXTENSION_NOINLINE
double ST_Perimeter_MultiPolygon(int8_t* mpoly_coords,
                                 int32_t mpoly_coords_size,
                                 int8_t* mpoly_ring_sizes,
                                 int32_t mpoly_num_rings,
                                 int8_t* mpoly_poly_sizes,
                                 int32_t mpoly_num_polys,
                                 int32_t ic,
                                 int32_t isr,
                                 int32_t osr) {
  return perimeter_multipolygon(mpoly_coords,
                                mpoly_coords_size,
                                mpoly_ring_sizes,
                                mpoly_num_rings,
                                mpoly_poly_sizes,
                                mpoly_num_polys,
                                ic,
                                isr,
                                osr,
                                false);
}

EXTENSION_NOINLINE
double ST_Perimeter_MultiPolygon_Geodesic(int8_t* mpoly_coords,
                                          int32_t mpoly_coords_size,
                                          int8_t* mpoly_ring_sizes,
                                          int32_t mpoly_num_rings,
                                          int8_t* mpoly_poly_sizes,
                                          int32_t mpoly_num_polys,
                                          int32_t ic,
                                          int32_t isr,
                                          int32_t osr) {
  return perimeter_multipolygon(mpoly_coords,
                                mpoly_coords_size,
                                mpoly_ring_sizes,
                                mpoly_num_rings,
                                mpoly_poly_sizes,
                                mpoly_num_polys,
                                ic,
                                isr,
                                osr,
                                true);
}

//
// ST_Area
//

DEVICE ALWAYS_INLINE double area_triangle(double x1,
                                          double y1,
                                          double x2,
                                          double y2,
                                          double x3,
                                          double y3) {
  return (x1 * y2 - x2 * y1 + x3 * y1 - x1 * y3 + x2 * y3 - x3 * y2) / 2.0;
}

DEVICE ALWAYS_INLINE double area_ring(int8_t* ring,
                                      int64_t ringsize,
                                      int32_t ic,
                                      int32_t isr,
                                      int32_t osr) {
  auto ring_num_coords = ringsize / compression_unit_size(ic);

  if (ring_num_coords < 6) {
    return 0.0;
  }

  double area = 0.0;

  Point2D p1 = get_point(ring, 0, ic, isr, osr);
  Point2D p2 = get_point(ring, 2, ic, isr, osr);
  for (int32_t i = 4; i < ring_num_coords; i += 2) {
    Point2D p3 = get_point(ring, i, ic, isr, osr);
    area += area_triangle(p1.x, p1.y, p2.x, p2.y, p3.x, p3.y);
    p2 = p3;
  }
  return area;
}

DEVICE ALWAYS_INLINE double area_polygon(int8_t* poly_coords,
                                         int32_t poly_coords_size,
                                         int8_t* poly_ring_sizes_in,
                                         int32_t poly_num_rings,
                                         int32_t ic,
                                         int32_t isr,
                                         int32_t osr) {
  if (poly_num_rings <= 0) {
    return 0.0;
  }

  double area = 0.0;
  auto ring_coords = poly_coords;
  auto poly_ring_sizes = reinterpret_cast<int32_t*>(poly_ring_sizes_in);

  // Add up the areas of all rings.
  // External ring is CCW, open - positive area.
  // Internal rings (holes) are CW, open - negative areas.
  for (int32_t r = 0; r < poly_num_rings; r++) {
    auto ring_coords_size = poly_ring_sizes[r] * 2 * compression_unit_size(ic);
    area += area_ring(ring_coords, ring_coords_size, ic, isr, osr);
    // Advance to the next ring.
    ring_coords += ring_coords_size;
  }
  return area;
}

EXTENSION_NOINLINE
double ST_Area_Polygon(int8_t* poly_coords,
                       int32_t poly_coords_size,
                       int8_t* poly_ring_sizes,
                       int32_t poly_num_rings,
                       int32_t ic,
                       int32_t isr,
                       int32_t osr) {
  return area_polygon(
      poly_coords, poly_coords_size, poly_ring_sizes, poly_num_rings, ic, isr, osr);
}

EXTENSION_NOINLINE
double ST_Area_MultiPolygon(int8_t* mpoly_coords,
                            int32_t mpoly_coords_size,
                            int8_t* mpoly_ring_sizes,
                            int32_t mpoly_num_rings,
                            int8_t* mpoly_poly_sizes_in,
                            int32_t mpoly_num_polys,
                            int32_t ic,
                            int32_t isr,
                            int32_t osr) {
  if (mpoly_num_rings <= 0 || mpoly_num_polys <= 0) {
    return 0.0;
  }

  double area = 0.0;

  auto mpoly_poly_sizes = reinterpret_cast<int32_t*>(mpoly_poly_sizes_in);

  // Set specific poly pointers as we move through the coords/ringsizes/polyrings arrays.
  auto next_poly_coords = mpoly_coords;
  auto next_poly_ring_sizes = reinterpret_cast<int32_t*>(mpoly_ring_sizes);

  for (int32_t poly = 0; poly < mpoly_num_polys; poly++) {
    auto poly_coords = next_poly_coords;
    auto poly_ring_sizes = next_poly_ring_sizes;
    auto poly_num_rings = mpoly_poly_sizes[poly];
    // Count number of coords in all of poly's rings, advance ring size pointer.
    int32_t poly_num_coords = 0;
    for (int32_t ring = 0; ring < poly_num_rings; ring++) {
      poly_num_coords += 2 * *next_poly_ring_sizes++;
    }
    auto poly_coords_size = poly_num_coords * compression_unit_size(ic);
    next_poly_coords += poly_coords_size;

    area += area_polygon(poly_coords,
                         poly_coords_size,
                         reinterpret_cast<int8_t*>(poly_ring_sizes),
                         poly_num_rings,
                         ic,
                         isr,
                         osr);
  }
  return area;
}

//
// ST_Centroid
//

// Point centroid
// - Single point - drop, otherwise calculate average coordinates for all points
// LineString centroid
// - take midpoint of each line segment
// - calculate average coordinates of all midpoints weighted by segment length
// Polygon, MultiPolygon centroid, holes..
// - weighted sum of centroids of triangles coming out of area decomposition
//
// On zero area fall back to linestring centroid
// On zero length fall back to point centroid

EXTENSION_NOINLINE
void ST_Centroid_Point(int8_t* p,
                       int32_t psize,
                       int32_t ic,
                       int32_t isr,
                       int32_t osr,
                       double* point_centroid) {
  Point2D const centroid = get_point(p, 0, ic, isr, osr);
  point_centroid[0] = centroid.x;
  point_centroid[1] = centroid.y;
}

EXTENSION_NOINLINE
void ST_Centroid_MultiPoint(int8_t* mp,
                            int32_t mpsize,
                            int32_t ic,
                            int32_t isr,
                            int32_t osr,
                            double* multipoint_centroid) {
  auto mp_num_coords = mpsize / compression_unit_size(ic);
  double x = 0.0;
  double y = 0.0;
  for (int32_t i = 0; i < mp_num_coords; i += 2) {
    Point2D mpp = get_point(mp, i, ic, isr, osr);
    x += mpp.x;  // In case of overflows on large geometries,
    y += mpp.y;  // move division into the loop
  }
  auto mp_num_points = mp_num_coords >> 1;
  multipoint_centroid[0] = x / mp_num_points;
  multipoint_centroid[1] = y / mp_num_points;
}

DEVICE ALWAYS_INLINE bool centroid_add_segment(double x1,
                                               double y1,
                                               double x2,
                                               double y2,
                                               double* length,
                                               double* linestring_centroid_sum) {
  double ldist = distance_point_point(x1, y1, x2, y2);
  *length += ldist;
  double segment_midpoint_x = (x1 + x2) / 2.0;
  double segment_midpoint_y = (y1 + y2) / 2.0;
  linestring_centroid_sum[0] += ldist * segment_midpoint_x;
  linestring_centroid_sum[1] += ldist * segment_midpoint_y;
  return true;
}

DEVICE ALWAYS_INLINE bool centroid_add_linestring(int8_t* l,
                                                  int64_t lsize,
                                                  int32_t ic,
                                                  int32_t isr,
                                                  int32_t osr,
                                                  bool closed,
                                                  double* total_length,
                                                  double* linestring_centroid_sum,
                                                  int64_t* num_points,
                                                  double* point_centroid_sum) {
  auto l_num_coords = lsize / compression_unit_size(ic);
  double length = 0.0;
  Point2D const l0 = get_point(l, 0, ic, isr, osr);
  Point2D l2 = l0;
  for (int32_t i = 2; i < l_num_coords; i += 2) {
    Point2D const l1 = l2;
    l2 = get_point(l, i, ic, isr, osr);
    centroid_add_segment(l1.x, l1.y, l2.x, l2.y, &length, linestring_centroid_sum);
  }
  if (l_num_coords > 4 && closed) {
    // Also add the closing segment between the last and the first points
    centroid_add_segment(l2.x, l2.y, l0.x, l0.y, &length, linestring_centroid_sum);
  }
  *total_length += length;
  if (length == 0.0 && l_num_coords > 0) {
    *num_points += 1;
    point_centroid_sum[0] += l0.x;
    point_centroid_sum[1] += l0.y;
  }
  return true;
}

EXTENSION_NOINLINE
void ST_Centroid_LineString(int8_t* coords,
                            int32_t coords_sz,
                            int32_t ic,
                            int32_t isr,
                            int32_t osr,
                            double* linestring_centroid) {
  double length = 0.0;
  double linestring_centroid_sum[2] = {0.0, 0.0};
  int64_t num_points = 0;
  double point_centroid_sum[2] = {0.0, 0.0};
  centroid_add_linestring(coords,
                          coords_sz,
                          ic,
                          isr,
                          osr,
                          false,  // not closed
                          &length,
                          &linestring_centroid_sum[0],
                          &num_points,
                          &point_centroid_sum[0]);
  if (length > 0) {
    linestring_centroid[0] = linestring_centroid_sum[0] / length;
    linestring_centroid[1] = linestring_centroid_sum[1] / length;
  } else if (num_points > 0) {
    linestring_centroid[0] = point_centroid_sum[0] / num_points;
    linestring_centroid[1] = point_centroid_sum[1] / num_points;
  }
}

EXTENSION_NOINLINE
void ST_Centroid_MultiLineString(int8_t* coords,
                                 int64_t coords_sz,
                                 int8_t* linestring_sizes_in,
                                 int64_t linestring_sizes_sz,
                                 int32_t ic,
                                 int32_t isr,
                                 int32_t osr,
                                 double* linestring_centroid) {
  double length = 0.0;
  double linestring_centroid_sum[2] = {0.0, 0.0};
  int64_t num_points = 0;
  double point_centroid_sum[2] = {0.0, 0.0};
  auto next_linestring_coords = coords;
  for (int64_t l = 0; l < linestring_sizes_sz; l++) {
    auto linestring_coords = next_linestring_coords;
    auto linestring_sizes = reinterpret_cast<int32_t*>(linestring_sizes_in);
    auto linestring_num_points = linestring_sizes[l];
    auto linestring_num_coords = 2 * linestring_num_points;
    auto linestring_coords_size = linestring_num_coords * compression_unit_size(ic);
    next_linestring_coords += linestring_coords_size;
    centroid_add_linestring(linestring_coords,
                            linestring_coords_size,
                            ic,
                            isr,
                            osr,
                            false,
                            &length,
                            &linestring_centroid_sum[0],
                            &num_points,
                            &point_centroid_sum[0]);
  }
  if (length > 0) {
    linestring_centroid[0] = linestring_centroid_sum[0] / length;
    linestring_centroid[1] = linestring_centroid_sum[1] / length;
  } else if (num_points > 0) {
    linestring_centroid[0] = point_centroid_sum[0] / num_points;
    linestring_centroid[1] = point_centroid_sum[1] / num_points;
  }
}

DEVICE ALWAYS_INLINE bool centroid_add_triangle(double x1,
                                                double y1,
                                                double x2,
                                                double y2,
                                                double x3,
                                                double y3,
                                                double sign,
                                                double* total_area2,
                                                double* cg3) {
  double cx = x1 + x2 + x3;
  double cy = y1 + y2 + y3;
  double area2 = x1 * y2 - x2 * y1 + x3 * y1 - x1 * y3 + x2 * y3 - x3 * y2;
  cg3[0] += sign * area2 * cx;
  cg3[1] += sign * area2 * cy;
  *total_area2 += sign * area2;
  return true;
}

DEVICE ALWAYS_INLINE bool centroid_add_ring(int8_t* ring,
                                            int64_t ringsize,
                                            int32_t ic,
                                            int32_t isr,
                                            int32_t osr,
                                            double sign,
                                            double* total_area2,
                                            double* cg3,
                                            double* total_length,
                                            double* linestring_centroid_sum,
                                            int64_t* num_points,
                                            double* point_centroid_sum) {
  auto ring_num_coords = ringsize / compression_unit_size(ic);

  if (ring_num_coords < 6) {
    return false;
  }

  Point2D p1 = get_point(ring, 0, ic, isr, osr);
  Point2D p2 = get_point(ring, 2, ic, isr, osr);
  for (int32_t i = 4; i < ring_num_coords; i += 2) {
    Point2D p3 = get_point(ring, i, ic, isr, osr);
    centroid_add_triangle(p1.x, p1.y, p2.x, p2.y, p3.x, p3.y, sign, total_area2, cg3);
    p2 = p3;
  }

  centroid_add_linestring(ring,
                          ringsize,
                          ic,
                          isr,
                          osr,
                          true,  // closed
                          total_length,
                          linestring_centroid_sum,
                          num_points,
                          point_centroid_sum);
  return true;
}

DEVICE ALWAYS_INLINE bool centroid_add_polygon(int8_t* poly_coords,
                                               int64_t poly_coords_size,
                                               int32_t* poly_ring_sizes,
                                               int64_t poly_num_rings,
                                               int32_t ic,
                                               int32_t isr,
                                               int32_t osr,
                                               double* total_area2,
                                               double* cg3,
                                               double* total_length,
                                               double* linestring_centroid_sum,
                                               int64_t* num_points,
                                               double* point_centroid_sum) {
  if (poly_num_rings <= 0) {
    return false;
  }

  auto ring_coords = poly_coords;

  for (int64_t r = 0; r < poly_num_rings; r++) {
    auto ring_coords_size = poly_ring_sizes[r] * 2 * compression_unit_size(ic);
    // Shape - positive area, holes - negative areas
    double sign = (r == 0) ? 1.0 : -1.0;
    centroid_add_ring(ring_coords,
                      ring_coords_size,
                      ic,
                      isr,
                      osr,
                      sign,
                      total_area2,
                      cg3,
                      total_length,
                      linestring_centroid_sum,
                      num_points,
                      point_centroid_sum);
    // Advance to the next ring.
    ring_coords += ring_coords_size;
  }
  return true;
}

EXTENSION_NOINLINE
void ST_Centroid_Polygon(int8_t* poly_coords,
                         int32_t poly_coords_size,
                         int32_t* poly_ring_sizes,
                         int32_t poly_num_rings,
                         int32_t ic,
                         int32_t isr,
                         int32_t osr,
                         double* poly_centroid) {
  if (poly_num_rings <= 0) {
    poly_centroid[0] = 0.0;
    poly_centroid[1] = 0.0;
  }
  double total_area2 = 0.0;
  double cg3[2] = {0.0, 0.0};
  double total_length = 0.0;
  double linestring_centroid_sum[2] = {0.0, 0.0};
  int64_t num_points = 0;
  double point_centroid_sum[2] = {0.0, 0.0};
  centroid_add_polygon(poly_coords,
                       poly_coords_size,
                       poly_ring_sizes,
                       poly_num_rings,
                       ic,
                       isr,
                       osr,
                       &total_area2,
                       &cg3[0],
                       &total_length,
                       &linestring_centroid_sum[0],
                       &num_points,
                       &point_centroid_sum[0]);

  if (total_area2 != 0.0) {
    poly_centroid[0] = cg3[0] / 3 / total_area2;
    poly_centroid[1] = cg3[1] / 3 / total_area2;
  } else if (total_length > 0.0) {
    // zero-area polygon, fall back to linear centroid
    poly_centroid[0] = linestring_centroid_sum[0] / total_length;
    poly_centroid[1] = linestring_centroid_sum[1] / total_length;
  } else if (num_points > 0) {
    // zero-area zero-length polygon, fall further back to point centroid
    poly_centroid[0] = point_centroid_sum[0] / num_points;
    poly_centroid[1] = point_centroid_sum[1] / num_points;
  } else {
    Point2D centroid = get_point(poly_coords, 0, ic, isr, osr);
    poly_centroid[0] = centroid.x;
    poly_centroid[1] = centroid.y;
  }
}

EXTENSION_NOINLINE
void ST_Centroid_MultiPolygon(int8_t* mpoly_coords,
                              int32_t mpoly_coords_size,
                              int32_t* mpoly_ring_sizes,
                              int32_t mpoly_num_rings,
                              int32_t* mpoly_poly_sizes,
                              int32_t mpoly_num_polys,
                              int32_t ic,
                              int32_t isr,
                              int32_t osr,
                              double* mpoly_centroid) {
  if (mpoly_num_rings <= 0 || mpoly_num_polys <= 0) {
    mpoly_centroid[0] = 0.0;
    mpoly_centroid[1] = 0.0;
  }

  double total_area2 = 0.0;
  double cg3[2] = {0.0, 0.0};
  double total_length = 0.0;
  double linestring_centroid_sum[2] = {0.0, 0.0};
  int64_t num_points = 0;
  double point_centroid_sum[2] = {0.0, 0.0};

  // Set specific poly pointers as we move through the coords/ringsizes/polyrings arrays.
  auto next_poly_coords = mpoly_coords;
  auto next_poly_ring_sizes = mpoly_ring_sizes;

  for (int32_t poly = 0; poly < mpoly_num_polys; poly++) {
    auto poly_coords = next_poly_coords;
    auto poly_ring_sizes = next_poly_ring_sizes;
    auto poly_num_rings = mpoly_poly_sizes[poly];
    // Count number of coords in all of poly's rings, advance ring size pointer.
    int32_t poly_num_coords = 0;
    for (int32_t ring = 0; ring < poly_num_rings; ring++) {
      poly_num_coords += 2 * *next_poly_ring_sizes++;
    }
    auto poly_coords_size = poly_num_coords * compression_unit_size(ic);
    next_poly_coords += poly_coords_size;

    centroid_add_polygon(poly_coords,
                         poly_coords_size,
                         poly_ring_sizes,
                         poly_num_rings,
                         ic,
                         isr,
                         osr,
                         &total_area2,
                         &cg3[0],
                         &total_length,
                         &linestring_centroid_sum[0],
                         &num_points,
                         &point_centroid_sum[0]);
  }

  if (total_area2 != 0.0) {
    mpoly_centroid[0] = cg3[0] / 3 / total_area2;
    mpoly_centroid[1] = cg3[1] / 3 / total_area2;
  } else if (total_length > 0.0) {
    // zero-area multipolygon, fall back to linear centroid
    mpoly_centroid[0] = linestring_centroid_sum[0] / total_length;
    mpoly_centroid[1] = linestring_centroid_sum[1] / total_length;
  } else if (num_points > 0) {
    // zero-area zero-length multipolygon, fall further back to point centroid
    mpoly_centroid[0] = point_centroid_sum[0] / num_points;
    mpoly_centroid[1] = point_centroid_sum[1] / num_points;
  } else {
    Point2D centroid = get_point(mpoly_coords, 0, ic, isr, osr);
    mpoly_centroid[0] = centroid.x;
    mpoly_centroid[1] = centroid.y;
  }
}

//
// ST_Distance
//

EXTENSION_NOINLINE
double ST_Distance_Point_Point(int8_t* p1,
                               int64_t p1size,
                               int8_t* p2,
                               int64_t p2size,
                               int32_t ic1,
                               int32_t isr1,
                               int32_t ic2,
                               int32_t isr2,
                               int32_t osr) {
  Point2D const pt1 = get_point(p1, 0, ic1, isr1, osr);
  Point2D const pt2 = get_point(p2, 0, ic2, isr2, osr);
  return distance_point_point(pt1.x, pt1.y, pt2.x, pt2.y);
}

EXTENSION_NOINLINE
double ST_Distance_Point_Point_Squared(int8_t* p1,
                                       int64_t p1size,
                                       int8_t* p2,
                                       int64_t p2size,
                                       int32_t ic1,
                                       int32_t isr1,
                                       int32_t ic2,
                                       int32_t isr2,
                                       int32_t osr) {
  Point2D const pt1 = get_point(p1, 0, ic1, isr1, osr);
  Point2D const pt2 = get_point(p2, 0, ic2, isr2, osr);
  return distance_point_point_squared(pt1.x, pt1.y, pt2.x, pt2.y);
}

EXTENSION_NOINLINE
double ST_Distance_Point_Point_Geodesic(int8_t* p1,
                                        int64_t p1size,
                                        int8_t* p2,
                                        int64_t p2size,
                                        int32_t ic1,
                                        int32_t isr1,
                                        int32_t ic2,
                                        int32_t isr2,
                                        int32_t osr) {
  Point2D const pt1 = get_point(p1, 0, ic1, 4326, 4326);
  Point2D const pt2 = get_point(p2, 0, ic2, 4326, 4326);
  return distance_in_meters(pt1.x, pt1.y, pt2.x, pt2.y);
}

EXTENSION_NOINLINE
double ST_Distance_Point_LineString_Geodesic(int8_t* p,
                                             int64_t psize,
                                             int8_t* l,
                                             int64_t lsize,
                                             int32_t ic1,
                                             int32_t isr1,
                                             int32_t ic2,
                                             int32_t isr2,
                                             int32_t osr) {
  // Currently only statically indexed LineString is supported
  Point2D const pt = get_point(p, 0, ic1, 4326, 4326);
  const auto lpoints = lsize / (2 * compression_unit_size(ic2));
  Point2D const pl = get_point(l, 2 * (lpoints - 1), ic2, 4326, 4326);
  return distance_in_meters(pt.x, pt.y, pl.x, pl.y);
}

EXTENSION_INLINE
double ST_Distance_LineString_Point_Geodesic(int8_t* l,
                                             int64_t lsize,
                                             int8_t* p,
                                             int64_t psize,
                                             int32_t ic1,
                                             int32_t isr1,
                                             int32_t ic2,
                                             int32_t isr2,
                                             int32_t osr) {
  // Currently only statically indexed LineString is supported
  return ST_Distance_Point_LineString_Geodesic(
      p, psize, l, lsize, ic2, isr2, ic1, isr1, osr);
}

EXTENSION_NOINLINE
double ST_Distance_Point_MultiPoint(int8_t* p,
                                    int64_t psize,
                                    int8_t* mp,
                                    int64_t mpsize,
                                    int32_t ic1,
                                    int32_t isr1,
                                    int32_t ic2,
                                    int32_t isr2,
                                    int32_t osr,
                                    double threshold) {
  Point2D pt = get_point(p, 0, ic1, isr1, osr);
  auto mp_num_coords = mpsize / compression_unit_size(ic2);
  Point2D mpp = get_point(mp, 0, ic2, isr2, osr);
  double dist = distance_point_point(pt.x, pt.y, mpp.x, mpp.y);
  for (int32_t i = 2; i < mp_num_coords; i += 2) {
    mpp = get_point(mp, i, ic2, isr2, osr);
    double ldist = distance_point_point(pt.x, pt.y, mpp.x, mpp.y);
    if (dist > ldist) {
      dist = ldist;
    }
    if (dist <= threshold) {
      return dist;
    }
  }
  return dist;
}

EXTENSION_NOINLINE
double ST_Distance_Point_MultiPoint_Squared(int8_t* p,
                                            int64_t psize,
                                            int8_t* mp,
                                            int64_t mpsize,
                                            int32_t ic1,
                                            int32_t isr1,
                                            int32_t ic2,
                                            int32_t isr2,
                                            int32_t osr,
                                            double threshold) {
  Point2D pt = get_point(p, 0, ic1, isr1, osr);
  auto mp_num_coords = mpsize / compression_unit_size(ic2);
  Point2D mpp = get_point(mp, 0, ic2, isr2, osr);
  double dist = distance_point_point_squared(pt.x, pt.y, mpp.x, mpp.y);
  for (int32_t i = 2; i < mp_num_coords; i += 2) {
    mpp = get_point(mp, i, ic2, isr2, osr);
    double ldist = distance_point_point_squared(pt.x, pt.y, mpp.x, mpp.y);
    if (dist > ldist) {
      dist = ldist;
    }
    if (dist <= threshold) {
      return dist;
    }
  }
  return dist;
}

DEVICE ALWAYS_INLINE double distance_point_linestring(int8_t* p,
                                                      int64_t psize,
                                                      int8_t* l,
                                                      int64_t lsize,
                                                      int32_t ic1,
                                                      int32_t isr1,
                                                      int32_t ic2,
                                                      int32_t isr2,
                                                      int32_t osr,
                                                      bool check_closed,
                                                      double threshold) {
  Point2D pt = get_point(p, 0, ic1, isr1, osr);

  auto l_num_coords = lsize / compression_unit_size(ic2);

  Point2D l1 = get_point(l, 0, ic2, isr2, osr);
  Point2D l2 = get_point(l, 2, ic2, isr2, osr);

  double dist = distance_point_line(pt.x, pt.y, l1.x, l1.y, l2.x, l2.y);
  for (int32_t i = 4; i < l_num_coords; i += 2) {
    l1 = l2;  // advance one point
    l2 = get_point(l, i, ic2, isr2, osr);
    double ldist = distance_point_line(pt.x, pt.y, l1.x, l1.y, l2.x, l2.y);
    if (dist > ldist) {
      dist = ldist;
    }
    if (dist <= threshold) {
      return dist;
    }
  }
  if (l_num_coords > 4 && check_closed) {
    // Also check distance to the closing edge between the first and the last points
    l1 = get_point(l, 0, ic2, isr2, osr);
    double ldist = distance_point_line(pt.x, pt.y, l1.x, l1.y, l2.x, l2.y);
    if (dist > ldist) {
      dist = ldist;
    }
  }
  return dist;
}

EXTENSION_NOINLINE
double ST_Distance_Point_ClosedLineString(int8_t* p,
                                          int64_t psize,
                                          int8_t* l,
                                          int64_t lsize,
                                          int32_t ic1,
                                          int32_t isr1,
                                          int32_t ic2,
                                          int32_t isr2,
                                          int32_t osr,
                                          double threshold) {
  return distance_point_linestring(
      p, psize, l, lsize, ic1, isr1, ic2, isr2, osr, true, threshold);
}

EXTENSION_NOINLINE
double ST_Distance_Point_LineString(int8_t* p,
                                    int64_t psize,
                                    int8_t* l,
                                    int64_t lsize,
                                    int32_t ic1,
                                    int32_t isr1,
                                    int32_t ic2,
                                    int32_t isr2,
                                    int32_t osr,
                                    double threshold) {
  return distance_point_linestring(
      p, psize, l, lsize, ic1, isr1, ic2, isr2, osr, false, threshold);
}

DEVICE ALWAYS_INLINE double distance_point_multilinestring(int8_t* p,
                                                           int64_t psize,
                                                           int8_t* mls,
                                                           int64_t mls_size,
                                                           int32_t* mls_ls_sizes,
                                                           int64_t mls_ls_num,
                                                           int32_t ic1,
                                                           int32_t isr1,
                                                           int32_t ic2,
                                                           int32_t isr2,
                                                           int32_t osr,
                                                           double threshold) {
  if (mls_ls_num <= 0) {
    return 0.0;
  }
  double min_distance = 0.0;

  auto next_linestring_coords = mls;

  for (int64_t l = 0; l < mls_ls_num; l++) {
    auto linestring_coords = next_linestring_coords;
    auto linestring_num_points = mls_ls_sizes[l];
    auto linestring_num_coords = 2 * linestring_num_points;
    auto linestring_coords_size = linestring_num_coords * compression_unit_size(ic2);
    next_linestring_coords += linestring_coords_size;
    double distance = distance_point_linestring(p,
                                                psize,
                                                linestring_coords,
                                                linestring_coords_size,
                                                ic1,
                                                isr1,
                                                ic2,
                                                isr2,
                                                osr,
                                                false,
                                                threshold);
    if (l == 0 || min_distance > distance) {
      min_distance = distance;
      if (tol_zero(min_distance)) {
        min_distance = 0.0;
        break;
      }
      if (min_distance <= threshold) {
        break;
      }
    }
  }

  return min_distance;
}

EXTENSION_NOINLINE
double ST_Distance_Point_MultiLineString(int8_t* p,
                                         int64_t psize,
                                         int8_t* mls,
                                         int64_t mls_size,
                                         int32_t* mls_ls_sizes,
                                         int64_t mls_ls_num,
                                         int32_t ic1,
                                         int32_t isr1,
                                         int32_t ic2,
                                         int32_t isr2,
                                         int32_t osr,
                                         double threshold) {
  return distance_point_multilinestring(p,
                                        psize,
                                        mls,
                                        mls_size,
                                        mls_ls_sizes,
                                        mls_ls_num,
                                        ic1,
                                        isr1,
                                        ic2,
                                        isr2,
                                        osr,
                                        threshold);
}

DEVICE ALWAYS_INLINE double distance_point_polygon(int8_t* p,
                                                   int64_t psize,
                                                   int8_t* poly,
                                                   int64_t polysize,
                                                   int32_t* poly_ring_sizes,
                                                   int64_t poly_num_rings,
                                                   int32_t ic1,
                                                   int32_t isr1,
                                                   int32_t ic2,
                                                   int32_t isr2,
                                                   int32_t osr,
                                                   double threshold) {
  auto exterior_ring_num_coords = polysize / compression_unit_size(ic2);
  if (poly_num_rings > 0) {
    exterior_ring_num_coords = poly_ring_sizes[0] * 2;
  }
  auto exterior_ring_coords_size = exterior_ring_num_coords * compression_unit_size(ic2);

  Point2D pt = get_point(p, 0, ic1, isr1, osr);
  if (!point_in_polygon_winding_number<double, EdgeBehavior::kIncludePointOnEdge>(
          poly, exterior_ring_num_coords, pt.x, pt.y, ic2, isr2, osr)) {
    // Outside the exterior ring
    return ST_Distance_Point_ClosedLineString(
        p, psize, poly, exterior_ring_coords_size, ic1, isr1, ic2, isr2, osr, threshold);
  }
  // Inside exterior ring
  // Advance to first interior ring
  poly += exterior_ring_coords_size;
  // Check if one of the polygon's holes contains that point
  for (int64_t r = 1; r < poly_num_rings; r++) {
    auto interior_ring_num_coords = poly_ring_sizes[r] * 2;
    auto interior_ring_coords_size =
        interior_ring_num_coords * compression_unit_size(ic2);
    if (point_in_polygon_winding_number<double, EdgeBehavior::kIncludePointOnEdge>(
            poly, interior_ring_num_coords, pt.x, pt.y, ic2, isr2, osr)) {
      // Inside an interior ring
      return ST_Distance_Point_ClosedLineString(p,
                                                psize,
                                                poly,
                                                interior_ring_coords_size,
                                                ic1,
                                                isr1,
                                                ic2,
                                                isr2,
                                                osr,
                                                threshold);
    }
    poly += interior_ring_coords_size;
  }
  return 0.0;
}

DEVICE ALWAYS_INLINE double distance_point_multipolygon(int8_t* p,
                                                        int64_t psize,
                                                        int8_t* mpoly_coords,
                                                        int64_t mpoly_coords_size,
                                                        int32_t* mpoly_ring_sizes,
                                                        int64_t mpoly_num_rings,
                                                        int32_t* mpoly_poly_sizes,
                                                        int64_t mpoly_num_polys,
                                                        int32_t ic1,
                                                        int32_t isr1,
                                                        int32_t ic2,
                                                        int32_t isr2,
                                                        int32_t osr,
                                                        double threshold) {
  if (mpoly_num_polys <= 0) {
    return 0.0;
  }
  double min_distance = 0.0;

  // Set specific poly pointers as we move through the coords/ringsizes/polyrings arrays.
  auto next_poly_coords = mpoly_coords;
  auto next_poly_ring_sizes = mpoly_ring_sizes;

  for (int64_t poly = 0; poly < mpoly_num_polys; poly++) {
    auto poly_coords = next_poly_coords;
    auto poly_ring_sizes = next_poly_ring_sizes;
    auto poly_num_rings = mpoly_poly_sizes[poly];
    // Count number of coords in all of poly's rings, advance ring size pointer.
    int32_t poly_num_coords = 0;
    for (int32_t ring = 0; ring < poly_num_rings; ring++) {
      poly_num_coords += 2 * *next_poly_ring_sizes++;
    }
    auto poly_coords_size = poly_num_coords * compression_unit_size(ic2);
    next_poly_coords += poly_coords_size;
    double distance = distance_point_polygon(p,
                                             psize,
                                             poly_coords,
                                             poly_coords_size,
                                             poly_ring_sizes,
                                             poly_num_rings,
                                             ic1,
                                             isr1,
                                             ic2,
                                             isr2,
                                             osr,
                                             threshold);
    if (poly == 0 || min_distance > distance) {
      min_distance = distance;
      if (tol_zero(min_distance)) {
        min_distance = 0.0;
        break;
      }
      if (min_distance <= threshold) {
        break;
      }
    }
  }

  return min_distance;
}

EXTENSION_NOINLINE
double ST_Distance_Point_Polygon(int8_t* p,
                                 int64_t psize,
                                 int8_t* poly,
                                 int64_t polysize,
                                 int32_t* poly_ring_sizes,
                                 int64_t poly_num_rings,
                                 int32_t ic1,
                                 int32_t isr1,
                                 int32_t ic2,
                                 int32_t isr2,
                                 int32_t osr,
                                 double threshold) {
  return distance_point_polygon(p,
                                psize,
                                poly,
                                polysize,
                                poly_ring_sizes,
                                poly_num_rings,
                                ic1,
                                isr1,
                                ic2,
                                isr2,
                                osr,
                                threshold);
}

EXTENSION_NOINLINE
double ST_Distance_Point_MultiPolygon(int8_t* p,
                                      int64_t psize,
                                      int8_t* mpoly_coords,
                                      int64_t mpoly_coords_size,
                                      int32_t* mpoly_ring_sizes,
                                      int64_t mpoly_num_rings,
                                      int32_t* mpoly_poly_sizes,
                                      int64_t mpoly_num_polys,
                                      int32_t ic1,
                                      int32_t isr1,
                                      int32_t ic2,
                                      int32_t isr2,
                                      int32_t osr,
                                      double threshold) {
  return distance_point_multipolygon(p,
                                     psize,
                                     mpoly_coords,
                                     mpoly_coords_size,
                                     mpoly_ring_sizes,
                                     mpoly_num_rings,
                                     mpoly_poly_sizes,
                                     mpoly_num_polys,
                                     ic1,
                                     isr1,
                                     ic2,
                                     isr2,
                                     osr,
                                     threshold);
}

EXTENSION_INLINE
double ST_Distance_MultiPoint_Polygon(int8_t* mp,
                                      int64_t mpsize,
                                      int8_t* poly,
                                      int64_t polysize,
                                      int32_t* poly_ring_sizes,
                                      int64_t poly_num_rings,
                                      int32_t ic1,
                                      int32_t isr1,
                                      int32_t ic2,
                                      int32_t isr2,
                                      int32_t osr,
                                      double threshold) {
  auto mp_num_coords = mpsize / compression_unit_size(ic1);
  auto* p = mp;
  auto const psize = compression_unit_size(ic1) * 2;
  auto dist = distance_point_polygon(p,
                                     psize,
                                     poly,
                                     polysize,
                                     poly_ring_sizes,
                                     poly_num_rings,
                                     ic1,
                                     isr1,
                                     ic2,
                                     isr2,
                                     osr,
                                     threshold);
  p += psize;
  for (int32_t i = 2; i < mp_num_coords; i += 2) {
    auto ldist = distance_point_polygon(p,
                                        psize,
                                        poly,
                                        polysize,
                                        poly_ring_sizes,
                                        poly_num_rings,
                                        ic1,
                                        isr1,
                                        ic2,
                                        isr2,
                                        osr,
                                        threshold);
    p += psize;
    if (dist > ldist) {
      dist = ldist;
    }
    if (dist <= threshold) {
      return dist;
    }
  }
  return dist;
}

EXTENSION_INLINE
double ST_Distance_MultiPoint_MultiPolygon(int8_t* mp,
                                           int64_t mpsize,
                                           int8_t* mpoly_coords,
                                           int64_t mpoly_coords_size,
                                           int32_t* mpoly_ring_sizes,
                                           int64_t mpoly_num_rings,
                                           int32_t* mpoly_poly_sizes,
                                           int64_t mpoly_num_polys,
                                           int32_t ic1,
                                           int32_t isr1,
                                           int32_t ic2,
                                           int32_t isr2,
                                           int32_t osr,
                                           double threshold) {
  auto mp_num_coords = mpsize / compression_unit_size(ic1);
  auto* p = mp;
  auto const psize = compression_unit_size(ic1) * 2;
  auto dist = distance_point_multipolygon(p,
                                          psize,
                                          mpoly_coords,
                                          mpoly_coords_size,
                                          mpoly_ring_sizes,
                                          mpoly_num_rings,
                                          mpoly_poly_sizes,
                                          mpoly_num_polys,
                                          ic1,
                                          isr1,
                                          ic2,
                                          isr2,
                                          osr,
                                          threshold);
  p += psize;
  for (int32_t i = 2; i < mp_num_coords; i += 2) {
    auto ldist = distance_point_multipolygon(p,
                                             psize,
                                             mpoly_coords,
                                             mpoly_coords_size,
                                             mpoly_ring_sizes,
                                             mpoly_num_rings,
                                             mpoly_poly_sizes,
                                             mpoly_num_polys,
                                             ic1,
                                             isr1,
                                             ic2,
                                             isr2,
                                             osr,
                                             threshold);
    p += psize;
    if (dist > ldist) {
      dist = ldist;
    }
    if (dist <= threshold) {
      return dist;
    }
  }
  return dist;
}

EXTENSION_INLINE
double ST_Distance_Polygon_MultiPoint(int8_t* poly,
                                      int64_t polysize,
                                      int32_t* poly_ring_sizes,
                                      int64_t poly_num_rings,
                                      int8_t* mp,
                                      int64_t mpsize,
                                      int32_t ic1,
                                      int32_t isr1,
                                      int32_t ic2,
                                      int32_t isr2,
                                      int32_t osr,
                                      double threshold) {
  return ST_Distance_MultiPoint_Polygon(mp,
                                        mpsize,
                                        poly,
                                        polysize,
                                        poly_ring_sizes,
                                        poly_num_rings,
                                        ic2,
                                        isr2,
                                        ic1,
                                        isr1,
                                        osr,
                                        threshold);
}

EXTENSION_INLINE
double ST_Distance_MultiPolygon_MultiPoint(int8_t* mpoly_coords,
                                           int64_t mpoly_coords_size,
                                           int32_t* mpoly_ring_sizes,
                                           int64_t mpoly_num_rings,
                                           int32_t* mpoly_poly_sizes,
                                           int64_t mpoly_num_polys,
                                           int8_t* mp,
                                           int64_t mpsize,
                                           int32_t ic1,
                                           int32_t isr1,
                                           int32_t ic2,
                                           int32_t isr2,
                                           int32_t osr,
                                           double threshold) {
  return ST_Distance_MultiPoint_MultiPolygon(mp,
                                             mpsize,
                                             mpoly_coords,
                                             mpoly_coords_size,
                                             mpoly_ring_sizes,
                                             mpoly_num_rings,
                                             mpoly_poly_sizes,
                                             mpoly_num_polys,
                                             ic2,
                                             isr2,
                                             ic1,
                                             isr1,
                                             osr,
                                             threshold);
}

EXTENSION_INLINE
double ST_Distance_MultiPoint_Point(int8_t* mp,
                                    int64_t mpsize,
                                    int8_t* p,
                                    int64_t psize,
                                    int32_t ic1,
                                    int32_t isr1,
                                    int32_t ic2,
                                    int32_t isr2,
                                    int32_t osr,
                                    double threshold) {
  return ST_Distance_Point_MultiPoint(
      p, psize, mp, mpsize, ic2, isr2, ic1, isr1, osr, threshold);
}

EXTENSION_INLINE
double ST_Distance_MultiPoint_Point_Squared(int8_t* mp,
                                            int64_t mpsize,
                                            int8_t* p,
                                            int64_t psize,
                                            int32_t ic1,
                                            int32_t isr1,
                                            int32_t ic2,
                                            int32_t isr2,
                                            int32_t osr,
                                            double threshold) {
  return ST_Distance_Point_MultiPoint_Squared(
      p, psize, mp, mpsize, ic2, isr2, ic1, isr1, osr, threshold);
}

EXTENSION_NOINLINE
double ST_Distance_MultiPoint_MultiPoint(int8_t* mp1,
                                         int64_t mp1size,
                                         int8_t* mp2,
                                         int64_t mp2size,
                                         int32_t ic1,
                                         int32_t isr1,
                                         int32_t ic2,
                                         int32_t isr2,
                                         int32_t osr,
                                         double threshold) {
  auto mp1_num_coords = mp1size / compression_unit_size(ic1);
  auto mp2_num_coords = mp2size / compression_unit_size(ic2);
  double dist = -1.0;
  for (int32_t i = 0; i < mp1_num_coords; i += 2) {
    Point2D mp1p = get_point(mp1, 0, ic1, isr1, osr);
    for (int32_t j = 0; j < mp2_num_coords; j += 2) {
      Point2D mp2p = get_point(mp2, 0, ic2, isr2, osr);
      double ldist = distance_point_point(mp1p.x, mp1p.y, mp2p.x, mp2p.y);
      if (dist > ldist || dist < 0.0) {
        dist = ldist;
      }
      if (dist <= threshold) {
        return dist;
      }
    }
  }
  return dist;
}

EXTENSION_NOINLINE
double ST_Distance_MultiPoint_MultiPoint_Squared(int8_t* mp1,
                                                 int64_t mp1size,
                                                 int8_t* mp2,
                                                 int64_t mp2size,
                                                 int32_t ic1,
                                                 int32_t isr1,
                                                 int32_t ic2,
                                                 int32_t isr2,
                                                 int32_t osr,
                                                 double threshold) {
  auto mp1_num_coords = mp1size / compression_unit_size(ic1);
  auto mp2_num_coords = mp2size / compression_unit_size(ic2);
  double dist = -1.0;
  for (int32_t i = 0; i < mp1_num_coords; i += 2) {
    Point2D mp1p = get_point(mp1, i, ic1, isr1, osr);
    for (int32_t j = 0; j < mp2_num_coords; j += 2) {
      Point2D mp2p = get_point(mp2, j, ic2, isr2, osr);
      double ldist = distance_point_point_squared(mp1p.x, mp1p.y, mp2p.x, mp2p.y);
      if (dist > ldist || dist < 0.0) {
        dist = ldist;
      }
      if (dist <= threshold) {
        return dist;
      }
    }
  }
  return dist;
}

EXTENSION_INLINE
double ST_Distance_MultiPoint_LineString(int8_t* mp,
                                         int64_t mpsize,
                                         int8_t* l,
                                         int64_t lsize,
                                         int32_t ic1,
                                         int32_t isr1,
                                         int32_t ic2,
                                         int32_t isr2,
                                         int32_t osr,
                                         double threshold) {
  auto mp_num_coords = mpsize / compression_unit_size(ic1);
  auto* p = mp;
  auto const psize = compression_unit_size(ic1) * 2;
  auto dist = distance_point_linestring(
      p, psize, l, lsize, ic1, isr1, ic2, isr2, osr, true, threshold);
  p += psize;
  for (int32_t i = 2; i < mp_num_coords; i += 2) {
    auto ldist = distance_point_linestring(
        p, psize, l, lsize, ic1, isr1, ic2, isr2, osr, true, threshold);
    p += psize;
    if (dist > ldist) {
      dist = ldist;
    }
    if (dist <= threshold) {
      return dist;
    }
  }
  return dist;
}

EXTENSION_INLINE
double ST_Distance_MultiPoint_MultiLineString(int8_t* mp,
                                              int64_t mpsize,
                                              int8_t* mls,
                                              int64_t mls_size,
                                              int32_t* mls_ls_sizes,
                                              int64_t mls_ls_num,
                                              int32_t ic1,
                                              int32_t isr1,
                                              int32_t ic2,
                                              int32_t isr2,
                                              int32_t osr,
                                              double threshold) {
  auto mp_num_coords = mpsize / compression_unit_size(ic1);
  auto* p = mp;
  auto const psize = compression_unit_size(ic1) * 2;
  auto dist = distance_point_multilinestring(p,
                                             psize,
                                             mls,
                                             mls_size,
                                             mls_ls_sizes,
                                             mls_ls_num,
                                             ic1,
                                             isr1,
                                             ic2,
                                             isr2,
                                             osr,
                                             threshold);
  p += psize;
  for (int32_t i = 2; i < mp_num_coords; i += 2) {
    auto ldist = distance_point_multilinestring(p,
                                                psize,
                                                mls,
                                                mls_size,
                                                mls_ls_sizes,
                                                mls_ls_num,
                                                ic1,
                                                isr1,
                                                ic2,
                                                isr2,
                                                osr,
                                                threshold);
    p += psize;
    if (dist > ldist) {
      dist = ldist;
    }
    if (dist <= threshold) {
      return dist;
    }
  }
  return dist;
}

EXTENSION_INLINE
double ST_Distance_LineString_Point(int8_t* l,
                                    int64_t lsize,
                                    int8_t* p,
                                    int64_t psize,
                                    int32_t ic1,
                                    int32_t isr1,
                                    int32_t ic2,
                                    int32_t isr2,
                                    int32_t osr,
                                    double threshold) {
  return ST_Distance_Point_LineString(
      p, psize, l, lsize, ic2, isr2, ic1, isr1, osr, threshold);
}

EXTENSION_INLINE
double ST_Distance_LineString_MultiPoint(int8_t* l,
                                         int64_t lsize,
                                         int8_t* mp,
                                         int64_t mpsize,
                                         int32_t ic1,
                                         int32_t isr1,
                                         int32_t ic2,
                                         int32_t isr2,
                                         int32_t osr,
                                         double threshold) {
  return ST_Distance_MultiPoint_LineString(
      mp, mpsize, l, lsize, ic2, isr2, ic1, isr1, osr, threshold);
}

EXTENSION_INLINE
double ST_Distance_MultiLineString_MultiPoint(int8_t* mls,
                                              int64_t mls_size,
                                              int32_t* mls_ls_sizes,
                                              int64_t mls_ls_num,
                                              int8_t* mp,
                                              int64_t mpsize,
                                              int32_t ic1,
                                              int32_t isr1,
                                              int32_t ic2,
                                              int32_t isr2,
                                              int32_t osr,
                                              double threshold) {
  return ST_Distance_MultiPoint_MultiLineString(mp,
                                                mpsize,
                                                mls,
                                                mls_size,
                                                mls_ls_sizes,
                                                mls_ls_num,
                                                ic2,
                                                isr2,
                                                ic1,
                                                isr1,
                                                osr,
                                                threshold);
}

EXTENSION_NOINLINE
double ST_Distance_LineString_LineString(int8_t* l1,
                                         int64_t l1size,
                                         int8_t* l2,
                                         int64_t l2size,
                                         int32_t ic1,
                                         int32_t isr1,
                                         int32_t ic2,
                                         int32_t isr2,
                                         int32_t osr,
                                         double threshold) {
  auto l1_num_coords = l1size / compression_unit_size(ic1);
  auto l2_num_coords = l2size / compression_unit_size(ic2);

  double threshold_squared = threshold * threshold;
  double dist_squared = 0.0;
  Point2D l11 = get_point(l1, 0, ic1, isr1, osr);
  for (int32_t i1 = 2; i1 < l1_num_coords; i1 += 2) {
    Point2D l12 = get_point(l1, i1, ic1, isr1, osr);
    Point2D l21 = get_point(l2, 0, ic2, isr2, osr);
    for (int32_t i2 = 2; i2 < l2_num_coords; i2 += 2) {
      Point2D l22 = get_point(l2, i2, ic2, isr2, osr);

      // double ldist_squared =
      //    distance_line_line_squared(l11x, l11y, l12x, l12y, l21x, l21y, l22x, l22y);
      // TODO: fix distance_line_line_squared
      double ldist =
          distance_line_line(l11.x, l11.y, l12.x, l12.y, l21.x, l21.y, l22.x, l22.y);
      double ldist_squared = ldist * ldist;

      if (i1 == 2 && i2 == 2) {
        dist_squared = ldist_squared;  // initialize dist with distance between the first
                                       // two segments
      } else if (dist_squared > ldist_squared) {
        dist_squared = ldist_squared;
      }
      if (tol_zero(dist_squared, TOLERANCE_DEFAULT_SQUARED)) {
        return 0.0;  // Segments touch, short-circuit
      }
      if (dist_squared <= threshold_squared) {
        // If threashold_squared is defined and the calculated dist_squared dips under it,
        // short-circuit and return it
        return sqrt(dist_squared);
      }

      l21 = l22;  // advance to the next point on l2
    }

    l11 = l12;  // advance to the next point on l1
  }
  return sqrt(dist_squared);
}

EXTENSION_NOINLINE
double ST_Distance_LineString_Polygon(int8_t* l,
                                      int64_t lsize,
                                      int8_t* poly_coords,
                                      int64_t poly_coords_size,
                                      int32_t* poly_ring_sizes,
                                      int64_t poly_num_rings,
                                      int32_t ic1,
                                      int32_t isr1,
                                      int32_t ic2,
                                      int32_t isr2,
                                      int32_t osr,
                                      double threshold) {
  auto lnum_coords = lsize / compression_unit_size(ic1);
  auto psize = 2 * compression_unit_size(ic1);
  auto min_distance =
      ST_Distance_Point_Polygon(l,  // pointer to start of linestring for first point
                                psize,
                                poly_coords,
                                poly_coords_size,
                                poly_ring_sizes,
                                poly_num_rings,
                                ic1,
                                isr1,
                                ic2,
                                isr2,
                                osr,
                                threshold);
  if (tol_zero(min_distance)) {
    // Linestring's first point is inside the poly
    return 0.0;
  }
  if (min_distance <= threshold) {
    return min_distance;
  }

  // Otherwise, linestring's first point is outside the external ring or inside
  // an internal ring. Measure minimum distance between linestring segments and
  // poly rings. Crossing a ring zeroes the distance and causes an early return.
  auto poly_ring_coords = poly_coords;
  for (int64_t r = 0; r < poly_num_rings; r++) {
    int64_t poly_ring_num_coords = poly_ring_sizes[r] * 2;

    auto distance = distance_ring_linestring(poly_ring_coords,
                                             poly_ring_num_coords,
                                             l,
                                             lnum_coords,
                                             ic2,
                                             isr2,
                                             ic1,
                                             isr1,
                                             osr,
                                             threshold);
    if (min_distance > distance) {
      min_distance = distance;
      if (tol_zero(min_distance)) {
        return 0.0;
      }
      if (min_distance <= threshold) {
        return min_distance;
      }
    }

    poly_ring_coords += poly_ring_num_coords * compression_unit_size(ic2);
  }

  return min_distance;
}

EXTENSION_NOINLINE
double ST_Distance_LineString_MultiPolygon(int8_t* l,
                                           int64_t lsize,
                                           int8_t* mpoly_coords,
                                           int64_t mpoly_coords_size,
                                           int32_t* mpoly_ring_sizes,
                                           int64_t mpoly_num_rings,
                                           int32_t* mpoly_poly_sizes,
                                           int64_t mpoly_num_polys,
                                           int32_t ic1,
                                           int32_t isr1,
                                           int32_t ic2,
                                           int32_t isr2,
                                           int32_t osr,
                                           double threshold) {
  // TODO: revisit implementation, cover all cases
  double min_distance = 0.0;

  // Set specific poly pointers as we move through the coords/ringsizes/polyrings arrays.
  auto next_poly_coords = mpoly_coords;
  auto next_poly_ring_sizes = mpoly_ring_sizes;

  for (int64_t poly = 0; poly < mpoly_num_polys; poly++) {
    auto poly_coords = next_poly_coords;
    auto poly_ring_sizes = next_poly_ring_sizes;
    auto poly_num_rings = mpoly_poly_sizes[poly];
    // Count number of coords in all of poly's rings, advance ring size pointer.
    int32_t poly_num_coords = 0;
    for (int32_t ring = 0; ring < poly_num_rings; ring++) {
      poly_num_coords += 2 * *next_poly_ring_sizes++;
    }
    auto poly_coords_size = poly_num_coords * compression_unit_size(ic2);
    next_poly_coords += poly_coords_size;
    double distance = ST_Distance_LineString_Polygon(l,
                                                     lsize,
                                                     poly_coords,
                                                     poly_coords_size,
                                                     poly_ring_sizes,
                                                     poly_num_rings,
                                                     ic1,
                                                     isr1,
                                                     ic2,
                                                     isr2,
                                                     osr,
                                                     threshold);
    if (poly == 0 || min_distance > distance) {
      min_distance = distance;
      if (tol_zero(min_distance)) {
        min_distance = 0.0;
        break;
      }
      if (min_distance <= threshold) {
        return min_distance;
      }
    }
  }

  return min_distance;
}

EXTENSION_INLINE
double ST_Distance_MultiLineString_Point(int8_t* mls,
                                         int64_t mls_size,
                                         int32_t* mls_ls_sizes,
                                         int64_t mls_ls_num,
                                         int8_t* p,
                                         int64_t psize,
                                         int32_t ic1,
                                         int32_t isr1,
                                         int32_t ic2,
                                         int32_t isr2,
                                         int32_t osr,
                                         double threshold) {
  return ST_Distance_Point_MultiLineString(p,
                                           psize,
                                           mls,
                                           mls_size,
                                           mls_ls_sizes,
                                           mls_ls_num,
                                           ic2,
                                           isr2,
                                           ic1,
                                           isr1,
                                           osr,
                                           threshold);
}

EXTENSION_INLINE
double ST_Distance_Polygon_Point(int8_t* poly_coords,
                                 int64_t poly_coords_size,
                                 int32_t* poly_ring_sizes,
                                 int64_t poly_num_rings,
                                 int8_t* p,
                                 int64_t psize,
                                 int32_t ic1,
                                 int32_t isr1,
                                 int32_t ic2,
                                 int32_t isr2,
                                 int32_t osr,
                                 double threshold) {
  return ST_Distance_Point_Polygon(p,
                                   psize,
                                   poly_coords,
                                   poly_coords_size,
                                   poly_ring_sizes,
                                   poly_num_rings,
                                   ic2,
                                   isr2,
                                   ic1,
                                   isr1,
                                   osr,
                                   threshold);
}

EXTENSION_INLINE
double ST_Distance_Polygon_LineString(int8_t* poly_coords,
                                      int64_t poly_coords_size,
                                      int32_t* poly_ring_sizes,
                                      int64_t poly_num_rings,
                                      int8_t* l,
                                      int64_t lsize,
                                      int32_t ic1,
                                      int32_t isr1,
                                      int32_t ic2,
                                      int32_t isr2,
                                      int32_t osr,
                                      double threshold) {
  return ST_Distance_LineString_Polygon(l,
                                        lsize,
                                        poly_coords,
                                        poly_coords_size,
                                        poly_ring_sizes,
                                        poly_num_rings,
                                        ic2,
                                        isr2,
                                        ic1,
                                        isr2,
                                        osr,
                                        threshold);
}

EXTENSION_NOINLINE
double ST_Distance_Polygon_Polygon(int8_t* poly1_coords,
                                   int64_t poly1_coords_size,
                                   int32_t* poly1_ring_sizes,
                                   int64_t poly1_num_rings,
                                   int8_t* poly2_coords,
                                   int64_t poly2_coords_size,
                                   int32_t* poly2_ring_sizes,
                                   int64_t poly2_num_rings,
                                   int32_t ic1,
                                   int32_t isr1,
                                   int32_t ic2,
                                   int32_t isr2,
                                   int32_t osr,
                                   double threshold) {
  // Check the first point of each poly against the other entire poly. If either is
  // enclosed by the other, this indicates either partial overlap in the region of that
  // first point, or complete enclosure, and we can early-out with zero. If both first
  // points are outside the other poly, there may still be overlap elsewhere, so we fall
  // through to the brute-force ring-to-ring tests.

  auto poly1_first_point_coords = poly1_coords;
  auto poly1_first_point_coords_size = compression_unit_size(ic1) * 2;
  auto poly2_first_point_coords = poly2_coords;
  auto poly2_first_point_coords_size = compression_unit_size(ic2) * 2;
  auto min_distance12 = ST_Distance_Polygon_Point(poly1_coords,
                                                  poly1_coords_size,
                                                  poly1_ring_sizes,
                                                  poly1_num_rings,
                                                  poly2_first_point_coords,
                                                  poly2_first_point_coords_size,
                                                  ic1,
                                                  isr1,
                                                  ic2,
                                                  isr2,
                                                  osr,
                                                  threshold);
  auto min_distance21 = ST_Distance_Polygon_Point(poly2_coords,
                                                  poly2_coords_size,
                                                  poly2_ring_sizes,
                                                  poly2_num_rings,
                                                  poly1_first_point_coords,
                                                  poly1_first_point_coords_size,
                                                  ic2,
                                                  isr2,
                                                  ic1,
                                                  isr1,
                                                  osr,
                                                  threshold);
  auto min_distance = std::min(min_distance12, min_distance21);
  if (tol_zero(min_distance)) {
    return 0.0;
  }
  if (min_distance <= threshold) {
    return min_distance;
  }

  // If we get this far, then both poly's first points are exterior to the other poly,
  // either outside their outer ring, or in a hole. This means there is no complete
  // enclosure of one poly by the other, but there could still be overlap.
  //
  // Then we iterate all combinations of rings (outer and inner) and check distance. If
  // all those distances are non-zero, there is no overlap, and the minimum distance found
  // is the desired final value. If any of the distances are zero, this means touching or
  // intersection, and we can early-out with zero.

  auto poly1_ring_coords = poly1_coords;
  for (int64_t r1 = 0; r1 < poly1_num_rings; r1++) {
    int64_t poly1_ring_num_coords = poly1_ring_sizes[r1] * 2;

    auto poly2_ring_coords = poly2_coords;
    for (int64_t r2 = 0; r2 < poly2_num_rings; r2++) {
      int64_t poly2_ring_num_coords = poly2_ring_sizes[r2] * 2;

      auto distance = distance_ring_ring(poly1_ring_coords,
                                         poly1_ring_num_coords,
                                         poly2_ring_coords,
                                         poly2_ring_num_coords,
                                         ic1,
                                         isr1,
                                         ic2,
                                         isr2,
                                         osr,
                                         threshold);
      if (min_distance > distance) {
        min_distance = distance;
        if (tol_zero(min_distance)) {
          return 0.0;
        }
        if (min_distance <= threshold) {
          return min_distance;
        }
      }

      poly2_ring_coords += poly2_ring_num_coords * compression_unit_size(ic2);
    }

    poly1_ring_coords += poly1_ring_num_coords * compression_unit_size(ic1);
  }

  return min_distance;
}

EXTENSION_NOINLINE
double ST_Distance_Polygon_MultiPolygon(int8_t* poly1_coords,
                                        int64_t poly1_coords_size,
                                        int32_t* poly1_ring_sizes,
                                        int64_t poly1_num_rings,
                                        int8_t* mpoly_coords,
                                        int64_t mpoly_coords_size,
                                        int32_t* mpoly_ring_sizes,
                                        int64_t mpoly_num_rings,
                                        int32_t* mpoly_poly_sizes,
                                        int64_t mpoly_num_polys,
                                        int32_t ic1,
                                        int32_t isr1,
                                        int32_t ic2,
                                        int32_t isr2,
                                        int32_t osr,
                                        double threshold) {
  double min_distance = 0.0;

  // Set specific poly pointers as we move through the coords/ringsizes/polyrings arrays.
  auto next_poly_coords = mpoly_coords;
  auto next_poly_ring_sizes = mpoly_ring_sizes;

  for (int64_t poly = 0; poly < mpoly_num_polys; poly++) {
    auto poly_coords = next_poly_coords;
    auto poly_ring_sizes = next_poly_ring_sizes;
    auto poly_num_rings = mpoly_poly_sizes[poly];
    // Count number of coords in all of poly's rings, advance ring size pointer.
    int32_t poly_num_coords = 0;
    for (int32_t ring = 0; ring < poly_num_rings; ring++) {
      poly_num_coords += 2 * *next_poly_ring_sizes++;
    }
    auto poly_coords_size = poly_num_coords * compression_unit_size(ic2);
    next_poly_coords += poly_coords_size;
    double distance = ST_Distance_Polygon_Polygon(poly1_coords,
                                                  poly1_coords_size,
                                                  poly1_ring_sizes,
                                                  poly1_num_rings,
                                                  poly_coords,
                                                  poly_coords_size,
                                                  poly_ring_sizes,
                                                  poly_num_rings,
                                                  ic1,
                                                  isr1,
                                                  ic2,
                                                  isr2,
                                                  osr,
                                                  threshold);
    if (poly == 0 || min_distance > distance) {
      min_distance = distance;
      if (tol_zero(min_distance)) {
        min_distance = 0.0;
        break;
      }
      if (min_distance <= threshold) {
        break;
      }
    }
  }

  return min_distance;
}

EXTENSION_INLINE
double ST_Distance_MultiPolygon_Point(int8_t* mpoly_coords,
                                      int64_t mpoly_coords_size,
                                      int32_t* mpoly_ring_sizes,
                                      int64_t mpoly_num_rings,
                                      int32_t* mpoly_poly_sizes,
                                      int64_t mpoly_num_polys,
                                      int8_t* p,
                                      int64_t psize,
                                      int32_t ic1,
                                      int32_t isr1,
                                      int32_t ic2,
                                      int32_t isr2,
                                      int32_t osr,
                                      double threshold) {
  return ST_Distance_Point_MultiPolygon(p,
                                        psize,
                                        mpoly_coords,
                                        mpoly_coords_size,
                                        mpoly_ring_sizes,
                                        mpoly_num_rings,
                                        mpoly_poly_sizes,
                                        mpoly_num_polys,
                                        ic2,
                                        isr2,
                                        ic1,
                                        isr1,
                                        osr,
                                        threshold);
}

EXTENSION_INLINE
double ST_Distance_MultiPolygon_LineString(int8_t* mpoly_coords,
                                           int64_t mpoly_coords_size,
                                           int32_t* mpoly_ring_sizes,
                                           int64_t mpoly_num_rings,
                                           int32_t* mpoly_poly_sizes,
                                           int64_t mpoly_num_polys,
                                           int8_t* l,
                                           int64_t lsize,
                                           int32_t ic1,
                                           int32_t isr1,
                                           int32_t ic2,
                                           int32_t isr2,
                                           int32_t osr,
                                           double threshold) {
  return ST_Distance_LineString_MultiPolygon(l,
                                             lsize,
                                             mpoly_coords,
                                             mpoly_coords_size,
                                             mpoly_ring_sizes,
                                             mpoly_num_rings,
                                             mpoly_poly_sizes,
                                             mpoly_num_polys,
                                             ic2,
                                             isr2,
                                             ic1,
                                             isr1,
                                             osr,
                                             threshold);
}

EXTENSION_INLINE
double ST_Distance_MultiPolygon_Polygon(int8_t* mpoly_coords,
                                        int64_t mpoly_coords_size,
                                        int32_t* mpoly_ring_sizes,
                                        int64_t mpoly_num_rings,
                                        int32_t* mpoly_poly_sizes,
                                        int64_t mpoly_num_polys,
                                        int8_t* poly1_coords,
                                        int64_t poly1_coords_size,
                                        int32_t* poly1_ring_sizes,
                                        int64_t poly1_num_rings,
                                        int32_t ic1,
                                        int32_t isr1,
                                        int32_t ic2,
                                        int32_t isr2,
                                        int32_t osr,
                                        double threshold) {
  return ST_Distance_Polygon_MultiPolygon(poly1_coords,
                                          poly1_coords_size,
                                          poly1_ring_sizes,
                                          poly1_num_rings,
                                          mpoly_coords,
                                          mpoly_coords_size,
                                          mpoly_ring_sizes,
                                          mpoly_num_rings,
                                          mpoly_poly_sizes,
                                          mpoly_num_polys,
                                          ic2,
                                          isr2,
                                          ic1,
                                          isr1,
                                          osr,
                                          threshold);
}

EXTENSION_NOINLINE
double ST_Distance_MultiPolygon_MultiPolygon(int8_t* mpoly1_coords,
                                             int64_t mpoly1_coords_size,
                                             int32_t* mpoly1_ring_sizes,
                                             int64_t mpoly1_num_rings,
                                             int32_t* mpoly1_poly_sizes,
                                             int64_t mpoly1_num_polys,
                                             int8_t* mpoly2_coords,
                                             int64_t mpoly2_coords_size,
                                             int32_t* mpoly2_ring_sizes,
                                             int64_t mpoly2_num_rings,
                                             int32_t* mpoly2_poly_sizes,
                                             int64_t mpoly2_num_polys,
                                             int32_t ic1,
                                             int32_t isr1,
                                             int32_t ic2,
                                             int32_t isr2,
                                             int32_t osr,
                                             double threshold) {
  double min_distance = 0.0;

  // Set specific poly pointers as we move through mpoly1's coords/ringsizes/polyrings
  // arrays.
  auto next_poly_coords = mpoly1_coords;
  auto next_poly_ring_sizes = mpoly1_ring_sizes;

  for (int64_t poly = 0; poly < mpoly1_num_polys; poly++) {
    auto poly_coords = next_poly_coords;
    auto poly_ring_sizes = next_poly_ring_sizes;
    auto poly_num_rings = mpoly1_poly_sizes[poly];
    // Count number of coords in all of poly's rings, advance ring size pointer.
    int32_t poly_num_coords = 0;
    for (int32_t ring = 0; ring < poly_num_rings; ring++) {
      poly_num_coords += 2 * *next_poly_ring_sizes++;
    }
    auto poly_coords_size = poly_num_coords * compression_unit_size(ic1);
    next_poly_coords += poly_coords_size;
    double distance = ST_Distance_Polygon_MultiPolygon(poly_coords,
                                                       poly_coords_size,
                                                       poly_ring_sizes,
                                                       poly_num_rings,
                                                       mpoly2_coords,
                                                       mpoly2_coords_size,
                                                       mpoly2_ring_sizes,
                                                       mpoly2_num_rings,
                                                       mpoly2_poly_sizes,
                                                       mpoly2_num_polys,
                                                       ic1,
                                                       isr1,
                                                       ic2,
                                                       isr2,
                                                       osr,
                                                       threshold);
    if (poly == 0 || min_distance > distance) {
      min_distance = distance;
      if (tol_zero(min_distance)) {
        min_distance = 0.0;
        break;
      }
      if (min_distance <= threshold) {
        break;
      }
    }
  }

  return min_distance;
}

EXTENSION_NOINLINE
double ST_Distance_MultiLineString_MultiLineString(int8_t* mls1,
                                                   int64_t mls1size,
                                                   int32_t* mls1_ls_sizes,
                                                   int64_t mls1_ls_num,
                                                   int8_t* mls2,
                                                   int64_t mls2size,
                                                   int32_t* mls2_ls_sizes,
                                                   int64_t mls2_ls_num,
                                                   int32_t ic1,
                                                   int32_t isr1,
                                                   int32_t ic2,
                                                   int32_t isr2,
                                                   int32_t osr,
                                                   double threshold) {
  return 0.0;
}

//
// ST_DWithin
//

EXTENSION_INLINE
bool ST_DWithin_Point_Point(int8_t* p1,
                            int64_t p1size,
                            int8_t* p2,
                            int64_t p2size,
                            int32_t ic1,
                            int32_t isr1,
                            int32_t ic2,
                            int32_t isr2,
                            int32_t osr,
                            double distance_within) {
  return ST_Distance_Point_Point_Squared(
             p1, p1size, p2, p2size, ic1, isr1, ic2, isr2, osr) <=
         distance_within * distance_within;
}

EXTENSION_INLINE
bool ST_DWithin_Point_Point_Geodesic(int8_t* p1,
                                     int64_t p1size,
                                     int8_t* p2,
                                     int64_t p2size,
                                     int32_t ic1,
                                     int32_t isr1,
                                     int32_t ic2,
                                     int32_t isr2,
                                     int32_t osr,
                                     double distance_within) {
  auto dist_meters =
      ST_Distance_Point_Point_Geodesic(p1, p1size, p2, p2size, ic1, isr1, ic2, isr2, osr);
  return (dist_meters <= distance_within);
}

EXTENSION_INLINE
bool ST_DWithin_Point_LineString(int8_t* p1,
                                 int64_t p1size,
                                 int8_t* l2,
                                 int64_t l2size,
                                 double* l2bounds,
                                 int64_t l2bounds_size,
                                 int32_t ic1,
                                 int32_t isr1,
                                 int32_t ic2,
                                 int32_t isr2,
                                 int32_t osr,
                                 double distance_within) {
  if (l2bounds) {
    // Bounding boxes need to be transformed to output SR before proximity check
    if (!point_dwithin_box(
            p1, p1size, ic1, isr1, l2bounds, l2bounds_size, isr2, osr, distance_within)) {
      return false;
    }
  }

  // May need to adjust the threshold by TOLERANCE_DEFAULT
  const double threshold = distance_within;
  return ST_Distance_Point_LineString(
             p1, p1size, l2, l2size, ic1, isr1, ic2, isr2, osr, threshold) <=
         distance_within;
}

EXTENSION_INLINE
bool ST_DWithin_Point_Polygon(int8_t* p,
                              int64_t psize,
                              int8_t* poly_coords,
                              int64_t poly_coords_size,
                              int32_t* poly_ring_sizes,
                              int64_t poly_num_rings,
                              double* poly_bounds,
                              int64_t poly_bounds_size,
                              int32_t ic1,
                              int32_t isr1,
                              int32_t ic2,
                              int32_t isr2,
                              int32_t osr,
                              double distance_within) {
  if (poly_bounds) {
    if (!point_dwithin_box(p,
                           psize,
                           ic1,
                           isr1,
                           poly_bounds,
                           poly_bounds_size,
                           isr2,
                           osr,
                           distance_within)) {
      return false;
    }
  }

  // May need to adjust the threshold by TOLERANCE_DEFAULT
  const double threshold = distance_within;
  return ST_Distance_Point_Polygon(p,
                                   psize,
                                   poly_coords,
                                   poly_coords_size,
                                   poly_ring_sizes,
                                   poly_num_rings,
                                   ic1,
                                   isr1,
                                   ic2,
                                   isr2,
                                   osr,
                                   threshold) <= distance_within;
}

EXTENSION_INLINE
bool ST_DWithin_Point_MultiPolygon(int8_t* p,
                                   int64_t psize,
                                   int8_t* mpoly_coords,
                                   int64_t mpoly_coords_size,
                                   int32_t* mpoly_ring_sizes,
                                   int64_t mpoly_num_rings,
                                   int32_t* mpoly_poly_sizes,
                                   int64_t mpoly_num_polys,
                                   double* mpoly_bounds,
                                   int64_t mpoly_bounds_size,
                                   int32_t ic1,
                                   int32_t isr1,
                                   int32_t ic2,
                                   int32_t isr2,
                                   int32_t osr,
                                   double distance_within) {
  if (mpoly_bounds) {
    if (!point_dwithin_box(p,
                           psize,
                           ic1,
                           isr1,
                           mpoly_bounds,
                           mpoly_bounds_size,
                           isr2,
                           osr,
                           distance_within)) {
      return false;
    }
  }

  // May need to adjust the threshold by TOLERANCE_DEFAULT
  const double threshold = distance_within;
  return ST_Distance_Point_MultiPolygon(p,
                                        psize,
                                        mpoly_coords,
                                        mpoly_coords_size,
                                        mpoly_ring_sizes,
                                        mpoly_num_rings,
                                        mpoly_poly_sizes,
                                        mpoly_num_polys,
                                        ic1,
                                        isr1,
                                        ic2,
                                        isr2,
                                        osr,
                                        threshold) <= distance_within;
}

EXTENSION_INLINE
bool ST_DWithin_LineString_LineString(int8_t* l1,
                                      int64_t l1size,
                                      double* l1bounds,
                                      int64_t l1bounds_size,
                                      int8_t* l2,
                                      int64_t l2size,
                                      double* l2bounds,
                                      int64_t l2bounds_size,
                                      int32_t ic1,
                                      int32_t isr1,
                                      int32_t ic2,
                                      int32_t isr2,
                                      int32_t osr,
                                      double distance_within) {
  if (l1bounds && l2bounds) {
    // Bounding boxes need to be transformed to output SR before proximity check
    if (!box_dwithin_box(l1bounds,
                         l1bounds_size,
                         isr1,
                         l2bounds,
                         l2bounds_size,
                         isr2,
                         osr,
                         distance_within)) {
      return false;
    }
  }

  // May need to adjust the threshold by TOLERANCE_DEFAULT
  const double threshold = distance_within;
  return ST_Distance_LineString_LineString(
             l1, l1size, l2, l2size, ic1, isr1, ic2, isr2, osr, threshold) <=
         distance_within;
}

EXTENSION_INLINE
bool ST_DWithin_LineString_Polygon(int8_t* l1,
                                   int64_t l1size,
                                   double* l1bounds,
                                   int64_t l1bounds_size,
                                   int8_t* poly_coords,
                                   int64_t poly_coords_size,
                                   int32_t* poly_ring_sizes,
                                   int64_t poly_num_rings,
                                   double* poly_bounds,
                                   int64_t poly_bounds_size,
                                   int32_t ic1,
                                   int32_t isr1,
                                   int32_t ic2,
                                   int32_t isr2,
                                   int32_t osr,
                                   double distance_within) {
  if (l1bounds && poly_bounds) {
    // Bounding boxes need to be transformed to output SR before proximity check
    if (!box_dwithin_box(l1bounds,
                         l1bounds_size,
                         isr1,
                         poly_bounds,
                         poly_bounds_size,
                         isr2,
                         osr,
                         distance_within)) {
      return false;
    }
  }

  // First, assume the entire linestring is relevant.
  CoordData l1_relevant_section{l1, l1size};
  // Mitigation for very long linestrings (5+ segments: think highways, powerlines)
  if (poly_bounds && l1size > 12 * compression_unit_size(ic1)) {
    // Before diving into distance calculations, try to trim the linestring just to
    // segments whose bounding boxes overlap the threshold-buffered poly bounding box.
    l1_relevant_section = trim_linestring_to_buffered_box(
        l1, l1size, ic1, isr1, poly_bounds, poly_bounds_size, isr2, osr, distance_within);
    if (!l1_relevant_section.ptr) {
      // The big short-circuit: if not a single segment's bounding box overlaped
      // with buffered poly bounding box, then it means that the entire linestring
      // doesn't come close enough to the polygon to be within distance.
      // The global bounding boxes for the input geometries may overlap but the linestring
      // never gets close enough to the poly to require an actual distance calculation.
      return false;
    }
  }

  // May need to adjust the threshold by TOLERANCE_DEFAULT
  const double threshold = distance_within;
  return ST_Distance_LineString_Polygon(l1_relevant_section.ptr,
                                        l1_relevant_section.size,
                                        poly_coords,
                                        poly_coords_size,
                                        poly_ring_sizes,
                                        poly_num_rings,
                                        ic1,
                                        isr1,
                                        ic2,
                                        isr2,
                                        osr,
                                        threshold) <= distance_within;
}

EXTENSION_INLINE
bool ST_DWithin_LineString_MultiPolygon(int8_t* l1,
                                        int64_t l1size,
                                        double* l1bounds,
                                        int64_t l1bounds_size,
                                        int8_t* mpoly_coords,
                                        int64_t mpoly_coords_size,
                                        int32_t* mpoly_ring_sizes,
                                        int64_t mpoly_num_rings,
                                        int32_t* mpoly_poly_sizes,
                                        int64_t mpoly_num_polys,
                                        double* mpoly_bounds,
                                        int64_t mpoly_bounds_size,
                                        int32_t ic1,
                                        int32_t isr1,
                                        int32_t ic2,
                                        int32_t isr2,
                                        int32_t osr,
                                        double distance_within) {
  if (l1bounds && mpoly_bounds) {
    // Bounding boxes need to be transformed to output SR before proximity check
    if (!box_dwithin_box(l1bounds,
                         l1bounds_size,
                         isr1,
                         mpoly_bounds,
                         mpoly_bounds_size,
                         isr2,
                         osr,
                         distance_within)) {
      return false;
    }
  }

  // First, assume the entire linestring is relevant.
  CoordData l1_relevant_section{l1, l1size};
  // Mitigation for very long linestrings (5+ segments: think highways, powerlines)
  if (mpoly_bounds && l1size > 12 * compression_unit_size(ic1)) {
    // Before diving into distance calculations, try to trim the linestring just to
    // segments whose bounding boxes overlap the threshold-buffered mpoly bounding box.
    l1_relevant_section = trim_linestring_to_buffered_box(l1,
                                                          l1size,
                                                          ic1,
                                                          isr1,
                                                          mpoly_bounds,
                                                          mpoly_bounds_size,
                                                          isr2,
                                                          osr,
                                                          distance_within);
    if (!l1_relevant_section.ptr) {
      // The big short-circuit: if not a single segment's bounding box overlaped
      // with buffered mpoly bounding box, then it means that the entire linestring
      // doesn't come close enough to the multipolygon to be within distance.
      // The global bounding boxes for the input geometries may overlap but the linestring
      // never gets close enough to the mpoly to require an actual distance calculation.
      return false;
    }
  }

  // Run distance calculation but only on the linestring section that is relevant.
  // May need to adjust the threshold by TOLERANCE_DEFAULT
  const double threshold = distance_within;
  return ST_Distance_LineString_MultiPolygon(l1_relevant_section.ptr,
                                             l1_relevant_section.size,
                                             mpoly_coords,
                                             mpoly_coords_size,
                                             mpoly_ring_sizes,
                                             mpoly_num_rings,
                                             mpoly_poly_sizes,
                                             mpoly_num_polys,
                                             ic1,
                                             isr1,
                                             ic2,
                                             isr2,
                                             osr,
                                             threshold) <= distance_within;
}

EXTENSION_INLINE
bool ST_DWithin_Polygon_Polygon(int8_t* poly1_coords,
                                int64_t poly1_coords_size,
                                int32_t* poly1_ring_sizes,
                                int64_t poly1_num_rings,
                                double* poly1_bounds,
                                int64_t poly1_bounds_size,
                                int8_t* poly2_coords,
                                int64_t poly2_coords_size,
                                int32_t* poly2_ring_sizes,
                                int64_t poly2_num_rings,
                                double* poly2_bounds,
                                int64_t poly2_bounds_size,
                                int32_t ic1,
                                int32_t isr1,
                                int32_t ic2,
                                int32_t isr2,
                                int32_t osr,
                                double distance_within) {
  if (poly1_bounds && poly2_bounds) {
    // Bounding boxes need to be transformed to output SR before proximity check
    if (!box_dwithin_box(poly1_bounds,
                         poly1_bounds_size,
                         isr1,
                         poly2_bounds,
                         poly2_bounds_size,
                         isr2,
                         osr,
                         distance_within)) {
      return false;
    }
  }

  // May need to adjust the threshold by TOLERANCE_DEFAULT
  const double threshold = distance_within;
  return ST_Distance_Polygon_Polygon(poly1_coords,
                                     poly1_coords_size,
                                     poly1_ring_sizes,
                                     poly1_num_rings,
                                     poly2_coords,
                                     poly2_coords_size,
                                     poly2_ring_sizes,
                                     poly2_num_rings,
                                     ic1,
                                     isr1,
                                     ic2,
                                     isr2,
                                     osr,
                                     threshold) <= distance_within;
}

EXTENSION_INLINE
bool ST_DWithin_Polygon_MultiPolygon(int8_t* poly_coords,
                                     int64_t poly_coords_size,
                                     int32_t* poly_ring_sizes,
                                     int64_t poly_num_rings,
                                     double* poly_bounds,
                                     int64_t poly_bounds_size,
                                     int8_t* mpoly_coords,
                                     int64_t mpoly_coords_size,
                                     int32_t* mpoly_ring_sizes,
                                     int64_t mpoly_num_rings,
                                     int32_t* mpoly_poly_sizes,
                                     int64_t mpoly_num_polys,
                                     double* mpoly_bounds,
                                     int64_t mpoly_bounds_size,
                                     int32_t ic1,
                                     int32_t isr1,
                                     int32_t ic2,
                                     int32_t isr2,
                                     int32_t osr,
                                     double distance_within) {
  if (poly_bounds && mpoly_bounds) {
    // Bounding boxes need to be transformed to output SR before proximity check
    if (!box_dwithin_box(poly_bounds,
                         poly_bounds_size,
                         isr1,
                         mpoly_bounds,
                         mpoly_bounds_size,
                         isr2,
                         osr,
                         distance_within)) {
      return false;
    }
  }

  // May need to adjust the threshold by TOLERANCE_DEFAULT
  const double threshold = distance_within;
  return ST_Distance_Polygon_MultiPolygon(poly_coords,
                                          poly_coords_size,
                                          poly_ring_sizes,
                                          poly_num_rings,
                                          mpoly_coords,
                                          mpoly_coords_size,
                                          mpoly_ring_sizes,
                                          mpoly_num_rings,
                                          mpoly_poly_sizes,
                                          mpoly_num_polys,
                                          ic1,
                                          isr1,
                                          ic2,
                                          isr2,
                                          osr,
                                          threshold) <= distance_within;
}

EXTENSION_INLINE
bool ST_DWithin_MultiPolygon_MultiPolygon(int8_t* mpoly1_coords,
                                          int64_t mpoly1_coords_size,
                                          int32_t* mpoly1_ring_sizes,
                                          int64_t mpoly1_num_rings,
                                          int32_t* mpoly1_poly_sizes,
                                          int64_t mpoly1_num_polys,
                                          double* mpoly1_bounds,
                                          int64_t mpoly1_bounds_size,
                                          int8_t* mpoly2_coords,
                                          int64_t mpoly2_coords_size,
                                          int32_t* mpoly2_ring_sizes,
                                          int64_t mpoly2_num_rings,
                                          int32_t* mpoly2_poly_sizes,
                                          int64_t mpoly2_num_polys,
                                          double* mpoly2_bounds,
                                          int64_t mpoly2_bounds_size,
                                          int32_t ic1,
                                          int32_t isr1,
                                          int32_t ic2,
                                          int32_t isr2,
                                          int32_t osr,
                                          double distance_within) {
  if (mpoly1_bounds && mpoly2_bounds) {
    // Bounding boxes need to be transformed to output SR before proximity check
    if (!box_dwithin_box(mpoly1_bounds,
                         mpoly1_bounds_size,
                         isr1,
                         mpoly2_bounds,
                         mpoly2_bounds_size,
                         isr2,
                         osr,
                         distance_within)) {
      return false;
    }
  }

  // May need to adjust the threshold by TOLERANCE_DEFAULT
  const double threshold = distance_within;
  return ST_Distance_MultiPolygon_MultiPolygon(mpoly1_coords,
                                               mpoly1_coords_size,
                                               mpoly1_ring_sizes,
                                               mpoly1_num_rings,
                                               mpoly1_poly_sizes,
                                               mpoly1_num_polys,
                                               mpoly2_coords,
                                               mpoly2_coords_size,
                                               mpoly2_ring_sizes,
                                               mpoly2_num_rings,
                                               mpoly2_poly_sizes,
                                               mpoly2_num_polys,
                                               ic1,
                                               isr1,
                                               ic2,
                                               isr2,
                                               osr,
                                               threshold) <= distance_within;
}

//
// ST_MaxDistance
//

// Max cartesian distance between a point and a line segment
DEVICE
double max_distance_point_line(double px,
                               double py,
                               double l1x,
                               double l1y,
                               double l2x,
                               double l2y) {
  // TODO: switch to squared distances
  double length1 = distance_point_point(px, py, l1x, l1y);
  double length2 = distance_point_point(px, py, l2x, l2y);
  if (length1 > length2) {
    return length1;
  }
  return length2;
}

DEVICE ALWAYS_INLINE double max_distance_point_linestring(int8_t* p,
                                                          int64_t psize,
                                                          int8_t* l,
                                                          int64_t lsize,
                                                          int32_t ic1,
                                                          int32_t isr1,
                                                          int32_t ic2,
                                                          int32_t isr2,
                                                          int32_t osr,
                                                          bool check_closed) {
  // TODO: switch to squared distances
  Point2D pt = get_point(p, 0, ic1, isr1, osr);

  auto l_num_coords = lsize / compression_unit_size(ic2);

  Point2D l1 = get_point(l, 0, ic2, isr2, osr);
  Point2D l2 = get_point(l, 2, ic2, isr2, osr);

  double max_dist = max_distance_point_line(pt.x, pt.y, l1.x, l1.y, l2.x, l2.y);
  for (int32_t i = 4; i < l_num_coords; i += 2) {
    l1 = l2;  // advance one point
    l2 = get_point(l, i, ic2, isr2, osr);
    double ldist = max_distance_point_line(pt.x, pt.y, l1.x, l1.y, l2.x, l2.y);
    if (max_dist < ldist) {
      max_dist = ldist;
    }
  }
  if (l_num_coords > 4 && check_closed) {
    // Also check distance to the closing edge between the first and the last points
    l1 = get_point(l, 0, ic2, isr2, osr);
    double ldist = max_distance_point_line(pt.x, pt.y, l1.x, l1.y, l2.x, l2.y);
    if (max_dist < ldist) {
      max_dist = ldist;
    }
  }
  return max_dist;
}

EXTENSION_NOINLINE
double ST_MaxDistance_Point_LineString(int8_t* p,
                                       int64_t psize,
                                       int8_t* l,
                                       int64_t lsize,
                                       int32_t ic1,
                                       int32_t isr1,
                                       int32_t ic2,
                                       int32_t isr2,
                                       int32_t osr) {
  return max_distance_point_linestring(
      p, psize, l, lsize, ic1, isr1, ic2, isr2, osr, false);
}

EXTENSION_NOINLINE
double ST_MaxDistance_LineString_Point(int8_t* l,
                                       int64_t lsize,
                                       int8_t* p,
                                       int64_t psize,
                                       int32_t ic1,
                                       int32_t isr1,
                                       int32_t ic2,
                                       int32_t isr2,
                                       int32_t osr) {
  return max_distance_point_linestring(
      p, psize, l, lsize, ic2, isr2, ic1, isr1, osr, false);
}

// TODO: add ST_MaxDistance_LineString_LineString (with short-circuit threshold)

//
// ST_Contains
//

EXTENSION_NOINLINE
bool ST_Contains_Point_Point(int8_t* p1,
                             int64_t p1size,
                             int8_t* p2,
                             int64_t p2size,
                             int32_t ic1,
                             int32_t isr1,
                             int32_t ic2,
                             int32_t isr2,
                             int32_t osr) {
  Point2D const pt1 = get_point(p1, 0, ic1, isr1, osr);
  Point2D const pt2 = get_point(p2, 0, ic2, isr2, osr);
  double tolerance = tol(ic1, ic2);
  return tol_eq(pt1.x, pt2.x, tolerance) && tol_eq(pt1.y, pt2.y, tolerance);
}

EXTENSION_NOINLINE
bool ST_Contains_Point_LineString(int8_t* p,
                                  int64_t psize,
                                  int8_t* l,
                                  int64_t lsize,
                                  double* lbounds,
                                  int64_t lbounds_size,
                                  int32_t ic1,
                                  int32_t isr1,
                                  int32_t ic2,
                                  int32_t isr2,
                                  int32_t osr) {
  Point2D const pt = get_point(p, 0, ic1, isr1, osr);

  if (lbounds) {
    if (tol_eq(pt.x, lbounds[0]) && tol_eq(pt.y, lbounds[1]) &&
        tol_eq(pt.x, lbounds[2]) && tol_eq(pt.y, lbounds[3])) {
      return true;
    }
  }

  auto l_num_coords = lsize / compression_unit_size(ic2);
  for (int i = 0; i < l_num_coords; i += 2) {
    Point2D pl = get_point(l, i, ic2, isr2, osr);
    if (tol_eq(pt.x, pl.x) && tol_eq(pt.y, pl.y)) {
      continue;
    }
    return false;
  }
  return true;
}

EXTENSION_NOINLINE
bool ST_Contains_Point_Polygon(int8_t* p,
                               int64_t psize,
                               int8_t* poly_coords,
                               int64_t poly_coords_size,
                               int32_t* poly_ring_sizes,
                               int64_t poly_num_rings,
                               double* poly_bounds,
                               int64_t poly_bounds_size,
                               int32_t ic1,
                               int32_t isr1,
                               int32_t ic2,
                               int32_t isr2,
                               int32_t osr) {
  auto exterior_ring_num_coords = poly_coords_size / compression_unit_size(ic2);
  if (poly_num_rings > 0) {
    exterior_ring_num_coords = poly_ring_sizes[0] * 2;
  }
  auto exterior_ring_coords_size = exterior_ring_num_coords * compression_unit_size(ic2);

  return ST_Contains_Point_LineString(p,
                                      psize,
                                      poly_coords,
                                      exterior_ring_coords_size,
                                      poly_bounds,
                                      poly_bounds_size,
                                      ic1,
                                      isr1,
                                      ic2,
                                      isr2,
                                      osr);
}

EXTENSION_INLINE
bool ST_Contains_LineString_Point(int8_t* l,
                                  int64_t lsize,
                                  double* lbounds,
                                  int64_t lbounds_size,
                                  int8_t* p,
                                  int64_t psize,
                                  int32_t ic1,
                                  int32_t isr1,
                                  int32_t ic2,
                                  int32_t isr2,
                                  int32_t osr) {
  if (!tol_zero(
          ST_Distance_Point_LineString(p, psize, l, lsize, ic2, isr2, ic1, isr1, osr, 0.0))) {
    return false;
  }
  // The point lies on the linestring, but DE-9IM containment requires the
  // linestring's interior — a point equal to an endpoint of a non-closed
  // linestring is on its boundary (touches, not within). A closed
  // linestring's boundary is empty, so endpoint contact there does contain.
  const auto l_last_idx = lsize / compression_unit_size(ic1) - 2;
  if (l_last_idx <= 0) {
    return true;  // degenerate (<=1 vertex): treat as closed
  }
  const Point2D first = get_point(l, 0, ic1, isr1, osr);
  const Point2D last = get_point(l, l_last_idx, ic1, isr1, osr);
  if (tol_eq(first.x, last.x) && tol_eq(first.y, last.y)) {
    return true;  // closed ring: no boundary points
  }
  const Point2D pt = get_point(p, 0, ic2, isr2, osr);
  return !(tol_eq(pt.x, first.x) && tol_eq(pt.y, first.y)) &&
         !(tol_eq(pt.x, last.x) && tol_eq(pt.y, last.y));
}

EXTENSION_NOINLINE
bool ST_Contains_LineString_Polygon(int8_t* l,
                                    int64_t lsize,
                                    double* lbounds,
                                    int64_t lbounds_size,
                                    int8_t* poly_coords,
                                    int64_t poly_coords_size,
                                    int32_t* poly_ring_sizes,
                                    int64_t poly_num_rings,
                                    double* poly_bounds,
                                    int64_t poly_bounds_size,
                                    int32_t ic1,
                                    int32_t isr1,
                                    int32_t ic2,
                                    int32_t isr2,
                                    int32_t osr) {
  // TODO
  return false;
}

template <typename T, EdgeBehavior TEdgeBehavior>
DEVICE ALWAYS_INLINE bool Contains_Polygon_Point_Impl(const int8_t* poly_coords,
                                                      const int64_t poly_coords_size,
                                                      const int32_t* poly_ring_sizes,
                                                      const int64_t poly_num_rings,
                                                      const double* poly_bounds,
                                                      const int64_t poly_bounds_size,
                                                      const int8_t* p,
                                                      const int64_t psize,
                                                      const int32_t ic1,
                                                      const int32_t isr1,
                                                      const int32_t ic2,
                                                      const int32_t isr2,
                                                      const int32_t osr) {
  if (poly_bounds) {
    // TODO: codegen
    Point2D const pt = get_point(p, 0, ic2, isr2, osr);
    if (!box_contains_point(poly_bounds, poly_bounds_size, pt.x, pt.y)) {
      DEBUG_STMT(printf("Bounding box does not contain point, exiting.\n"));
      return false;
    }
  }

  auto get_x_coord = [=]() -> T {
    if constexpr (std::is_floating_point<T>::value) {
      return get_point(p, 0, ic2, isr2, osr).x;
    } else {
      return compressed_coord(p, 0);
    }
    return T{};  // https://stackoverflow.com/a/64561686/2700898
  };

  auto get_y_coord = [=]() -> T {
    if constexpr (std::is_floating_point<T>::value) {
      return get_point(p, 0, ic2, isr2, osr).y;
    } else {
      return compressed_coord(p, 1);
    }
    return T{};  // https://stackoverflow.com/a/64561686/2700898
  };

  const T px = get_x_coord();
  const T py = get_y_coord();
  DEBUG_STMT(printf("pt: %f, %f\n", (double)px, (double)py));

  return point_in_polygon_impl<T, TEdgeBehavior>(poly_coords,
                                                 poly_coords_size,
                                                 poly_ring_sizes,
                                                 poly_num_rings,
                                                 px,
                                                 py,
                                                 ic1,
                                                 isr1,
                                                 osr);
}

EXTENSION_NOINLINE bool ST_Contains_Polygon_Point(const int8_t* poly_coords,
                                                  const int64_t poly_coords_size,
                                                  const int32_t* poly_ring_sizes,
                                                  const int64_t poly_num_rings,
                                                  const double* poly_bounds,
                                                  const int64_t poly_bounds_size,
                                                  const int8_t* p,
                                                  const int64_t psize,
                                                  const int32_t ic1,
                                                  const int32_t isr1,
                                                  const int32_t ic2,
                                                  const int32_t isr2,
                                                  const int32_t osr) {
  return Contains_Polygon_Point_Impl<double, EdgeBehavior::kExcludePointOnEdge>(
      poly_coords,
      poly_coords_size,
      poly_ring_sizes,
      poly_num_rings,
      poly_bounds,
      poly_bounds_size,
      p,
      psize,
      ic1,
      isr1,
      ic2,
      isr2,
      osr);
}

EXTENSION_NOINLINE bool ST_cContains_Polygon_Point(const int8_t* poly_coords,
                                                   const int64_t poly_coords_size,
                                                   const int32_t* poly_ring_sizes,
                                                   const int64_t poly_num_rings,
                                                   const double* poly_bounds,
                                                   const int64_t poly_bounds_size,
                                                   const int8_t* p,
                                                   const int64_t psize,
                                                   const int32_t ic1,
                                                   const int32_t isr1,
                                                   const int32_t ic2,
                                                   const int32_t isr2,
                                                   const int32_t osr) {
  return Contains_Polygon_Point_Impl<int64_t, EdgeBehavior::kExcludePointOnEdge>(
      poly_coords,
      poly_coords_size,
      poly_ring_sizes,
      poly_num_rings,
      poly_bounds,
      poly_bounds_size,
      p,
      psize,
      ic1,
      isr1,
      ic2,
      isr2,
      osr);
}

EXTENSION_NOINLINE
bool ST_Contains_Polygon_LineString(int8_t* poly_coords,
                                    int64_t poly_coords_size,
                                    int32_t* poly_ring_sizes,
                                    int64_t poly_num_rings,
                                    double* poly_bounds,
                                    int64_t poly_bounds_size,
                                    int8_t* l,
                                    int64_t lsize,
                                    double* lbounds,
                                    int64_t lbounds_size,
                                    int32_t ic1,
                                    int32_t isr1,
                                    int32_t ic2,
                                    int32_t isr2,
                                    int32_t osr) {
  // Bail out if poly bounding box doesn't contain linestring bounding box
  if (poly_bounds && lbounds) {
    if (!box_contains_box(poly_bounds, poly_bounds_size, lbounds, lbounds_size)) {
      return false;
    }
  }

  const auto lnum_coords = lsize / compression_unit_size(ic2);
  bool interior_hit = false;
  return polygon_covers_linestring(poly_coords,
                                   poly_coords_size,
                                   poly_ring_sizes,
                                   poly_num_rings,
                                   l,
                                   lnum_coords,
                                   ic1,
                                   isr1,
                                   ic2,
                                   isr2,
                                   osr,
                                   /*closed=*/false,
                                   &interior_hit) &&
         interior_hit;
}

// Rewritten for OGC contains (Phase 3.2). The old implementation
// decomposed poly2 into segments and asked "does any segment properly
// intersect a ring edge" plus a single pip probe — it could not express
// covers-vs-contains, answered FALSE for identical/reversed-ring polygons
// (pp.identical divergence), and bailed `poly1_num_rings > 1 -> false`,
// so holed poly1 could never contain anything. The current test:
// covers(poly2.exterior-ring in poly1's closure, endpoint+midpoint per
// segment + no proper crossing) AND no hole-ring vertex/midpoint of
// poly1 strictly inside interior(poly2) AND no strictly-interior point
// of a hole ring inside poly2.

// A point strictly inside a simple ring: centroid of the first
// vertex-neighbor triangle the winding test reports strictly inside.
// Every simple polygon has an ear, so non-degenerate rings always yield
// one; zero-area rings return false.
DEVICE ALWAYS_INLINE bool ring_interior_probe(const int8_t* ring,
                                              const int64_t ring_num_coords,
                                              const int32_t ic,
                                              const int32_t isr,
                                              const int32_t osr,
                                              Point2D* probe) {
  int32_t ring_sizes = static_cast<int32_t>(ring_num_coords / 2);
  const int64_t nv = ring_num_coords / 2;
  for (int64_t v = 0; v < nv; v++) {
    Point2D a = get_point(ring, ((v + nv - 1) % nv) * 2, ic, isr, osr);
    Point2D b = get_point(ring, v * 2, ic, isr, osr);
    Point2D c = get_point(ring, ((v + 1) % nv) * 2, ic, isr, osr);
    const double px = (a.x + b.x + c.x) / 3.0;
    const double py = (a.y + b.y + c.y) / 3.0;
    if (point_in_polygon_impl<double, EdgeBehavior::kExcludePointOnEdge>(
            ring,
            ring_num_coords * compression_unit_size(ic),
            &ring_sizes,
            1,
            px,
            py,
            ic,
            isr,
            osr)) {
      probe->x = px;
      probe->y = py;
      return true;
    }
  }
  return false;
}

EXTENSION_NOINLINE
bool ST_Contains_Polygon_Polygon(int8_t* poly1_coords,
                                 int64_t poly1_coords_size,
                                 int32_t* poly1_ring_sizes,
                                 int64_t poly1_num_rings,
                                 double* poly1_bounds,
                                 int64_t poly1_bounds_size,
                                 int8_t* poly2_coords,
                                 int64_t poly2_coords_size,
                                 int32_t* poly2_ring_sizes,
                                 int64_t poly2_num_rings,
                                 double* poly2_bounds,
                                 int64_t poly2_bounds_size,
                                 int32_t ic1,
                                 int32_t isr1,
                                 int32_t ic2,
                                 int32_t isr2,
                                 int32_t osr) {
  if (poly1_bounds && poly2_bounds) {
    if (!box_contains_box(
            poly1_bounds, poly1_bounds_size, poly2_bounds, poly2_bounds_size)) {
      return false;
    }
  }

  // Every poly2 ring (exterior AND holes — all are boundary(poly2)) must lie
  // in poly1's closure, classified as a closed ring so the implicit
  // last->first edge is tested too. For a valid polygon operand this implies
  // interior containment unless the ring coincides with a hole boundary —
  // handled by the hole-interior probe below.
  auto poly2_ring = poly2_coords;
  const int64_t poly2_num_rings_checked = poly2_num_rings > 0 ? poly2_num_rings : 1;
  for (int64_t r = 0; r < poly2_num_rings_checked; r++) {
    const int64_t poly2_ring_num_coords =
        poly2_num_rings > 0 ? 2 * poly2_ring_sizes[r]
                            : poly2_coords_size / compression_unit_size(ic2);
    bool interior_hit = false;
    if (!polygon_covers_linestring(poly1_coords,
                                   poly1_coords_size,
                                   poly1_ring_sizes,
                                   poly1_num_rings,
                                   poly2_ring,
                                   poly2_ring_num_coords,
                                   ic1,
                                   isr1,
                                   ic2,
                                   isr2,
                                   osr,
                                   /*closed=*/true,
                                   &interior_hit)) {
      return false;
    }
    poly2_ring += poly2_ring_num_coords * compression_unit_size(ic2);
  }

  // interior(poly2) must not cover any hole of poly1: a hole-ring vertex or
  // edge midpoint strictly inside interior(poly2) puts exterior(poly1)
  // points inside interior(poly2).
  if (poly1_num_rings > 1) {
    auto hole_ring =
        poly1_coords + poly1_ring_sizes[0] * 2 * compression_unit_size(ic1);
    for (int64_t r = 1; r < poly1_num_rings; r++) {
      const int64_t hole_num_coords = poly1_ring_sizes[r] * 2;
      Point2D h1 = get_point(hole_ring, hole_num_coords - 2, ic1, isr1, osr);
      for (int64_t i = 0; i < hole_num_coords; i += 2) {
        Point2D h2 = get_point(hole_ring, i, ic1, isr1, osr);
        if (point_in_polygon_impl<double, EdgeBehavior::kExcludePointOnEdge>(
                poly2_coords,
                poly2_coords_size,
                poly2_ring_sizes,
                poly2_num_rings,
                h2.x,
                h2.y,
                ic2,
                isr2,
                osr) ||
            point_in_polygon_impl<double, EdgeBehavior::kExcludePointOnEdge>(
                poly2_coords,
                poly2_coords_size,
                poly2_ring_sizes,
                poly2_num_rings,
                (h1.x + h2.x) / 2.0,
                (h1.y + h2.y) / 2.0,
                ic2,
                isr2,
                osr)) {
          return false;
        }
        h1 = h2;
      }
      // Boundary-coincident intrusion: interior(poly2) can cover a whole
      // hole while boundary(poly2) stays in closure(poly1) only by running
      // along the hole ring — every hole vertex and edge midpoint then sits
      // ON boundary(poly2), invisible to the strict-interior checks above.
      // interior(poly2) ∩ hole ≠ ∅ forces the entire hole into
      // interior(poly2), so one strictly-interior probe point of the hole
      // ring detects it.
      Point2D probe;
      if (ring_interior_probe(hole_ring, hole_num_coords, ic1, isr1, osr,
                              &probe) &&
          point_in_polygon_impl<double, EdgeBehavior::kIncludePointOnEdge>(
              poly2_coords,
              poly2_coords_size,
              poly2_ring_sizes,
              poly2_num_rings,
              probe.x,
              probe.y,
              ic2,
              isr2,
              osr)) {
        return false;
      }
      hole_ring += hole_num_coords * compression_unit_size(ic1);
    }
  }
  return true;
}

//
// ST_Contains_MultiPolygon_MultiPolygon
//

template <typename T>
DEVICE ALWAYS_INLINE bool Contains_MultiPolygon_MultiPolygon_Impl(
    int8_t* mpoly1_coords,
    int64_t mpoly1_coords_size,
    int32_t* mpoly1_ring_sizes,
    int64_t mpoly1_num_rings,
    int32_t* mpoly1_poly_sizes,
    int64_t mpoly1_num_polys,
    double* mpoly1_bounds,
    int64_t mpoly1_bounds_size,
    int8_t* mpoly2_coords,
    int64_t mpoly2_coords_size,
    int32_t* mpoly2_ring_sizes,
    int64_t mpoly2_num_rings,
    int32_t* mpoly2_poly_sizes,
    int64_t mpoly2_num_polys,
    double* mpoly2_bounds,
    int64_t mpoly2_bounds_size,
    int32_t ic1,
    int32_t isr1,
    int32_t ic2,
    int32_t isr2,
    int32_t osr) {
  // sanity check sizes
  if (mpoly1_coords_size <= 0 || mpoly2_coords_size <= 0 || mpoly1_num_polys <= 0 ||
      mpoly2_num_polys <= 0 || mpoly1_num_rings <= 0 || mpoly2_num_rings <= 0) {
    return false;
  }

  // first check overall bounds
  if (mpoly1_bounds && mpoly2_bounds) {
    if (!box_contains_box(
            mpoly1_bounds, mpoly1_bounds_size, mpoly2_bounds, mpoly2_bounds_size)) {
      return false;
    }
  }

  // if the mpolys only have one poly, we can pass their bounds down
  // in order to speed up the child POLYGON/POLYGON test, as the overall
  // bounds of the MULTIPOLYGON will be the same as of the single POLYGON
  auto* a_bounds = (mpoly1_num_polys == 1) ? mpoly1_bounds : nullptr;
  auto* b_bounds = (mpoly2_num_polys == 1) ? mpoly2_bounds : nullptr;
  auto a_bounds_size = (mpoly1_num_polys == 1) ? mpoly1_bounds_size : 0LL;
  auto b_bounds_size = (mpoly2_num_polys == 1) ? mpoly2_bounds_size : 0LL;

  //
  // for each poly in B, check that it is contained by exactly one poly in A
  //

  // loop over B
  auto* next_b_coords = mpoly2_coords;
  auto* next_b_ring_sizes = mpoly2_ring_sizes;
  for (int64_t b = 0; b < mpoly2_num_polys; b++) {
    // this poly from B
    auto* b_coords = next_b_coords;
    auto* b_ring_sizes = next_b_ring_sizes;
    auto const b_num_rings = mpoly2_poly_sizes[b];
    int32_t b_num_coords = 0;
    for (int32_t ring = 0; ring < b_num_rings; ring++) {
      b_num_coords += 2 * *next_b_ring_sizes++;
    }
    auto const b_coords_size = b_num_coords * compression_unit_size(ic2);
    next_b_coords += b_coords_size;

    bool a_contains_b{false};

    // loop over A
    auto* next_a_coords = mpoly1_coords;
    auto* next_a_ring_sizes = mpoly1_ring_sizes;
    for (int64_t a = 0; a < mpoly1_num_polys; a++) {
      // this poly from A
      auto* a_coords = next_a_coords;
      auto* a_ring_sizes = next_a_ring_sizes;
      auto const a_num_rings = mpoly1_poly_sizes[a];
      int32_t a_num_coords = 0;
      for (int32_t ring = 0; ring < a_num_rings; ring++) {
        a_num_coords += 2 * *next_a_ring_sizes++;
      }
      auto const a_coords_size = a_num_coords * compression_unit_size(ic1);
      next_a_coords += a_coords_size;

      // check this pair
      if (ST_Contains_Polygon_Polygon(a_coords,
                                      a_coords_size,
                                      a_ring_sizes,
                                      a_num_rings,
                                      a_bounds,
                                      a_bounds_size,
                                      b_coords,
                                      b_coords_size,
                                      b_ring_sizes,
                                      b_num_rings,
                                      b_bounds,
                                      b_bounds_size,
                                      ic1,
                                      isr1,
                                      ic2,
                                      isr2,
                                      osr)) {
        a_contains_b = true;
        break;
      }
    }

    if (!a_contains_b) {
      return false;
    }
  }

  return true;
}

EXTENSION_NOINLINE
bool ST_Contains_MultiPolygon_MultiPolygon__bounds12(int8_t* mpoly1_coords,
                                                     int64_t mpoly1_coords_size,
                                                     int32_t* mpoly1_ring_sizes,
                                                     int64_t mpoly1_num_rings,
                                                     int32_t* mpoly1_poly_sizes,
                                                     int64_t mpoly1_num_polys,
                                                     double* mpoly1_bounds,
                                                     int64_t mpoly1_bounds_size,
                                                     int8_t* mpoly2_coords,
                                                     int64_t mpoly2_coords_size,
                                                     int32_t* mpoly2_ring_sizes,
                                                     int64_t mpoly2_num_rings,
                                                     int32_t* mpoly2_poly_sizes,
                                                     int64_t mpoly2_num_polys,
                                                     double* mpoly2_bounds,
                                                     int64_t mpoly2_bounds_size,
                                                     int32_t ic1,
                                                     int32_t isr1,
                                                     int32_t ic2,
                                                     int32_t isr2,
                                                     int32_t osr) {
  return Contains_MultiPolygon_MultiPolygon_Impl<double>(mpoly1_coords,
                                                         mpoly1_coords_size,
                                                         mpoly1_ring_sizes,
                                                         mpoly1_num_rings,
                                                         mpoly1_poly_sizes,
                                                         mpoly1_num_polys,
                                                         mpoly1_bounds,
                                                         mpoly1_bounds_size,
                                                         mpoly2_coords,
                                                         mpoly2_coords_size,
                                                         mpoly2_ring_sizes,
                                                         mpoly2_num_rings,
                                                         mpoly2_poly_sizes,
                                                         mpoly2_num_polys,
                                                         mpoly2_bounds,
                                                         mpoly2_bounds_size,
                                                         ic1,
                                                         isr1,
                                                         ic2,
                                                         isr2,
                                                         osr);
}

EXTENSION_NOINLINE
bool ST_Contains_MultiPolygon_MultiPolygon__bounds1(int8_t* mpoly1_coords,
                                                    int64_t mpoly1_coords_size,
                                                    int32_t* mpoly1_ring_sizes,
                                                    int64_t mpoly1_num_rings,
                                                    int32_t* mpoly1_poly_sizes,
                                                    int64_t mpoly1_num_polys,
                                                    double* mpoly1_bounds,
                                                    int64_t mpoly1_bounds_size,
                                                    int8_t* mpoly2_coords,
                                                    int64_t mpoly2_coords_size,
                                                    int32_t* mpoly2_ring_sizes,
                                                    int64_t mpoly2_num_rings,
                                                    int32_t* mpoly2_poly_sizes,
                                                    int64_t mpoly2_num_polys,
                                                    int32_t ic1,
                                                    int32_t isr1,
                                                    int32_t ic2,
                                                    int32_t isr2,
                                                    int32_t osr) {
  return Contains_MultiPolygon_MultiPolygon_Impl<double>(mpoly1_coords,
                                                         mpoly1_coords_size,
                                                         mpoly1_ring_sizes,
                                                         mpoly1_num_rings,
                                                         mpoly1_poly_sizes,
                                                         mpoly1_num_polys,
                                                         mpoly1_bounds,
                                                         mpoly1_bounds_size,
                                                         mpoly2_coords,
                                                         mpoly2_coords_size,
                                                         mpoly2_ring_sizes,
                                                         mpoly2_num_rings,
                                                         mpoly2_poly_sizes,
                                                         mpoly2_num_polys,
                                                         nullptr,
                                                         0ULL,
                                                         ic1,
                                                         isr1,
                                                         ic2,
                                                         isr2,
                                                         osr);
}

EXTENSION_NOINLINE
bool ST_Contains_MultiPolygon_MultiPolygon__bounds2(int8_t* mpoly1_coords,
                                                    int64_t mpoly1_coords_size,
                                                    int32_t* mpoly1_ring_sizes,
                                                    int64_t mpoly1_num_rings,
                                                    int32_t* mpoly1_poly_sizes,
                                                    int64_t mpoly1_num_polys,
                                                    int8_t* mpoly2_coords,
                                                    int64_t mpoly2_coords_size,
                                                    int32_t* mpoly2_ring_sizes,
                                                    int64_t mpoly2_num_rings,
                                                    int32_t* mpoly2_poly_sizes,
                                                    int64_t mpoly2_num_polys,
                                                    double* mpoly2_bounds,
                                                    int64_t mpoly2_bounds_size,
                                                    int32_t ic1,
                                                    int32_t isr1,
                                                    int32_t ic2,
                                                    int32_t isr2,
                                                    int32_t osr) {
  return Contains_MultiPolygon_MultiPolygon_Impl<double>(mpoly1_coords,
                                                         mpoly1_coords_size,
                                                         mpoly1_ring_sizes,
                                                         mpoly1_num_rings,
                                                         mpoly1_poly_sizes,
                                                         mpoly1_num_polys,
                                                         nullptr,
                                                         0ULL,
                                                         mpoly2_coords,
                                                         mpoly2_coords_size,
                                                         mpoly2_ring_sizes,
                                                         mpoly2_num_rings,
                                                         mpoly2_poly_sizes,
                                                         mpoly2_num_polys,
                                                         mpoly2_bounds,
                                                         mpoly2_bounds_size,
                                                         ic1,
                                                         isr1,
                                                         ic2,
                                                         isr2,
                                                         osr);
}

EXTENSION_NOINLINE
bool ST_Contains_MultiPolygon_MultiPolygon__nobounds(int8_t* mpoly1_coords,
                                                     int64_t mpoly1_coords_size,
                                                     int32_t* mpoly1_ring_sizes,
                                                     int64_t mpoly1_num_rings,
                                                     int32_t* mpoly1_poly_sizes,
                                                     int64_t mpoly1_num_polys,
                                                     int8_t* mpoly2_coords,
                                                     int64_t mpoly2_coords_size,
                                                     int32_t* mpoly2_ring_sizes,
                                                     int64_t mpoly2_num_rings,
                                                     int32_t* mpoly2_poly_sizes,
                                                     int64_t mpoly2_num_polys,
                                                     int32_t ic1,
                                                     int32_t isr1,
                                                     int32_t ic2,
                                                     int32_t isr2,
                                                     int32_t osr) {
  return Contains_MultiPolygon_MultiPolygon_Impl<double>(mpoly1_coords,
                                                         mpoly1_coords_size,
                                                         mpoly1_ring_sizes,
                                                         mpoly1_num_rings,
                                                         mpoly1_poly_sizes,
                                                         mpoly1_num_polys,
                                                         nullptr,
                                                         0ULL,
                                                         mpoly2_coords,
                                                         mpoly2_coords_size,
                                                         mpoly2_ring_sizes,
                                                         mpoly2_num_rings,
                                                         mpoly2_poly_sizes,
                                                         mpoly2_num_polys,
                                                         nullptr,
                                                         0ULL,
                                                         ic1,
                                                         isr1,
                                                         ic2,
                                                         isr2,
                                                         osr);
}

//
// ST_Contains_MultiPolygon_Point
//

template <typename T, EdgeBehavior TEdgeBehavior>
DEVICE ALWAYS_INLINE bool Contains_MultiPolygon_Point_Impl(
    const int8_t* mpoly_coords,
    const int64_t mpoly_coords_size,
    const int32_t* mpoly_ring_sizes,
    const int64_t mpoly_num_rings,
    const int32_t* mpoly_poly_sizes,
    const int64_t mpoly_num_polys,
    const double* mpoly_bounds,
    const int64_t mpoly_bounds_size,
    const int8_t* p,
    const int64_t psize,
    const int32_t ic1,
    const int32_t isr1,
    const int32_t ic2,
    const int32_t isr2,
    const int32_t osr) {
  if (mpoly_num_polys <= 0) {
    return false;
  }

  // TODO: mpoly_bounds could contain individual bounding boxes too:
  // first two points - box for the entire multipolygon, then a pair for each polygon
  if (mpoly_bounds) {
    Point2D const pt = get_point(p, 0, ic2, isr2, osr);
    if (!box_contains_point(mpoly_bounds, mpoly_bounds_size, pt.x, pt.y)) {
      return false;
    }
  }

  // Set specific poly pointers as we move through the coords/ringsizes/polyrings
  // arrays.
  auto next_poly_coords = mpoly_coords;
  auto next_poly_ring_sizes = mpoly_ring_sizes;

  for (int64_t poly = 0; poly < mpoly_num_polys; poly++) {
    const auto poly_coords = next_poly_coords;
    const auto poly_ring_sizes = next_poly_ring_sizes;
    const auto poly_num_rings = mpoly_poly_sizes[poly];
    // Count number of coords in all of poly's rings, advance ring size pointer.
    int32_t poly_num_coords = 0;
    for (int32_t ring = 0; ring < poly_num_rings; ring++) {
      poly_num_coords += 2 * *next_poly_ring_sizes++;
    }
    const auto poly_coords_size = poly_num_coords * compression_unit_size(ic1);
    next_poly_coords += poly_coords_size;
    // TODO: pass individual bounding boxes for each polygon
    if (Contains_Polygon_Point_Impl<T, TEdgeBehavior>(poly_coords,
                                                      poly_coords_size,
                                                      poly_ring_sizes,
                                                      poly_num_rings,
                                                      nullptr,
                                                      0,
                                                      p,
                                                      psize,
                                                      ic1,
                                                      isr1,
                                                      ic2,
                                                      isr2,
                                                      osr)) {
      return true;
    }
  }

  return false;
}

EXTENSION_NOINLINE
bool ST_Contains_MultiPolygon_Point__bounds(int8_t* mpoly_coords,
                                            int64_t mpoly_coords_size,
                                            int32_t* mpoly_ring_sizes,
                                            int64_t mpoly_num_rings,
                                            int32_t* mpoly_poly_sizes,
                                            int64_t mpoly_num_polys,
                                            double* mpoly_bounds,
                                            int64_t mpoly_bounds_size,
                                            int8_t* p,
                                            int64_t psize,
                                            int32_t ic1,
                                            int32_t isr1,
                                            int32_t ic2,
                                            int32_t isr2,
                                            int32_t osr) {
  return Contains_MultiPolygon_Point_Impl<double, EdgeBehavior::kExcludePointOnEdge>(
      mpoly_coords,
      mpoly_coords_size,
      mpoly_ring_sizes,
      mpoly_num_rings,
      mpoly_poly_sizes,
      mpoly_num_polys,
      mpoly_bounds,
      mpoly_bounds_size,
      p,
      psize,
      ic1,
      isr1,
      ic2,
      isr2,
      osr);
}

EXTENSION_NOINLINE
bool ST_Contains_MultiPolygon_Point__nobounds(int8_t* mpoly_coords,
                                              int64_t mpoly_coords_size,
                                              int32_t* mpoly_ring_sizes,
                                              int64_t mpoly_num_rings,
                                              int32_t* mpoly_poly_sizes,
                                              int64_t mpoly_num_polys,
                                              int8_t* p,
                                              int64_t psize,
                                              int32_t ic1,
                                              int32_t isr1,
                                              int32_t ic2,
                                              int32_t isr2,
                                              int32_t osr) {
  return Contains_MultiPolygon_Point_Impl<double, EdgeBehavior::kExcludePointOnEdge>(
      mpoly_coords,
      mpoly_coords_size,
      mpoly_ring_sizes,
      mpoly_num_rings,
      mpoly_poly_sizes,
      mpoly_num_polys,
      nullptr,  // no bounds provided
      0LL,      // impl will brute-force
      p,
      psize,
      ic1,
      isr1,
      ic2,
      isr2,
      osr);
}

EXTENSION_NOINLINE bool ST_cContains_MultiPolygon_Point(int8_t* mpoly_coords,
                                                        int64_t mpoly_coords_size,
                                                        int32_t* mpoly_ring_sizes,
                                                        int64_t mpoly_num_rings,
                                                        int32_t* mpoly_poly_sizes,
                                                        int64_t mpoly_num_polys,
                                                        double* mpoly_bounds,
                                                        int64_t mpoly_bounds_size,
                                                        int8_t* p,
                                                        int64_t psize,
                                                        int32_t ic1,
                                                        int32_t isr1,
                                                        int32_t ic2,
                                                        int32_t isr2,
                                                        int32_t osr) {
  return Contains_MultiPolygon_Point_Impl<int64_t, EdgeBehavior::kExcludePointOnEdge>(
      mpoly_coords,
      mpoly_coords_size,
      mpoly_ring_sizes,
      mpoly_num_rings,
      mpoly_poly_sizes,
      mpoly_num_polys,
      mpoly_bounds,
      mpoly_bounds_size,
      p,
      psize,
      ic1,
      isr1,
      ic2,
      isr2,
      osr);
}

EXTENSION_NOINLINE
bool ST_Contains_MultiPolygon_LineString(int8_t* mpoly_coords,
                                         int64_t mpoly_coords_size,
                                         int32_t* mpoly_ring_sizes,
                                         int64_t mpoly_num_rings,
                                         int32_t* mpoly_poly_sizes,
                                         int64_t mpoly_num_polys,
                                         double* mpoly_bounds,
                                         int64_t mpoly_bounds_size,
                                         int8_t* l,
                                         int64_t lsize,
                                         double* lbounds,
                                         int64_t lbounds_size,
                                         int32_t ic1,
                                         int32_t isr1,
                                         int32_t ic2,
                                         int32_t isr2,
                                         int32_t osr) {
  if (mpoly_num_polys <= 0) {
    return false;
  }

  if (mpoly_bounds && lbounds) {
    if (!box_contains_box(mpoly_bounds, mpoly_bounds_size, lbounds, lbounds_size)) {
      return false;
    }
  }

  // Set specific poly pointers as we move through the coords/ringsizes/polyrings arrays.
  auto next_poly_coords = mpoly_coords;
  auto next_poly_ring_sizes = mpoly_ring_sizes;

  for (int64_t poly = 0; poly < mpoly_num_polys; poly++) {
    auto poly_coords = next_poly_coords;
    auto poly_ring_sizes = next_poly_ring_sizes;
    auto poly_num_rings = mpoly_poly_sizes[poly];
    // Count number of coords in all of poly's rings, advance ring size pointer.
    int32_t poly_num_coords = 0;
    for (int32_t ring = 0; ring < poly_num_rings; ring++) {
      poly_num_coords += 2 * *next_poly_ring_sizes++;
    }
    auto poly_coords_size = poly_num_coords * compression_unit_size(ic1);
    next_poly_coords += poly_coords_size;

    if (ST_Contains_Polygon_LineString(poly_coords,
                                       poly_coords_size,
                                       poly_ring_sizes,
                                       poly_num_rings,
                                       nullptr,
                                       0,
                                       l,
                                       lsize,
                                       nullptr,
                                       0,
                                       ic1,
                                       isr1,
                                       ic2,
                                       isr2,
                                       osr)) {
      return true;
    }
  }

  return false;
}

//
// ST_Intersects
//

EXTENSION_INLINE
bool ST_Intersects_Point_Point(int8_t* p1,
                               int64_t p1size,
                               int8_t* p2,
                               int64_t p2size,
                               int32_t ic1,
                               int32_t isr1,
                               int32_t ic2,
                               int32_t isr2,
                               int32_t osr) {
  return tol_zero(
      ST_Distance_Point_Point(p1, p1size, p2, p2size, ic1, isr1, ic2, isr2, osr));
}

EXTENSION_NOINLINE
bool ST_Intersects_Point_LineString(int8_t* p,
                                    int64_t psize,
                                    int8_t* l,
                                    int64_t lsize,
                                    double* lbounds,
                                    int64_t lbounds_size,
                                    int32_t ic1,
                                    int32_t isr1,
                                    int32_t ic2,
                                    int32_t isr2,
                                    int32_t osr) {
  if (lbounds) {
    Point2D const pt = get_point(p, 0, ic1, isr1, osr);
    if (!box_contains_point(lbounds, lbounds_size, pt.x, pt.y)) {
      return false;
    }
  }
  return tol_zero(
      ST_Distance_Point_LineString(p, psize, l, lsize, ic1, isr1, ic2, isr2, osr, 0.0));
}

EXTENSION_INLINE
bool ST_Intersects_Point_Polygon(int8_t* p,
                                 int64_t psize,
                                 int8_t* poly,
                                 int64_t polysize,
                                 int32_t* poly_ring_sizes,
                                 int64_t poly_num_rings,
                                 double* poly_bounds,
                                 int64_t poly_bounds_size,
                                 int32_t ic1,
                                 int32_t isr1,
                                 int32_t ic2,
                                 int32_t isr2,
                                 int32_t osr) {
  return Contains_Polygon_Point_Impl<double, EdgeBehavior::kIncludePointOnEdge>(
      poly,
      polysize,
      poly_ring_sizes,
      poly_num_rings,
      poly_bounds,
      poly_bounds_size,
      p,
      psize,
      ic2,
      isr2,
      ic1,
      isr1,
      osr);
}

EXTENSION_INLINE
bool ST_Intersects_Point_MultiPolygon(int8_t* p,
                                      int64_t psize,
                                      int8_t* mpoly_coords,
                                      int64_t mpoly_coords_size,
                                      int32_t* mpoly_ring_sizes,
                                      int64_t mpoly_num_rings,
                                      int32_t* mpoly_poly_sizes,
                                      int64_t mpoly_num_polys,
                                      double* mpoly_bounds,
                                      int64_t mpoly_bounds_size,
                                      int32_t ic1,
                                      int32_t isr1,
                                      int32_t ic2,
                                      int32_t isr2,
                                      int32_t osr) {
  return Contains_MultiPolygon_Point_Impl<double, EdgeBehavior::kIncludePointOnEdge>(
      mpoly_coords,
      mpoly_coords_size,
      mpoly_ring_sizes,
      mpoly_num_rings,
      mpoly_poly_sizes,
      mpoly_num_polys,
      mpoly_bounds,
      mpoly_bounds_size,
      p,
      psize,
      ic1,
      isr1,
      ic2,
      isr2,
      osr);
}

EXTENSION_INLINE
bool ST_Intersects_LineString_Point(int8_t* l,
                                    int64_t lsize,
                                    double* lbounds,
                                    int64_t lbounds_size,
                                    int8_t* p,
                                    int64_t psize,
                                    int32_t ic1,
                                    int32_t isr1,
                                    int32_t ic2,
                                    int32_t isr2,
                                    int32_t osr) {
  return ST_Intersects_Point_LineString(
      p, psize, l, lsize, lbounds, lbounds_size, ic2, isr2, ic1, isr1, osr);
}

EXTENSION_NOINLINE
bool ST_Intersects_LineString_Linestring(int8_t* l1,
                                         int64_t l1size,
                                         double* l1bounds,
                                         int64_t l1bounds_size,
                                         int8_t* l2,
                                         int64_t l2size,
                                         double* l2bounds,
                                         int64_t l2bounds_size,
                                         int32_t ic1,
                                         int32_t isr1,
                                         int32_t ic2,
                                         int32_t isr2,
                                         int32_t osr) {
  if (l1bounds && l2bounds) {
    if (!box_overlaps_box(l1bounds, l1bounds_size, l2bounds, l2bounds_size)) {
      return false;
    }
  }

  return tol_zero(ST_Distance_LineString_LineString(
      l1, l1size, l2, l2size, ic1, isr1, ic2, isr2, osr, 0.0));
}

EXTENSION_NOINLINE
bool ST_Intersects_LineString_Polygon(int8_t* l,
                                      int64_t lsize,
                                      double* lbounds,
                                      int64_t lbounds_size,
                                      int8_t* poly,
                                      int64_t polysize,
                                      int32_t* poly_ring_sizes,
                                      int64_t poly_num_rings,
                                      double* poly_bounds,
                                      int64_t poly_bounds_size,
                                      int32_t ic1,
                                      int32_t isr1,
                                      int32_t ic2,
                                      int32_t isr2,
                                      int32_t osr) {
  if (lbounds && poly_bounds) {
    if (!box_overlaps_box(lbounds, lbounds_size, poly_bounds, poly_bounds_size)) {
      return false;
    }
  }

  // Check for spatial intersection.
  // One way to do that would be to start with linestring's first point, if it's inside
  // the polygon - it means intersection. Otherwise follow the linestring, segment by
  // segment, checking for intersections with polygon rings, bail as soon as we cross into
  // the polygon.

  // Or, alternatively, just measure the distance:
  return tol_zero(ST_Distance_LineString_Polygon(l,
                                                 lsize,
                                                 poly,
                                                 polysize,
                                                 poly_ring_sizes,
                                                 poly_num_rings,
                                                 ic1,
                                                 isr1,
                                                 ic2,
                                                 isr2,
                                                 osr,
                                                 0.0));
}

EXTENSION_NOINLINE
bool ST_Intersects_LineString_MultiPolygon(int8_t* l,
                                           int64_t lsize,
                                           double* lbounds,
                                           int64_t lbounds_size,
                                           int8_t* mpoly_coords,
                                           int64_t mpoly_coords_size,
                                           int32_t* mpoly_ring_sizes,
                                           int64_t mpoly_num_rings,
                                           int32_t* mpoly_poly_sizes,
                                           int64_t mpoly_num_polys,
                                           double* mpoly_bounds,
                                           int64_t mpoly_bounds_size,
                                           int32_t ic1,
                                           int32_t isr1,
                                           int32_t ic2,
                                           int32_t isr2,
                                           int32_t osr) {
  if (lbounds && mpoly_bounds) {
    if (!box_overlaps_box(lbounds, lbounds_size, mpoly_bounds, mpoly_bounds_size)) {
      return false;
    }
  }

  // Check for spatial intersection.
  // One way to do that would be to start with linestring's first point, if it's inside
  // any of the polygons - it means intersection. Otherwise follow the linestring, segment
  // by segment, checking for intersections with polygon shapes/holes, bail as soon as we
  // cross into a polygon.

  // Or, alternatively, just measure the distance:
  return tol_zero(ST_Distance_LineString_MultiPolygon(l,
                                                      lsize,
                                                      mpoly_coords,
                                                      mpoly_coords_size,
                                                      mpoly_ring_sizes,
                                                      mpoly_num_rings,
                                                      mpoly_poly_sizes,
                                                      mpoly_num_polys,
                                                      ic1,
                                                      isr1,
                                                      ic2,
                                                      isr2,
                                                      osr,
                                                      0.0));
}

EXTENSION_INLINE
bool ST_Intersects_Polygon_Point(int8_t* poly,
                                 int64_t polysize,
                                 int32_t* poly_ring_sizes,
                                 int64_t poly_num_rings,
                                 double* poly_bounds,
                                 int64_t poly_bounds_size,
                                 int8_t* p,
                                 int64_t psize,
                                 int32_t ic1,
                                 int32_t isr1,
                                 int32_t ic2,
                                 int32_t isr2,
                                 int32_t osr) {
  return Contains_Polygon_Point_Impl<double, EdgeBehavior::kIncludePointOnEdge>(
      poly,
      polysize,
      poly_ring_sizes,
      poly_num_rings,
      poly_bounds,
      poly_bounds_size,
      p,
      psize,
      ic1,
      isr1,
      ic2,
      isr2,
      osr);
}

EXTENSION_INLINE
bool ST_cIntersects_Polygon_Point(int8_t* poly,
                                  int64_t polysize,
                                  int32_t* poly_ring_sizes,
                                  int64_t poly_num_rings,
                                  double* poly_bounds,
                                  int64_t poly_bounds_size,
                                  int8_t* p,
                                  int64_t psize,
                                  int32_t ic1,
                                  int32_t isr1,
                                  int32_t ic2,
                                  int32_t isr2,
                                  int32_t osr) {
  return Contains_Polygon_Point_Impl<int64_t, EdgeBehavior::kIncludePointOnEdge>(
      poly,
      polysize,
      poly_ring_sizes,
      poly_num_rings,
      poly_bounds,
      poly_bounds_size,
      p,
      psize,
      ic1,
      isr1,
      ic2,
      isr2,
      osr);
}

// ---------------------------------------------------------------------------
// Covering-classified polygon/point predicates (Phase 4.2 step-4).
//
// The translator appends a plan-time S2 covering of a polygon LITERAL to these
// variants: two sorted BIGINT cell-id arrays + the covering level. Each row's
// point maps to exactly one level-L cell, so classification is a pair of
// binary searches:
//   inside_ids hit  -> point lies strictly inside an interior cell -> TRUE
//                      (contains/intersects both), no refine needed
//   maybe_ids hit   -> boundary cell -> fall through to the exact refine
//   neither         -> cell absent from the covering -> disjoint -> FALSE
//
// The builder only marks a cell "inside" when it has zero boundary contact,
// so verdicts are exact — the three classes are airtight, not a heuristic.
DEVICE ALWAYS_INLINE int32_t s2_covering_find(const int64_t cell,
                                              const int64_t* ids,
                                              const int64_t nids) {
  int64_t lo = 0, hi = nids - 1;
  while (lo <= hi) {
    const int64_t mid = (lo + hi) >> 1;
    const int64_t v = ids[mid];
    if (v == cell) {
      return 1;
    }
    if (v < cell) {
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return 0;
}

// 1 = inside an interior cell, -1 = outside the covering, 0 = boundary cell.
DEVICE ALWAYS_INLINE int32_t s2_covering_classify_point(
    const int8_t* p,
    const int32_t ic2,
    const int32_t isr2,
    const int32_t osr,
    const int8_t* cover_inside,
    const int64_t cover_inside_size,
    const int8_t* cover_maybe,
    const int64_t cover_maybe_size,
    const int32_t cover_level) {
  // Coverings are only built for geographic (4326) literals; bail to refine
  // on anything else or on a degenerate covering.
  if (cover_level < 0 || osr != 4326) {
    return 0;
  }
  // The id arrays arrive as TINYINT byte constants — literal-array codegen
  // has no BIGINT subtype — reinterpreted here exactly like compressed
  // coord literals are read through get_coord. Byte-count sizes; an empty
  // array constant may carry a null pointer — treat it as size 0.
  const int64_t* const inside_ids = reinterpret_cast<const int64_t*>(cover_inside);
  const int64_t* const maybe_ids = reinterpret_cast<const int64_t*>(cover_maybe);
  const int64_t ni = cover_inside ? (cover_inside_size >> 3) : int64_t(0);
  const int64_t nm = cover_maybe ? (cover_maybe_size >> 3) : int64_t(0);
  if (ni == 0 && nm == 0) {
    return 0;
  }
  const Point2D pt = get_point(p, 0, ic2, isr2, osr);
  const int64_t cell = S2_LonLatToCell(pt.x, pt.y, cover_level);
  if (cell == inline_null_value<int64_t>()) {
    return 0;
  }
  if (s2_covering_find(cell, inside_ids, ni)) {
    return 1;
  }
  if (s2_covering_find(cell, maybe_ids, nm)) {
    return 0;
  }
  return -1;
}

EXTENSION_NOINLINE
bool ST_CVR_Contains_Polygon_Point(int8_t* poly,
                                   int64_t polysize,
                                   int32_t* poly_ring_sizes,
                                   int64_t poly_num_rings,
                                   double* poly_bounds,
                                   int64_t poly_bounds_size,
                                   int8_t* p,
                                   int64_t psize,
                                   int32_t ic1,
                                   int32_t isr1,
                                   int32_t ic2,
                                   int32_t isr2,
                                   int32_t osr,
                                   int8_t* cover_inside,
                                   int64_t cover_inside_size,
                                   int8_t* cover_maybe,
                                   int64_t cover_maybe_size,
                                   int32_t cover_level) {
  const int32_t cls = s2_covering_classify_point(p,
                                                 ic2,
                                                 isr2,
                                                 osr,
                                                 cover_inside,
                                                 cover_inside_size,
                                                 cover_maybe,
                                                 cover_maybe_size,
                                                 cover_level);
  if (cls > 0) {
    return true;
  }
  if (cls < 0) {
    return false;
  }
  return Contains_Polygon_Point_Impl<double, EdgeBehavior::kExcludePointOnEdge>(
      poly,
      polysize,
      poly_ring_sizes,
      poly_num_rings,
      poly_bounds,
      poly_bounds_size,
      p,
      psize,
      ic1,
      isr1,
      ic2,
      isr2,
      osr);
}

EXTENSION_NOINLINE
bool ST_CVR_Intersects_Polygon_Point(int8_t* poly,
                                     int64_t polysize,
                                     int32_t* poly_ring_sizes,
                                     int64_t poly_num_rings,
                                     double* poly_bounds,
                                     int64_t poly_bounds_size,
                                     int8_t* p,
                                     int64_t psize,
                                     int32_t ic1,
                                     int32_t isr1,
                                     int32_t ic2,
                                     int32_t isr2,
                                     int32_t osr,
                                     int8_t* cover_inside,
                                     int64_t cover_inside_size,
                                     int8_t* cover_maybe,
                                     int64_t cover_maybe_size,
                                     int32_t cover_level) {
  const int32_t cls = s2_covering_classify_point(p,
                                                 ic2,
                                                 isr2,
                                                 osr,
                                                 cover_inside,
                                                 cover_inside_size,
                                                 cover_maybe,
                                                 cover_maybe_size,
                                                 cover_level);
  if (cls > 0) {
    return true;
  }
  if (cls < 0) {
    return false;
  }
  return Contains_Polygon_Point_Impl<double, EdgeBehavior::kIncludePointOnEdge>(
      poly,
      polysize,
      poly_ring_sizes,
      poly_num_rings,
      poly_bounds,
      poly_bounds_size,
      p,
      psize,
      ic1,
      isr1,
      ic2,
      isr2,
      osr);
}

EXTENSION_INLINE
bool ST_Intersects_Polygon_LineString(int8_t* poly,
                                      int64_t polysize,
                                      int32_t* poly_ring_sizes,
                                      int64_t poly_num_rings,
                                      double* poly_bounds,
                                      int64_t poly_bounds_size,
                                      int8_t* l,
                                      int64_t lsize,
                                      double* lbounds,
                                      int64_t lbounds_size,
                                      int32_t ic1,
                                      int32_t isr1,
                                      int32_t ic2,
                                      int32_t isr2,
                                      int32_t osr) {
  return ST_Intersects_LineString_Polygon(l,
                                          lsize,
                                          lbounds,
                                          lbounds_size,
                                          poly,
                                          polysize,
                                          poly_ring_sizes,
                                          poly_num_rings,
                                          poly_bounds,
                                          poly_bounds_size,
                                          ic2,
                                          isr2,
                                          ic1,
                                          isr1,
                                          osr);
}

EXTENSION_NOINLINE
bool ST_Intersects_Polygon_Polygon(int8_t* poly1_coords,
                                   int64_t poly1_coords_size,
                                   int32_t* poly1_ring_sizes,
                                   int64_t poly1_num_rings,
                                   double* poly1_bounds,
                                   int64_t poly1_bounds_size,
                                   int8_t* poly2_coords,
                                   int64_t poly2_coords_size,
                                   int32_t* poly2_ring_sizes,
                                   int64_t poly2_num_rings,
                                   double* poly2_bounds,
                                   int64_t poly2_bounds_size,
                                   int32_t ic1,
                                   int32_t isr1,
                                   int32_t ic2,
                                   int32_t isr2,
                                   int32_t osr) {
  if (poly1_bounds && poly2_bounds) {
    if (!box_overlaps_box(
            poly1_bounds, poly1_bounds_size, poly2_bounds, poly2_bounds_size)) {
      return false;
    }
  }

  return tol_zero(ST_Distance_Polygon_Polygon(poly1_coords,
                                              poly1_coords_size,
                                              poly1_ring_sizes,
                                              poly1_num_rings,
                                              poly2_coords,
                                              poly2_coords_size,
                                              poly2_ring_sizes,
                                              poly2_num_rings,
                                              ic1,
                                              isr1,
                                              ic2,
                                              isr2,
                                              osr,
                                              0.0));
}

EXTENSION_NOINLINE
bool ST_Intersects_Polygon_MultiPolygon(int8_t* poly_coords,
                                        int64_t poly_coords_size,
                                        int32_t* poly_ring_sizes,
                                        int64_t poly_num_rings,
                                        double* poly_bounds,
                                        int64_t poly_bounds_size,
                                        int8_t* mpoly_coords,
                                        int64_t mpoly_coords_size,
                                        int32_t* mpoly_ring_sizes,
                                        int64_t mpoly_num_rings,
                                        int32_t* mpoly_poly_sizes,
                                        int64_t mpoly_num_polys,
                                        double* mpoly_bounds,
                                        int64_t mpoly_bounds_size,
                                        int32_t ic1,
                                        int32_t isr1,
                                        int32_t ic2,
                                        int32_t isr2,
                                        int32_t osr) {
  if (poly_bounds && mpoly_bounds) {
    if (!box_overlaps_box(
            poly_bounds, poly_bounds_size, mpoly_bounds, mpoly_bounds_size)) {
      return false;
    }
  }

  return tol_zero(ST_Distance_Polygon_MultiPolygon(poly_coords,
                                                   poly_coords_size,
                                                   poly_ring_sizes,
                                                   poly_num_rings,
                                                   mpoly_coords,
                                                   mpoly_coords_size,
                                                   mpoly_ring_sizes,
                                                   mpoly_num_rings,
                                                   mpoly_poly_sizes,
                                                   mpoly_num_polys,
                                                   ic1,
                                                   isr1,
                                                   ic2,
                                                   isr2,
                                                   osr,
                                                   0.0));
}

EXTENSION_INLINE
bool ST_Intersects_MultiPolygon_Point(int8_t* mpoly_coords,
                                      int64_t mpoly_coords_size,
                                      int32_t* mpoly_ring_sizes,
                                      int64_t mpoly_num_rings,
                                      int32_t* mpoly_poly_sizes,
                                      int64_t mpoly_num_polys,
                                      double* mpoly_bounds,
                                      int64_t mpoly_bounds_size,
                                      int8_t* p,
                                      int64_t psize,
                                      int32_t ic1,
                                      int32_t isr1,
                                      int32_t ic2,
                                      int32_t isr2,
                                      int32_t osr) {
  return Contains_MultiPolygon_Point_Impl<double, EdgeBehavior::kIncludePointOnEdge>(
      mpoly_coords,
      mpoly_coords_size,
      mpoly_ring_sizes,
      mpoly_num_rings,
      mpoly_poly_sizes,
      mpoly_num_polys,
      mpoly_bounds,
      mpoly_bounds_size,
      p,
      psize,
      ic1,
      isr1,
      ic2,
      isr2,
      osr);
}

EXTENSION_INLINE
bool ST_cIntersects_MultiPolygon_Point(int8_t* mpoly_coords,
                                       int64_t mpoly_coords_size,
                                       int32_t* mpoly_ring_sizes,
                                       int64_t mpoly_num_rings,
                                       int32_t* mpoly_poly_sizes,
                                       int64_t mpoly_num_polys,
                                       double* mpoly_bounds,
                                       int64_t mpoly_bounds_size,
                                       int8_t* p,
                                       int64_t psize,
                                       int32_t ic1,
                                       int32_t isr1,
                                       int32_t ic2,
                                       int32_t isr2,
                                       int32_t osr) {
  return Contains_MultiPolygon_Point_Impl<int64_t, EdgeBehavior::kIncludePointOnEdge>(
      mpoly_coords,
      mpoly_coords_size,
      mpoly_ring_sizes,
      mpoly_num_rings,
      mpoly_poly_sizes,
      mpoly_num_polys,
      mpoly_bounds,
      mpoly_bounds_size,
      p,
      psize,
      ic1,
      isr1,
      ic2,
      isr2,
      osr);
}

EXTENSION_INLINE
bool ST_Intersects_MultiPolygon_LineString(int8_t* mpoly_coords,
                                           int64_t mpoly_coords_size,
                                           int32_t* mpoly_ring_sizes,
                                           int64_t mpoly_num_rings,
                                           int32_t* mpoly_poly_sizes,
                                           int64_t mpoly_num_polys,
                                           double* mpoly_bounds,
                                           int64_t mpoly_bounds_size,
                                           int8_t* l,
                                           int64_t lsize,
                                           double* lbounds,
                                           int64_t lbounds_size,
                                           int32_t ic1,
                                           int32_t isr1,
                                           int32_t ic2,
                                           int32_t isr2,
                                           int32_t osr) {
  return ST_Intersects_LineString_MultiPolygon(l,
                                               lsize,
                                               lbounds,
                                               lbounds_size,
                                               mpoly_coords,
                                               mpoly_coords_size,
                                               mpoly_ring_sizes,
                                               mpoly_num_rings,
                                               mpoly_poly_sizes,
                                               mpoly_num_polys,
                                               mpoly_bounds,
                                               mpoly_bounds_size,
                                               ic2,
                                               isr2,
                                               ic1,
                                               isr1,
                                               osr);
}

EXTENSION_INLINE
bool ST_Intersects_MultiPolygon_Polygon(int8_t* mpoly_coords,
                                        int64_t mpoly_coords_size,
                                        int32_t* mpoly_ring_sizes,
                                        int64_t mpoly_num_rings,
                                        int32_t* mpoly_poly_sizes,
                                        int64_t mpoly_num_polys,
                                        double* mpoly_bounds,
                                        int64_t mpoly_bounds_size,
                                        int8_t* poly_coords,
                                        int64_t poly_coords_size,
                                        int32_t* poly_ring_sizes,
                                        int64_t poly_num_rings,
                                        double* poly_bounds,
                                        int64_t poly_bounds_size,
                                        int32_t ic1,
                                        int32_t isr1,
                                        int32_t ic2,
                                        int32_t isr2,
                                        int32_t osr) {
  return ST_Intersects_Polygon_MultiPolygon(poly_coords,
                                            poly_coords_size,
                                            poly_ring_sizes,
                                            poly_num_rings,
                                            poly_bounds,
                                            poly_bounds_size,
                                            mpoly_coords,
                                            mpoly_coords_size,
                                            mpoly_ring_sizes,
                                            mpoly_num_rings,
                                            mpoly_poly_sizes,
                                            mpoly_num_polys,
                                            mpoly_bounds,
                                            mpoly_bounds_size,
                                            ic2,
                                            isr2,
                                            ic1,
                                            isr1,
                                            osr);
}

EXTENSION_INLINE
bool ST_Intersects_MultiPolygon_MultiPolygon(int8_t* mpoly1_coords,
                                             int64_t mpoly1_coords_size,
                                             int32_t* mpoly1_ring_sizes,
                                             int64_t mpoly1_num_rings,
                                             int32_t* mpoly1_poly_sizes,
                                             int64_t mpoly1_num_polys,
                                             double* mpoly1_bounds,
                                             int64_t mpoly1_bounds_size,
                                             int8_t* mpoly2_coords,
                                             int64_t mpoly2_coords_size,
                                             int32_t* mpoly2_ring_sizes,
                                             int64_t mpoly2_num_rings,
                                             int32_t* mpoly2_poly_sizes,
                                             int64_t mpoly2_num_polys,
                                             double* mpoly2_bounds,
                                             int64_t mpoly2_bounds_size,
                                             int32_t ic1,
                                             int32_t isr1,
                                             int32_t ic2,
                                             int32_t isr2,
                                             int32_t osr) {
  if (mpoly1_bounds && mpoly2_bounds) {
    if (!box_overlaps_box(
            mpoly1_bounds, mpoly1_bounds_size, mpoly2_bounds, mpoly2_bounds_size)) {
      return false;
    }
  }

  return tol_zero(ST_Distance_MultiPolygon_MultiPolygon(mpoly1_coords,
                                                        mpoly1_coords_size,
                                                        mpoly1_ring_sizes,
                                                        mpoly1_num_rings,
                                                        mpoly1_poly_sizes,
                                                        mpoly1_num_polys,
                                                        mpoly2_coords,
                                                        mpoly2_coords_size,
                                                        mpoly2_ring_sizes,
                                                        mpoly2_num_rings,
                                                        mpoly2_poly_sizes,
                                                        mpoly2_num_polys,
                                                        ic1,
                                                        isr1,
                                                        ic2,
                                                        isr2,
                                                        osr,
                                                        0.0));
}

EXTENSION_INLINE
int64_t HeavyDB_Geo_PolyBoundsPtr(double* bounds, int64_t size) {
  return reinterpret_cast<int64_t>(bounds);
}

// TODO Update for UTM. This assumes x and y are independent, which is not true for UTM.
EXTENSION_NOINLINE
double convert_meters_to_pixel_width(const double meters,
                                     int8_t* p,
                                     const int64_t psize,
                                     const int32_t ic,
                                     const int32_t isr,
                                     const int32_t osr,
                                     const double min_lon,
                                     const double max_lon,
                                     const int32_t img_width,
                                     const double min_width) {
  const double const1 = 0.017453292519943295769236907684886;
  const double const2 = 6372797.560856;
  const auto lon = decompress_coord<X>(p, 0, ic);
  const auto lat = decompress_coord<Y>(p, 0, ic);
  double t1 = sinf(meters / (2.0 * const2));
  double t2 = cosf(const1 * lat);
  const double newlon = lon - (2.0 * asinf(t1 / t2)) / const1;
  t1 = transform_point<X>({lon, {}}, isr, osr).x;
  t2 = transform_point<X>({newlon, {}}, isr, osr).x;
  const double min_domain_x = transform_point<X>({min_lon, {}}, isr, osr).x;
  const double max_domain_x = transform_point<X>({max_lon, {}}, isr, osr).x;
  const double domain_diff = max_domain_x - min_domain_x;
  t1 = ((t1 - min_domain_x) / domain_diff) * static_cast<double>(img_width);
  t2 = ((t2 - min_domain_x) / domain_diff) * static_cast<double>(img_width);

  // TODO(croot): need to account for edge cases, such as getting close to the poles.
  const double sz = fabs(t1 - t2);
  return (sz < min_width ? min_width : sz);
}

// TODO Update for UTM. This assumes x and y are independent, which is not true for UTM.
EXTENSION_NOINLINE
double convert_meters_to_pixel_height(const double meters,
                                      int8_t* p,
                                      const int64_t psize,
                                      const int32_t ic,
                                      const int32_t isr,
                                      const int32_t osr,
                                      const double min_lat,
                                      const double max_lat,
                                      const int32_t img_height,
                                      const double min_height) {
  const double const1 = 0.017453292519943295769236907684886;
  const double const2 = 6372797.560856;
  const auto lat = decompress_coord<Y>(p, 0, ic);
  const double latdiff = meters / (const1 * const2);
  const double newlat =
      (lat < 0) ? lat + latdiff : lat - latdiff;  // assumes a lat range of [-90, 90]
  double t1 = transform_point<Y>({{}, lat}, isr, osr).y;
  double t2 = transform_point<Y>({{}, newlat}, isr, osr).y;
  const double min_domain_y = transform_point<Y>({{}, min_lat}, isr, osr).y;
  const double max_domain_y = transform_point<Y>({{}, max_lat}, isr, osr).y;
  const double domain_diff = max_domain_y - min_domain_y;
  t1 = ((t1 - min_domain_y) / domain_diff) * static_cast<double>(img_height);
  t2 = ((t2 - min_domain_y) / domain_diff) * static_cast<double>(img_height);

  // TODO(croot): need to account for edge cases, such as getting close to the poles.
  const double sz = fabs(t1 - t2);
  return (sz < min_height ? min_height : sz);
}

EXTENSION_NOINLINE bool is_point_in_view(int8_t* p,
                                         const int64_t psize,
                                         const int32_t ic,
                                         const double min_lon,
                                         const double max_lon,
                                         const double min_lat,
                                         const double max_lat) {
  const auto lon = decompress_coord<X>(p, 0, ic);
  const auto lat = decompress_coord<Y>(p, 0, ic);
  return !(lon < min_lon || lon > max_lon || lat < min_lat || lat > max_lat);
}

EXTENSION_NOINLINE bool is_point_size_in_view(int8_t* p,
                                              const int64_t psize,
                                              const int32_t ic,
                                              const double meters,
                                              const double min_lon,
                                              const double max_lon,
                                              const double min_lat,
                                              const double max_lat) {
  const double const1 = 0.017453292519943295769236907684886;
  const double const2 = 6372797.560856;
  const auto lon = decompress_coord<X>(p, 0, ic);
  const auto lat = decompress_coord<Y>(p, 0, ic);
  const double latdiff = meters / (const1 * const2);
  const double t1 = sinf(meters / (2.0 * const2));
  const double t2 = cosf(const1 * lat);
  const double londiff = (2.0 * asinf(t1 / t2)) / const1;
  return !(lon + londiff < min_lon || lon - londiff > max_lon ||
           lat + latdiff < min_lat || lat - latdiff > max_lat);
}

#ifndef __CUDACC__

Geospatial::GeoPoint to_Geospatial_GeoPoint(GeoPoint& p) {
  int8_t* ptr = p.ptr;
  int32_t lsize = p.getSize();
  int32_t ic = p.getCompression();
  int32_t isr = p.getInputSrid();
  int32_t osr = p.getOutputSrid();

  double x = ST_X_Point(ptr, lsize, ic, isr, osr);
  double y = ST_Y_Point(ptr, lsize, ic, isr, osr);
  auto point = Geospatial::GeoPoint(std::vector<double>{x, y});
  return point;
}

Geospatial::GeoMultiPoint to_Geospatial_GeoMultiPoint(GeoMultiPoint& mp) {
  int8_t* ptr = mp.ptr;
  int32_t lsize = mp.getSize();
  int32_t ic = mp.getCompression();
  int32_t isr = mp.getInputSrid();
  int32_t osr = mp.getOutputSrid();

  std::vector<double> coords =
      *Geospatial::decompress_coords<double, int32_t>(ic, ptr, lsize);
  auto multipoint = Geospatial::GeoMultiPoint(coords);
  multipoint.transform(isr, osr);
  return multipoint;
}

Geospatial::GeoLineString to_Geospatial_GeoLineString(GeoLineString& l) {
  int8_t* ptr = l.ptr;
  int32_t lsize = l.getSize();
  int32_t ic = l.getCompression();
  int32_t isr = l.getInputSrid();
  int32_t osr = l.getOutputSrid();

  std::vector<double> coords =
      *Geospatial::decompress_coords<double, int32_t>(ic, ptr, lsize);
  auto linestring = Geospatial::GeoLineString(coords);
  linestring.transform(isr, osr);
  return linestring;
}

Geospatial::GeoMultiLineString to_Geospatial_GeoMultiLineString(GeoMultiLineString& ml) {
  int8_t* ptr = ml.ptr;
  int32_t ml_coords_size = ml.getCoordsSize();
  int32_t* linestring_sizes = reinterpret_cast<int32_t*>(ml.getLineStringSizes());
  int32_t num_linestrings = ml.getNumLineStrings();
  int32_t ic = ml.getCompression();
  int32_t isr = ml.getInputSrid();
  int32_t osr = ml.getOutputSrid();

  std::vector<double> coords =
      *Geospatial::decompress_coords<double, int32_t>(ic, ptr, ml_coords_size);

  std::vector<int32_t> v_linestring_sizes(linestring_sizes,
                                          linestring_sizes + num_linestrings);

  auto multilinestring = Geospatial::GeoMultiLineString(coords, v_linestring_sizes);
  multilinestring.transform(isr, osr);
  return multilinestring;
}

Geospatial::GeoPolygon to_Geospatial_GeoPolygon(GeoPolygon& p) {
  int8_t* poly_coords = p.ptr_coords;
  int32_t poly_coords_size = p.getCoordsSize();
  int32_t* poly_ring_sizes = reinterpret_cast<int32_t*>(p.getRingSizes());
  int32_t poly_num_rings = p.getNumRings();
  int32_t ic = p.getCompression();
  int32_t isr = p.getInputSrid();
  int32_t osr = p.getOutputSrid();

  std::vector<double> coords =
      *Geospatial::decompress_coords<double, int32_t>(ic, poly_coords, poly_coords_size);

  std::vector<int32_t> ring_sizes(poly_ring_sizes, poly_ring_sizes + poly_num_rings);
  auto polygon = Geospatial::GeoPolygon(coords, ring_sizes);
  polygon.transform(isr, osr);
  return polygon;
}

Geospatial::GeoMultiPolygon to_Geospatial_GeoMultiPolygon(GeoMultiPolygon& mp) {
  int8_t* poly_coords = mp.ptr_coords;
  int32_t poly_coords_size = mp.getCoordsSize();
  int32_t* poly_ring_sizes = reinterpret_cast<int32_t*>(mp.getRingSizes());
  int32_t poly_num_rings = mp.getNumRings();
  int32_t* poly_sizes = reinterpret_cast<int32_t*>(mp.getPolygonSizes());
  int32_t num_polys = mp.getNumPolygons();
  int32_t ic = mp.getCompression();
  int32_t isr = mp.getInputSrid();
  int32_t osr = mp.getOutputSrid();

  std::vector<double> coords =
      *Geospatial::decompress_coords<double, int32_t>(ic, poly_coords, poly_coords_size);

  std::vector<int32_t> ring_sizes(poly_ring_sizes, poly_ring_sizes + poly_num_rings);
  std::vector<int32_t> poly_rings(poly_sizes, poly_sizes + num_polys);

  auto multipolygon = Geospatial::GeoMultiPolygon(coords, ring_sizes, poly_rings);
  multipolygon.transform(isr, osr);
  return multipolygon;
}

/*
  Return the Well-Known Text (WKT) representation of the geometry/geography
  without SRID metadata.

  Reference
  ---------
  https://postgis.net/docs/ST_AsText.html
*/
EXTENSION_NOINLINE TextEncodingNone ST_AsText__GeoPoint__cpu_(RowFunctionManager& mgr,
                                                              GeoPoint& p) {
  Geospatial::GeoPoint point = to_Geospatial_GeoPoint(p);
  std::string wkt = point.getWktString();
  return TextEncodingNone(mgr, wkt);
}

EXTENSION_NOINLINE TextEncodingNone
ST_AsText__GeoMultiPoint__cpu_(RowFunctionManager& mgr, GeoMultiPoint& mp) {
  Geospatial::GeoMultiPoint multipoint = to_Geospatial_GeoMultiPoint(mp);
  std::string wkt = multipoint.getWktString();
  return TextEncodingNone(mgr, wkt);
}

EXTENSION_NOINLINE TextEncodingNone
ST_AsText__GeoLineString__cpu_(RowFunctionManager& mgr, GeoLineString& l) {
  Geospatial::GeoLineString linestring = to_Geospatial_GeoLineString(l);
  std::string wkt = linestring.getWktString();
  return TextEncodingNone(mgr, wkt);
}

EXTENSION_NOINLINE TextEncodingNone
ST_AsText__GeoMultiLineString__cpu_(RowFunctionManager& mgr, GeoMultiLineString& ml) {
  Geospatial::GeoMultiLineString multilinestring = to_Geospatial_GeoMultiLineString(ml);
  std::string wkt = multilinestring.getWktString();
  return TextEncodingNone(mgr, wkt);
}

EXTENSION_NOINLINE TextEncodingNone ST_AsText__GeoPolygon__cpu_(RowFunctionManager& mgr,
                                                                GeoPolygon& p) {
  Geospatial::GeoPolygon polygon = to_Geospatial_GeoPolygon(p);
  std::string wkt = polygon.getWktString();
  return TextEncodingNone(mgr, wkt);
}

EXTENSION_NOINLINE TextEncodingNone
ST_AsText__GeoMultiPolygon__cpu_(RowFunctionManager& mgr, GeoMultiPolygon& mp) {
  Geospatial::GeoMultiPolygon multipolygon = to_Geospatial_GeoMultiPolygon(mp);
  std::string wkt = multipolygon.getWktString();
  return TextEncodingNone(mgr, wkt);
}

/*
  Alias for ST_AsText

  Reference
  ---------
  https://docs.snowflake.com/en/sql-reference/functions/st_aswkt
*/

EXTENSION_NOINLINE TextEncodingNone ST_AsWkt__GeoPoint__cpu_(RowFunctionManager& mgr,
                                                             GeoPoint& p) {
  return ST_AsText__GeoPoint__cpu_(mgr, p);
}

EXTENSION_NOINLINE TextEncodingNone ST_AsWkt__GeoMultiPoint__cpu_(RowFunctionManager& mgr,
                                                                  GeoMultiPoint& p) {
  return ST_AsText__GeoMultiPoint__cpu_(mgr, p);
}

EXTENSION_NOINLINE TextEncodingNone ST_AsWkt__GeoLineString__cpu_(RowFunctionManager& mgr,
                                                                  GeoLineString& p) {
  return ST_AsText__GeoLineString__cpu_(mgr, p);
}

EXTENSION_NOINLINE TextEncodingNone
ST_AsWkt__GeoMultiLineString__cpu_(RowFunctionManager& mgr, GeoMultiLineString& p) {
  return ST_AsText__GeoMultiLineString__cpu_(mgr, p);
}

EXTENSION_NOINLINE TextEncodingNone ST_AsWkt__GeoPolygon__cpu_(RowFunctionManager& mgr,
                                                               GeoPolygon& p) {
  return ST_AsText__GeoPolygon__cpu_(mgr, p);
}

EXTENSION_NOINLINE TextEncodingNone
ST_AsWkt__GeoMultiPolygon__cpu_(RowFunctionManager& mgr, GeoMultiPolygon& p) {
  return ST_AsText__GeoMultiPolygon__cpu_(mgr, p);
}

/*
  Return the OGC/ISO Well-Known Binary (WKB) representation of the
  geometry/geography without SRID meta data.

  Reference
  ---------
  https://postgis.net/docs/ST_AsBinary.html
  https://libgeos.org/specifications/wkb/
*/

template <typename T>
ALWAYS_INLINE std::string __wkb_to_str(T& geometry) {
  std::vector<uint8_t> bytes;

  bool ok = geometry.getWkb(bytes);
  if (!ok) {
    return std::string();
  }

  std::ostringstream ss;
  for (auto b : bytes) {
    ss << std::setfill('0') << std::setw(2) << std::hex << static_cast<int>(b);
  }
  return ss.str();
}

EXTENSION_NOINLINE TextEncodingNone ST_AsBinary__GeoPoint__cpu_(RowFunctionManager& mgr,
                                                                GeoPoint& p) {
  Geospatial::GeoPoint point = to_Geospatial_GeoPoint(p);
  std::string wkb = __wkb_to_str(point);
  return TextEncodingNone(mgr, wkb);
}

EXTENSION_NOINLINE TextEncodingNone
ST_AsBinary__GeoMultiPoint__cpu_(RowFunctionManager& mgr, GeoMultiPoint& mp) {
  Geospatial::GeoMultiPoint multipoint = to_Geospatial_GeoMultiPoint(mp);
  std::string wkb = __wkb_to_str(multipoint);
  return TextEncodingNone(mgr, wkb);
}

EXTENSION_NOINLINE TextEncodingNone
ST_AsBinary__GeoLineString__cpu_(RowFunctionManager& mgr, GeoLineString& l) {
  Geospatial::GeoLineString linestring = to_Geospatial_GeoLineString(l);
  std::string wkb = __wkb_to_str(linestring);
  return TextEncodingNone(mgr, wkb);
}

EXTENSION_NOINLINE TextEncodingNone
ST_AsBinary__GeoMultiLineString__cpu_(RowFunctionManager& mgr, GeoMultiLineString& ml) {
  Geospatial::GeoMultiLineString multilinestring = to_Geospatial_GeoMultiLineString(ml);
  std::string wkb = __wkb_to_str(multilinestring);
  return TextEncodingNone(mgr, wkb);
}

EXTENSION_NOINLINE TextEncodingNone ST_AsBinary__GeoPolygon__cpu_(RowFunctionManager& mgr,
                                                                  GeoPolygon& p) {
  Geospatial::GeoPolygon polygon = to_Geospatial_GeoPolygon(p);
  std::string wkb = __wkb_to_str(polygon);
  return TextEncodingNone(mgr, wkb);
}

EXTENSION_NOINLINE TextEncodingNone
ST_AsBinary__GeoMultiPolygon__cpu_(RowFunctionManager& mgr, GeoMultiPolygon& mp) {
  Geospatial::GeoMultiPolygon multipolygon = to_Geospatial_GeoMultiPolygon(mp);
  std::string wkb = __wkb_to_str(multipolygon);
  return TextEncodingNone(mgr, wkb);
}

/*
  Alias for ST_AsBinary

  Reference
  ---------
  https://docs.snowflake.com/en/sql-reference/functions/st_aswkb
*/

EXTENSION_NOINLINE TextEncodingNone ST_AsWkb__GeoPoint__cpu_(RowFunctionManager& mgr,
                                                             GeoPoint& p) {
  return ST_AsBinary__GeoPoint__cpu_(mgr, p);
}

EXTENSION_NOINLINE TextEncodingNone ST_AsWkb__GeoMultiPoint__cpu_(RowFunctionManager& mgr,
                                                                  GeoMultiPoint& p) {
  return ST_AsBinary__GeoMultiPoint__cpu_(mgr, p);
}

EXTENSION_NOINLINE TextEncodingNone ST_AsWkb__GeoLineString__cpu_(RowFunctionManager& mgr,
                                                                  GeoLineString& p) {
  return ST_AsBinary__GeoLineString__cpu_(mgr, p);
}

EXTENSION_NOINLINE TextEncodingNone
ST_AsWkb__GeoMultiLineString__cpu_(RowFunctionManager& mgr, GeoMultiLineString& p) {
  return ST_AsBinary__GeoMultiLineString__cpu_(mgr, p);
}

EXTENSION_NOINLINE TextEncodingNone ST_AsWkb__GeoPolygon__cpu_(RowFunctionManager& mgr,
                                                               GeoPolygon& p) {
  return ST_AsBinary__GeoPolygon__cpu_(mgr, p);
}

EXTENSION_NOINLINE TextEncodingNone
ST_AsWkb__GeoMultiPolygon__cpu_(RowFunctionManager& mgr, GeoMultiPolygon& p) {
  return ST_AsBinary__GeoMultiPolygon__cpu_(mgr, p);
}

/*
  Return the geometry as a GeoJSON "geometry" element.

  Reference
  ---------
  https://postgis.net/docs/ST_AsGeoJSON.html
*/
EXTENSION_NOINLINE TextEncodingNone
ST_AsGeoJSON__GeoPoint__cpu_(RowFunctionManager& mgr, GeoPoint& p) {
  Geospatial::GeoPoint point = to_Geospatial_GeoPoint(p);
  return TextEncodingNone(mgr, point.getGeoJSONString());
}

EXTENSION_NOINLINE TextEncodingNone
ST_AsGeoJSON__GeoMultiPoint__cpu_(RowFunctionManager& mgr, GeoMultiPoint& mp) {
  Geospatial::GeoMultiPoint multipoint = to_Geospatial_GeoMultiPoint(mp);
  return TextEncodingNone(mgr, multipoint.getGeoJSONString());
}

EXTENSION_NOINLINE TextEncodingNone
ST_AsGeoJSON__GeoLineString__cpu_(RowFunctionManager& mgr, GeoLineString& l) {
  Geospatial::GeoLineString linestring = to_Geospatial_GeoLineString(l);
  return TextEncodingNone(mgr, linestring.getGeoJSONString());
}

EXTENSION_NOINLINE TextEncodingNone
ST_AsGeoJSON__GeoMultiLineString__cpu_(RowFunctionManager& mgr,
                                       GeoMultiLineString& ml) {
  Geospatial::GeoMultiLineString multilinestring = to_Geospatial_GeoMultiLineString(ml);
  return TextEncodingNone(mgr, multilinestring.getGeoJSONString());
}

EXTENSION_NOINLINE TextEncodingNone
ST_AsGeoJSON__GeoPolygon__cpu_(RowFunctionManager& mgr, GeoPolygon& p) {
  Geospatial::GeoPolygon polygon = to_Geospatial_GeoPolygon(p);
  return TextEncodingNone(mgr, polygon.getGeoJSONString());
}

EXTENSION_NOINLINE TextEncodingNone
ST_AsGeoJSON__GeoMultiPolygon__cpu_(RowFunctionManager& mgr, GeoMultiPolygon& mp) {
  Geospatial::GeoMultiPolygon multipolygon = to_Geospatial_GeoMultiPolygon(mp);
  return TextEncodingNone(mgr, multipolygon.getGeoJSONString());
}

/*
  Return the geometry type of the argument as a PostGIS-style type
  name ('ST_Point', 'ST_LineString', ...). The result depends only on
  the overload's argument type, so no geometry decoding is needed.

  Reference
  ---------
  https://postgis.net/docs/ST_GeometryType.html
*/
EXTENSION_NOINLINE TextEncodingNone
ST_GeometryType__GeoPoint__cpu_(RowFunctionManager& mgr, GeoPoint&) {
  return TextEncodingNone(mgr, "ST_Point");
}

EXTENSION_NOINLINE TextEncodingNone
ST_GeometryType__GeoMultiPoint__cpu_(RowFunctionManager& mgr, GeoMultiPoint&) {
  return TextEncodingNone(mgr, "ST_MultiPoint");
}

EXTENSION_NOINLINE TextEncodingNone
ST_GeometryType__GeoLineString__cpu_(RowFunctionManager& mgr, GeoLineString&) {
  return TextEncodingNone(mgr, "ST_LineString");
}

EXTENSION_NOINLINE TextEncodingNone
ST_GeometryType__GeoMultiLineString__cpu_(RowFunctionManager& mgr,
                                          GeoMultiLineString&) {
  return TextEncodingNone(mgr, "ST_MultiLineString");
}

EXTENSION_NOINLINE TextEncodingNone
ST_GeometryType__GeoPolygon__cpu_(RowFunctionManager& mgr, GeoPolygon&) {
  return TextEncodingNone(mgr, "ST_Polygon");
}

EXTENSION_NOINLINE TextEncodingNone
ST_GeometryType__GeoMultiPolygon__cpu_(RowFunctionManager& mgr, GeoMultiPolygon&) {
  return TextEncodingNone(mgr, "ST_MultiPolygon");
}

/*
  Return the topological dimension of the geometry (0 for points,
  1 for lines, 2 for polygons), matching PostGIS ST_Dimension for
  OGC geometry types.

  Reference
  ---------
  https://postgis.net/docs/ST_Dimension.html
*/
EXTENSION_NOINLINE int32_t ST_Dimension__GeoPoint__cpu_(GeoPoint&) {
  return 0;
}

EXTENSION_NOINLINE int32_t ST_Dimension__GeoMultiPoint__cpu_(GeoMultiPoint&) {
  return 0;
}

EXTENSION_NOINLINE int32_t ST_Dimension__GeoLineString__cpu_(GeoLineString&) {
  return 1;
}

EXTENSION_NOINLINE int32_t ST_Dimension__GeoMultiLineString__cpu_(GeoMultiLineString&) {
  return 1;
}

EXTENSION_NOINLINE int32_t ST_Dimension__GeoPolygon__cpu_(GeoPolygon&) {
  return 2;
}

EXTENSION_NOINLINE int32_t ST_Dimension__GeoMultiPolygon__cpu_(GeoMultiPolygon&) {
  return 2;
}

/*
  Return the coordinate dimension of the geometry. HeavyDB geometries
  are always 2-dimensional (no Z or M support).

  Reference
  ---------
  https://postgis.net/docs/ST_CoordDim.html
*/
EXTENSION_NOINLINE int32_t ST_CoordDim__GeoPoint__cpu_(GeoPoint&) {
  return 2;
}

EXTENSION_NOINLINE int32_t ST_CoordDim__GeoMultiPoint__cpu_(GeoMultiPoint&) {
  return 2;
}

EXTENSION_NOINLINE int32_t ST_CoordDim__GeoLineString__cpu_(GeoLineString&) {
  return 2;
}

EXTENSION_NOINLINE int32_t ST_CoordDim__GeoMultiLineString__cpu_(GeoMultiLineString&) {
  return 2;
}

EXTENSION_NOINLINE int32_t ST_CoordDim__GeoPolygon__cpu_(GeoPolygon&) {
  return 2;
}

EXTENSION_NOINLINE int32_t ST_CoordDim__GeoMultiPolygon__cpu_(GeoMultiPolygon&) {
  return 2;
}

/* OGC IsClosed / NumInteriorRings / NumPoints accessors.

   Closure is checked on RAW stored coords — first==last is exact under
   geoint compression too (compression is deterministic per coordinate),
   so no decompression is needed. Element width is 4 bytes under
   COMPRESSION_GEOINT32, 8 otherwise.
*/

namespace {
DEVICE int32_t geo_coord_elem_size(const int32_t compression) {
  return compression == COMPRESSION_GEOINT32 ? 4 : 8;
}
}  // namespace

EXTENSION_NOINLINE bool ST_IsClosed__GeoLineString__cpu_(GeoLineString& l) {
  const int32_t esz = geo_coord_elem_size(l.getCompression());
  const int64_t n = l.getSize() / esz;
  if (n < 4) {  // fewer than two points cannot be closed (open by definition)
    return false;
  }
  if (esz == 4) {
    const int32_t* c = reinterpret_cast<const int32_t*>(l.ptr);
    return c[0] == c[n - 2] && c[1] == c[n - 1];
  }
  const double* c = reinterpret_cast<const double*>(l.ptr);
  return c[0] == c[n - 2] && c[1] == c[n - 1];
}

EXTENSION_NOINLINE bool ST_IsClosed__GeoMultiLineString__cpu_(GeoMultiLineString& ml) {
  const int32_t esz = geo_coord_elem_size(ml.getCompression());
  const int32_t* sizes =
      reinterpret_cast<const int32_t*>(ml.getLineStringSizes());
  const int32_t nparts = ml.getNumLineStrings();
  // OGC: every part must be closed
  int64_t off = 0;
  for (int32_t i = 0; i < nparts; ++i) {
    const int64_t n = static_cast<int64_t>(sizes[i]) * 2;  // points -> ordinates
    if (n < 4) {
      return false;
    }
    if (esz == 4) {
      const int32_t* c = reinterpret_cast<const int32_t*>(ml.getCoords());
      if (!(c[off] == c[off + n - 2] && c[off + 1] == c[off + n - 1])) {
        return false;
      }
    } else {
      const double* c = reinterpret_cast<const double*>(ml.getCoords());
      if (!(c[off] == c[off + n - 2] && c[off + 1] == c[off + n - 1])) {
        return false;
      }
    }
    off += n;
  }
  return nparts > 0;
}

EXTENSION_NOINLINE int32_t ST_NumInteriorRings__GeoPolygon__cpu_(GeoPolygon& p) {
  const int32_t n = p.getNumRings();
  return n > 0 ? n - 1 : 0;
}

EXTENSION_NOINLINE int32_t ST_NumInteriorRings__GeoMultiPolygon__cpu_(
    GeoMultiPolygon& mp) {
  // interior rings = total rings - one exterior ring per polygon part
  const int32_t n = mp.getNumRings() - mp.getNumPolygons();
  return n > 0 ? n : 0;
}

EXTENSION_NOINLINE int32_t ST_NumPoints__GeoLineString__cpu_(GeoLineString& l) {
  return l.getSize() / geo_coord_elem_size(l.getCompression()) / 2;
}

EXTENSION_NOINLINE int32_t ST_NumPoints__GeoMultiLineString__cpu_(
    GeoMultiLineString& ml) {
  return ml.getCoordsSize() / geo_coord_elem_size(ml.getCompression()) / 2;
}

/* MultiPoint/MultiLineString predicate type-pairs (OGC conformance batch 4).

   Intersects kernels reduce to the codebase's own idiom — tol_zero(distance)
   — reusing the existing distance matrix (MultiPoint is fully covered).
   MultiLineString x Polygon-family combos lack distance kernels, so those
   iterate parts and reuse the per-part LineString intersection kernels;
   part subranges are valid same-format coord arrays, and the sub-kernels
   null-check their bounds args. Contains(Polygon, MultiPoint) is strict
   per-point containment — a point exactly on the boundary fails strict
   contains, which is slightly stricter than OGC semantics (documented).
*/

EXTENSION_INLINE
bool ST_Intersects_MultiPoint_Point(int8_t* mp,
                                    int64_t mpsize,
                                    double* mp_bounds,
                                    int64_t mp_bounds_size,
                                    int8_t* p,
                                    int64_t psize,
                                    int32_t ic1,
                                    int32_t isr1,
                                    int32_t ic2,
                                    int32_t isr2,
                                    int32_t osr) {
  return tol_zero(ST_Distance_MultiPoint_Point(
      mp, mpsize, p, psize, ic1, isr1, ic2, isr2, osr, 0.0));
}

EXTENSION_INLINE
bool ST_Intersects_Point_MultiPoint(int8_t* p,
                                    int64_t psize,
                                    int8_t* mp,
                                    int64_t mpsize,
                                    double* mp_bounds,
                                    int64_t mp_bounds_size,
                                    int32_t ic1,
                                    int32_t isr1,
                                    int32_t ic2,
                                    int32_t isr2,
                                    int32_t osr) {
  return tol_zero(ST_Distance_Point_MultiPoint(
      p, psize, mp, mpsize, ic1, isr1, ic2, isr2, osr, 0.0));
}

EXTENSION_INLINE
bool ST_Intersects_MultiPoint_MultiPoint(int8_t* mp1,
                                         int64_t mp1size,
                                         double* mp1_bounds,
                                         int64_t mp1_bounds_size,
                                         int8_t* mp2,
                                         int64_t mp2size,
                                         double* mp2_bounds,
                                         int64_t mp2_bounds_size,
                                         int32_t ic1,
                                         int32_t isr1,
                                         int32_t ic2,
                                         int32_t isr2,
                                         int32_t osr) {
  if (mp1_bounds && mp2_bounds) {
    if (!box_overlaps_box(mp1_bounds, mp1_bounds_size, mp2_bounds, mp2_bounds_size)) {
      return false;
    }
  }
  return tol_zero(ST_Distance_MultiPoint_MultiPoint(
      mp1, mp1size, mp2, mp2size, ic1, isr1, ic2, isr2, osr, 0.0));
}

EXTENSION_INLINE
bool ST_Intersects_MultiPoint_LineString(int8_t* mp,
                                         int64_t mpsize,
                                         double* mp_bounds,
                                         int64_t mp_bounds_size,
                                         int8_t* l,
                                         int64_t lsize,
                                         double* lbounds,
                                         int64_t lbounds_size,
                                         int32_t ic1,
                                         int32_t isr1,
                                         int32_t ic2,
                                         int32_t isr2,
                                         int32_t osr) {
  if (mp_bounds && lbounds) {
    if (!box_overlaps_box(mp_bounds, mp_bounds_size, lbounds, lbounds_size)) {
      return false;
    }
  }
  return tol_zero(ST_Distance_MultiPoint_LineString(
      mp, mpsize, l, lsize, ic1, isr1, ic2, isr2, osr, 0.0));
}

EXTENSION_INLINE
bool ST_Intersects_LineString_MultiPoint(int8_t* l,
                                         int64_t lsize,
                                         double* lbounds,
                                         int64_t lbounds_size,
                                         int8_t* mp,
                                         int64_t mpsize,
                                         double* mp_bounds,
                                         int64_t mp_bounds_size,
                                         int32_t ic1,
                                         int32_t isr1,
                                         int32_t ic2,
                                         int32_t isr2,
                                         int32_t osr) {
  return ST_Intersects_MultiPoint_LineString(mp,
                                             mpsize,
                                             mp_bounds,
                                             mp_bounds_size,
                                             l,
                                             lsize,
                                             lbounds,
                                             lbounds_size,
                                             ic2,
                                             isr2,
                                             ic1,
                                             isr1,
                                             osr);
}

EXTENSION_INLINE
bool ST_Intersects_MultiPoint_MultiLineString(int8_t* mp,
                                              int64_t mpsize,
                                              double* mp_bounds,
                                              int64_t mp_bounds_size,
                                              int8_t* mls,
                                              int64_t mls_size,
                                              int32_t* mls_ls_sizes,
                                              int64_t mls_ls_num,
                                              double* mls_bounds,
                                              int64_t mls_bounds_size,
                                              int32_t ic1,
                                              int32_t isr1,
                                              int32_t ic2,
                                              int32_t isr2,
                                              int32_t osr) {
  if (mp_bounds && mls_bounds) {
    if (!box_overlaps_box(mp_bounds, mp_bounds_size, mls_bounds, mls_bounds_size)) {
      return false;
    }
  }
  return tol_zero(ST_Distance_MultiPoint_MultiLineString(mp,
                                                         mpsize,
                                                         mls,
                                                         mls_size,
                                                         mls_ls_sizes,
                                                         mls_ls_num,
                                                         ic1,
                                                         isr1,
                                                         ic2,
                                                         isr2,
                                                         osr,
                                                         0.0));
}

EXTENSION_INLINE
bool ST_Intersects_MultiLineString_MultiPoint(int8_t* mls,
                                              int64_t mls_size,
                                              int32_t* mls_ls_sizes,
                                              int64_t mls_ls_num,
                                              double* mls_bounds,
                                              int64_t mls_bounds_size,
                                              int8_t* mp,
                                              int64_t mpsize,
                                              double* mp_bounds,
                                              int64_t mp_bounds_size,
                                              int32_t ic1,
                                              int32_t isr1,
                                              int32_t ic2,
                                              int32_t isr2,
                                              int32_t osr) {
  return ST_Intersects_MultiPoint_MultiLineString(mp,
                                                  mpsize,
                                                  mp_bounds,
                                                  mp_bounds_size,
                                                  mls,
                                                  mls_size,
                                                  mls_ls_sizes,
                                                  mls_ls_num,
                                                  mls_bounds,
                                                  mls_bounds_size,
                                                  ic2,
                                                  isr2,
                                                  ic1,
                                                  isr1,
                                                  osr);
}

EXTENSION_INLINE
bool ST_Intersects_MultiPoint_Polygon(int8_t* mp,
                                      int64_t mpsize,
                                      double* mp_bounds,
                                      int64_t mp_bounds_size,
                                      int8_t* poly,
                                      int64_t polysize,
                                      int32_t* poly_ring_sizes,
                                      int64_t poly_num_rings,
                                      double* poly_bounds,
                                      int64_t poly_bounds_size,
                                      int32_t ic1,
                                      int32_t isr1,
                                      int32_t ic2,
                                      int32_t isr2,
                                      int32_t osr) {
  if (mp_bounds && poly_bounds) {
    if (!box_overlaps_box(mp_bounds, mp_bounds_size, poly_bounds, poly_bounds_size)) {
      return false;
    }
  }
  return tol_zero(ST_Distance_MultiPoint_Polygon(
      mp, mpsize, poly, polysize, poly_ring_sizes, poly_num_rings, ic1, isr1, ic2, isr2, osr, 0.0));
}

EXTENSION_INLINE
bool ST_Intersects_Polygon_MultiPoint(int8_t* poly,
                                      int64_t polysize,
                                      int32_t* poly_ring_sizes,
                                      int64_t poly_num_rings,
                                      double* poly_bounds,
                                      int64_t poly_bounds_size,
                                      int8_t* mp,
                                      int64_t mpsize,
                                      double* mp_bounds,
                                      int64_t mp_bounds_size,
                                      int32_t ic1,
                                      int32_t isr1,
                                      int32_t ic2,
                                      int32_t isr2,
                                      int32_t osr) {
  return ST_Intersects_MultiPoint_Polygon(mp,
                                          mpsize,
                                          mp_bounds,
                                          mp_bounds_size,
                                          poly,
                                          polysize,
                                          poly_ring_sizes,
                                          poly_num_rings,
                                          poly_bounds,
                                          poly_bounds_size,
                                          ic2,
                                          isr2,
                                          ic1,
                                          isr1,
                                          osr);
}

EXTENSION_INLINE
bool ST_Intersects_MultiPoint_MultiPolygon(int8_t* mp,
                                           int64_t mpsize,
                                           double* mp_bounds,
                                           int64_t mp_bounds_size,
                                           int8_t* mpoly,
                                           int64_t mpoly_size,
                                           int32_t* mpoly_ring_sizes,
                                           int64_t mpoly_num_rings,
                                           int32_t* mpoly_poly_sizes,
                                           int64_t mpoly_num_polys,
                                           double* mpoly_bounds,
                                           int64_t mpoly_bounds_size,
                                           int32_t ic1,
                                           int32_t isr1,
                                           int32_t ic2,
                                           int32_t isr2,
                                           int32_t osr) {
  if (mp_bounds && mpoly_bounds) {
    if (!box_overlaps_box(mp_bounds, mp_bounds_size, mpoly_bounds, mpoly_bounds_size)) {
      return false;
    }
  }
  return tol_zero(ST_Distance_MultiPoint_MultiPolygon(mp,
                                                      mpsize,
                                                      mpoly,
                                                      mpoly_size,
                                                      mpoly_ring_sizes,
                                                      mpoly_num_rings,
                                                      mpoly_poly_sizes,
                                                      mpoly_num_polys,
                                                      ic1,
                                                      isr1,
                                                      ic2,
                                                      isr2,
                                                      osr,
                                                      0.0));
}

EXTENSION_INLINE
bool ST_Intersects_MultiPolygon_MultiPoint(int8_t* mpoly,
                                           int64_t mpoly_size,
                                           int32_t* mpoly_ring_sizes,
                                           int64_t mpoly_num_rings,
                                           int32_t* mpoly_poly_sizes,
                                           int64_t mpoly_num_polys,
                                           double* mpoly_bounds,
                                           int64_t mpoly_bounds_size,
                                           int8_t* mp,
                                           int64_t mpsize,
                                           double* mp_bounds,
                                           int64_t mp_bounds_size,
                                           int32_t ic1,
                                           int32_t isr1,
                                           int32_t ic2,
                                           int32_t isr2,
                                           int32_t osr) {
  return ST_Intersects_MultiPoint_MultiPolygon(mp,
                                               mpsize,
                                               mp_bounds,
                                               mp_bounds_size,
                                               mpoly,
                                               mpoly_size,
                                               mpoly_ring_sizes,
                                               mpoly_num_rings,
                                               mpoly_poly_sizes,
                                               mpoly_num_polys,
                                               mpoly_bounds,
                                               mpoly_bounds_size,
                                               ic2,
                                               isr2,
                                               ic1,
                                               isr1,
                                               osr);
}

EXTENSION_INLINE
bool ST_Intersects_MultiLineString_Point(int8_t* mls,
                                         int64_t mls_size,
                                         int32_t* mls_ls_sizes,
                                         int64_t mls_ls_num,
                                         double* mls_bounds,
                                         int64_t mls_bounds_size,
                                         int8_t* p,
                                         int64_t psize,
                                         int32_t ic1,
                                         int32_t isr1,
                                         int32_t ic2,
                                         int32_t isr2,
                                         int32_t osr) {
  return tol_zero(ST_Distance_MultiLineString_Point(mls,
                                                    mls_size,
                                                    mls_ls_sizes,
                                                    mls_ls_num,
                                                    p,
                                                    psize,
                                                    ic1,
                                                    isr1,
                                                    ic2,
                                                    isr2,
                                                    osr,
                                                    0.0));
}

EXTENSION_INLINE
bool ST_Intersects_Point_MultiLineString(int8_t* p,
                                         int64_t psize,
                                         int8_t* mls,
                                         int64_t mls_size,
                                         int32_t* mls_ls_sizes,
                                         int64_t mls_ls_num,
                                         double* mls_bounds,
                                         int64_t mls_bounds_size,
                                         int32_t ic1,
                                         int32_t isr1,
                                         int32_t ic2,
                                         int32_t isr2,
                                         int32_t osr) {
  return tol_zero(ST_Distance_Point_MultiLineString(p,
                                                    psize,
                                                    mls,
                                                    mls_size,
                                                    mls_ls_sizes,
                                                    mls_ls_num,
                                                    ic1,
                                                    isr1,
                                                    ic2,
                                                    isr2,
                                                    osr,
                                                    0.0));
}

EXTENSION_INLINE
bool ST_Intersects_MultiLineString_MultiLineString(int8_t* mls1,
                                                   int64_t mls1_size,
                                                   int32_t* mls1_ls_sizes,
                                                   int64_t mls1_ls_num,
                                                   double* mls1_bounds,
                                                   int64_t mls1_bounds_size,
                                                   int8_t* mls2,
                                                   int64_t mls2_size,
                                                   int32_t* mls2_ls_sizes,
                                                   int64_t mls2_ls_num,
                                                   double* mls2_bounds,
                                                   int64_t mls2_bounds_size,
                                                   int32_t ic1,
                                                   int32_t isr1,
                                                   int32_t ic2,
                                                   int32_t isr2,
                                                   int32_t osr) {
  if (mls1_bounds && mls2_bounds) {
    if (!box_overlaps_box(mls1_bounds, mls1_bounds_size, mls2_bounds, mls2_bounds_size)) {
      return false;
    }
  }
  return tol_zero(ST_Distance_MultiLineString_MultiLineString(mls1,
                                                              mls1_size,
                                                              mls1_ls_sizes,
                                                              mls1_ls_num,
                                                              mls2,
                                                              mls2_size,
                                                              mls2_ls_sizes,
                                                              mls2_ls_num,
                                                              ic1,
                                                              isr1,
                                                              ic2,
                                                              isr2,
                                                              osr,
                                                              0.0));
}

// MultiLineString x LineString / polygon-family: iterate parts reusing the
// single-linestring kernels. Part subranges of the flat coord array are
// valid same-format linestring coord arrays; per-part bounds are not
// available, so null is passed (sub-kernels null-check bounds).
EXTENSION_INLINE
bool ST_Intersects_MultiLineString_LineString(int8_t* mls,
                                              int64_t mls_size,
                                              int32_t* mls_ls_sizes,
                                              int64_t mls_ls_num,
                                              double* mls_bounds,
                                              int64_t mls_bounds_size,
                                              int8_t* l,
                                              int64_t lsize,
                                              double* lbounds,
                                              int64_t lbounds_size,
                                              int32_t ic1,
                                              int32_t isr1,
                                              int32_t ic2,
                                              int32_t isr2,
                                              int32_t osr) {
  if (mls_bounds && lbounds) {
    if (!box_overlaps_box(mls_bounds, mls_bounds_size, lbounds, lbounds_size)) {
      return false;
    }
  }
  const int32_t unit = compression_unit_size(ic1);
  int64_t point_offset = 0;
  for (int64_t i = 0; i < mls_ls_num; ++i) {
    const int64_t part_points = mls_ls_sizes[i];
    int8_t* part = mls + point_offset * 2 * unit;
    if (ST_Intersects_LineString_Linestring(part,
                                            part_points * 2 * unit,
                                            nullptr,
                                            0,
                                            l,
                                            lsize,
                                            lbounds,
                                            lbounds_size,
                                            ic1,
                                            isr1,
                                            ic2,
                                            isr2,
                                            osr)) {
      return true;
    }
    point_offset += part_points;
  }
  return false;
}

EXTENSION_INLINE
bool ST_Intersects_LineString_MultiLineString(int8_t* l,
                                              int64_t lsize,
                                              double* lbounds,
                                              int64_t lbounds_size,
                                              int8_t* mls,
                                              int64_t mls_size,
                                              int32_t* mls_ls_sizes,
                                              int64_t mls_ls_num,
                                              double* mls_bounds,
                                              int64_t mls_bounds_size,
                                              int32_t ic1,
                                              int32_t isr1,
                                              int32_t ic2,
                                              int32_t isr2,
                                              int32_t osr) {
  return ST_Intersects_MultiLineString_LineString(mls,
                                                  mls_size,
                                                  mls_ls_sizes,
                                                  mls_ls_num,
                                                  mls_bounds,
                                                  mls_bounds_size,
                                                  l,
                                                  lsize,
                                                  lbounds,
                                                  lbounds_size,
                                                  ic2,
                                                  isr2,
                                                  ic1,
                                                  isr1,
                                                  osr);
}

EXTENSION_INLINE
bool ST_Intersects_MultiLineString_Polygon(int8_t* mls,
                                           int64_t mls_size,
                                           int32_t* mls_ls_sizes,
                                           int64_t mls_ls_num,
                                           double* mls_bounds,
                                           int64_t mls_bounds_size,
                                           int8_t* poly,
                                           int64_t polysize,
                                           int32_t* poly_ring_sizes,
                                           int64_t poly_num_rings,
                                           double* poly_bounds,
                                           int64_t poly_bounds_size,
                                           int32_t ic1,
                                           int32_t isr1,
                                           int32_t ic2,
                                           int32_t isr2,
                                           int32_t osr) {
  if (mls_bounds && poly_bounds) {
    if (!box_overlaps_box(mls_bounds, mls_bounds_size, poly_bounds, poly_bounds_size)) {
      return false;
    }
  }
  const int32_t unit = compression_unit_size(ic1);
  int64_t point_offset = 0;
  for (int64_t i = 0; i < mls_ls_num; ++i) {
    const int64_t part_points = mls_ls_sizes[i];
    int8_t* part = mls + point_offset * 2 * unit;
    if (ST_Intersects_LineString_Polygon(part,
                                         part_points * 2 * unit,
                                         nullptr,
                                         0,
                                         poly,
                                         polysize,
                                         poly_ring_sizes,
                                         poly_num_rings,
                                         poly_bounds,
                                         poly_bounds_size,
                                         ic1,
                                         isr1,
                                         ic2,
                                         isr2,
                                         osr)) {
      return true;
    }
    point_offset += part_points;
  }
  return false;
}

EXTENSION_INLINE
bool ST_Intersects_Polygon_MultiLineString(int8_t* poly,
                                           int64_t polysize,
                                           int32_t* poly_ring_sizes,
                                           int64_t poly_num_rings,
                                           double* poly_bounds,
                                           int64_t poly_bounds_size,
                                           int8_t* mls,
                                           int64_t mls_size,
                                           int32_t* mls_ls_sizes,
                                           int64_t mls_ls_num,
                                           double* mls_bounds,
                                           int64_t mls_bounds_size,
                                           int32_t ic1,
                                           int32_t isr1,
                                           int32_t ic2,
                                           int32_t isr2,
                                           int32_t osr) {
  return ST_Intersects_MultiLineString_Polygon(mls,
                                               mls_size,
                                               mls_ls_sizes,
                                               mls_ls_num,
                                               mls_bounds,
                                               mls_bounds_size,
                                               poly,
                                               polysize,
                                               poly_ring_sizes,
                                               poly_num_rings,
                                               poly_bounds,
                                               poly_bounds_size,
                                               ic2,
                                               isr2,
                                               ic1,
                                               isr1,
                                               osr);
}

EXTENSION_INLINE
bool ST_Intersects_MultiLineString_MultiPolygon(int8_t* mls,
                                                int64_t mls_size,
                                                int32_t* mls_ls_sizes,
                                                int64_t mls_ls_num,
                                                double* mls_bounds,
                                                int64_t mls_bounds_size,
                                                int8_t* mpoly,
                                                int64_t mpoly_size,
                                                int32_t* mpoly_ring_sizes,
                                                int64_t mpoly_num_rings,
                                                int32_t* mpoly_poly_sizes,
                                                int64_t mpoly_num_polys,
                                                double* mpoly_bounds,
                                                int64_t mpoly_bounds_size,
                                                int32_t ic1,
                                                int32_t isr1,
                                                int32_t ic2,
                                                int32_t isr2,
                                                int32_t osr) {
  if (mls_bounds && mpoly_bounds) {
    if (!box_overlaps_box(mls_bounds, mls_bounds_size, mpoly_bounds, mpoly_bounds_size)) {
      return false;
    }
  }
  const int32_t unit = compression_unit_size(ic1);
  int64_t point_offset = 0;
  for (int64_t i = 0; i < mls_ls_num; ++i) {
    const int64_t part_points = mls_ls_sizes[i];
    int8_t* part = mls + point_offset * 2 * unit;
    if (ST_Intersects_LineString_MultiPolygon(part,
                                              part_points * 2 * unit,
                                              nullptr,
                                              0,
                                              mpoly,
                                              mpoly_size,
                                              mpoly_ring_sizes,
                                              mpoly_num_rings,
                                              mpoly_poly_sizes,
                                              mpoly_num_polys,
                                              mpoly_bounds,
                                              mpoly_bounds_size,
                                              ic1,
                                              isr1,
                                              ic2,
                                              isr2,
                                              osr)) {
      return true;
    }
    point_offset += part_points;
  }
  return false;
}

EXTENSION_INLINE
bool ST_Intersects_MultiPolygon_MultiLineString(int8_t* mpoly,
                                                int64_t mpoly_size,
                                                int32_t* mpoly_ring_sizes,
                                                int64_t mpoly_num_rings,
                                                int32_t* mpoly_poly_sizes,
                                                int64_t mpoly_num_polys,
                                                double* mpoly_bounds,
                                                int64_t mpoly_bounds_size,
                                                int8_t* mls,
                                                int64_t mls_size,
                                                int32_t* mls_ls_sizes,
                                                int64_t mls_ls_num,
                                                double* mls_bounds,
                                                int64_t mls_bounds_size,
                                                int32_t ic1,
                                                int32_t isr1,
                                                int32_t ic2,
                                                int32_t isr2,
                                                int32_t osr) {
  return ST_Intersects_MultiLineString_MultiPolygon(mls,
                                                    mls_size,
                                                    mls_ls_sizes,
                                                    mls_ls_num,
                                                    mls_bounds,
                                                    mls_bounds_size,
                                                    mpoly,
                                                    mpoly_size,
                                                    mpoly_ring_sizes,
                                                    mpoly_num_rings,
                                                    mpoly_poly_sizes,
                                                    mpoly_num_polys,
                                                    mpoly_bounds,
                                                    mpoly_bounds_size,
                                                    ic2,
                                                    isr2,
                                                    ic1,
                                                    isr1,
                                                    osr);
}

// Contains(Polygon, MultiPoint): strict per-point containment — every point
// must satisfy strict point-in-polygon contains. Deviation from strict OGC
// semantics: a point exactly on the boundary fails here, whereas OGC
// contains tolerates boundary points when at least one interior point of
// the multipoint lies in the polygon interior.
EXTENSION_INLINE
bool ST_Contains_Polygon_MultiPoint(int8_t* poly,
                                    int64_t polysize,
                                    int32_t* poly_ring_sizes,
                                    int64_t poly_num_rings,
                                    double* poly_bounds,
                                    int64_t poly_bounds_size,
                                    int8_t* mp,
                                    int64_t mpsize,
                                    double* mp_bounds,
                                    int64_t mp_bounds_size,
                                    int32_t ic1,
                                    int32_t isr1,
                                    int32_t ic2,
                                    int32_t isr2,
                                    int32_t osr) {
  if (mp_bounds && poly_bounds) {
    if (!box_overlaps_box(mp_bounds, mp_bounds_size, poly_bounds, poly_bounds_size)) {
      return false;
    }
  }
  const int32_t unit = compression_unit_size(ic2);
  const int64_t num_coords = mpsize / unit;
  if (num_coords < 2) {
    return false;
  }
  const int64_t point_bytes = 2 * unit;
  // OGC contains: no point of the multipoint in the polygon exterior
  // (in-closure test passes), AND at least one point strictly interior.
  bool any_interior = false;
  for (int64_t i = 0; i < num_coords; i += 2) {
    const int8_t* pt = mp + i * unit;
    const bool in_closure =
        Contains_Polygon_Point_Impl<double, EdgeBehavior::kIncludePointOnEdge>(
            poly,
            polysize,
            poly_ring_sizes,
            poly_num_rings,
            poly_bounds,
            poly_bounds_size,
            pt,
            point_bytes,
            ic1,
            isr1,
            ic2,
            isr2,
            osr);
    if (!in_closure) {
      return false;
    }
    if (!any_interior) {
      any_interior =
          Contains_Polygon_Point_Impl<double, EdgeBehavior::kExcludePointOnEdge>(
              poly,
              polysize,
              poly_ring_sizes,
              poly_num_rings,
              poly_bounds,
              poly_bounds_size,
              pt,
              point_bytes,
              ic1,
              isr1,
              ic2,
              isr2,
              osr);
    }
  }
  return any_interior;
}

EXTENSION_INLINE
bool ST_Contains_MultiPolygon_MultiPoint(int8_t* mpoly,
                                         int64_t mpoly_size,
                                         int32_t* mpoly_ring_sizes,
                                         int64_t mpoly_num_rings,
                                         int32_t* mpoly_poly_sizes,
                                         int64_t mpoly_num_polys,
                                         double* mpoly_bounds,
                                         int64_t mpoly_bounds_size,
                                         int8_t* mp,
                                         int64_t mpsize,
                                         double* mp_bounds,
                                         int64_t mp_bounds_size,
                                         int32_t ic1,
                                         int32_t isr1,
                                         int32_t ic2,
                                         int32_t isr2,
                                         int32_t osr) {
  if (mp_bounds && mpoly_bounds) {
    if (!box_overlaps_box(mp_bounds, mp_bounds_size, mpoly_bounds, mpoly_bounds_size)) {
      return false;
    }
  }
  const int32_t unit = compression_unit_size(ic2);
  const int64_t num_coords = mpsize / unit;
  if (num_coords < 2) {
    return false;
  }
  const int64_t point_bytes = 2 * unit;
  bool any_interior = false;
  for (int64_t i = 0; i < num_coords; i += 2) {
    const int8_t* pt = mp + i * unit;
    const bool in_closure =
        Contains_MultiPolygon_Point_Impl<double, EdgeBehavior::kIncludePointOnEdge>(
            mpoly,
            mpoly_size,
            mpoly_ring_sizes,
            mpoly_num_rings,
            mpoly_poly_sizes,
            mpoly_num_polys,
            mpoly_bounds,
            mpoly_bounds_size,
            pt,
            point_bytes,
            ic1,
            isr1,
            ic2,
            isr2,
            osr);
    if (!in_closure) {
      return false;
    }
    if (!any_interior) {
      any_interior =
          Contains_MultiPolygon_Point_Impl<double, EdgeBehavior::kExcludePointOnEdge>(
              mpoly,
              mpoly_size,
              mpoly_ring_sizes,
              mpoly_num_rings,
              mpoly_poly_sizes,
              mpoly_num_polys,
              mpoly_bounds,
              mpoly_bounds_size,
              pt,
              point_bytes,
              ic1,
              isr1,
              ic2,
              isr2,
              osr);
    }
  }
  return any_interior;
}

#endif  // #ifndef __CUDACC__
