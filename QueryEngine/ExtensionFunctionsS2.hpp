/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Device-compatible S2 cell indexing functions.
 *
 * Cell ids are manipulated internally as unsigned 64-bit bit patterns and
 * returned as signed BIGINTs by bit reinterpretation. SQL callers should not
 * interpret the signed value numerically; equality, grouping, and parent bit
 * operations are stable under this representation.
 */

namespace s2_detail {

DEVICE ALWAYS_INLINE double s2_deg_to_rad(const double deg) {
  return deg * 0.017453292519943295769236907684886;
}

DEVICE ALWAYS_INLINE double s2_uv_to_st_quadratic(const double u) {
  if (u >= 0.0) {
    return 0.5 * sqrt(1.0 + 3.0 * u);
  }
  return 1.0 - 0.5 * sqrt(1.0 - 3.0 * u);
}

DEVICE ALWAYS_INLINE uint32_t s2_st_to_ij(const double s) {
  constexpr uint32_t max_size = 1U << 30;
  const double x = floor(static_cast<double>(max_size) * s);
  if (x < 0.0) {
    return 0;
  }
  if (x > static_cast<double>(max_size - 1)) {
    return max_size - 1;
  }
  return static_cast<uint32_t>(x);
}

DEVICE ALWAYS_INLINE void s2_valid_face_xyz_to_uv(const uint32_t face,
                                                  const double x,
                                                  const double y,
                                                  const double z,
                                                  double& u,
                                                  double& v) {
  switch (face) {
    case 0:
      u = y / x;
      v = z / x;
      break;
    case 1:
      u = -x / y;
      v = z / y;
      break;
    case 2:
      u = -x / z;
      v = -y / z;
      break;
    case 3:
      u = z / x;
      v = y / x;
      break;
    case 4:
      u = z / y;
      v = -x / y;
      break;
    default:
      u = -y / z;
      v = -x / z;
      break;
  }
}

// One-bit Hilbert lookup table generated from the S2 POS_TO_IJ recurrence.
// Index layout: orientation bits + (i_bit << 3) + (j_bit << 2).
// Values are (pos_bits << 2) + next_orientation.
DEVICE ALWAYS_INLINE uint32_t s2_lookup_pos_1bit(const uint32_t idx) {
  switch (idx & 15U) {
    case 0: return 1;
    case 1: return 0;
    case 2: return 10;
    case 3: return 11;
    case 4: return 4;
    case 5: return 14;
    case 6: return 13;
    case 7: return 7;
    case 8: return 15;
    case 9: return 5;
    case 10: return 6;
    case 11: return 12;
    case 12: return 8;
    case 13: return 9;
    case 14: return 3;
    default: return 2;
  }
}

DEVICE ALWAYS_INLINE uint64_t s2_from_face_ij(const uint32_t face,
                                              const uint32_t i,
                                              const uint32_t j) {
  constexpr uint32_t swap_mask = 0x01U;
  constexpr uint32_t invert_mask = 0x02U;
  uint64_t n = static_cast<uint64_t>(face) << 60;
  uint32_t bits = face & swap_mask;
  for (int32_t k = 29; k >= 0; --k) {
    const uint32_t idx = bits + (((i >> k) & 1U) << 3) + (((j >> k) & 1U) << 2);
    bits = s2_lookup_pos_1bit(idx);
    n |= static_cast<uint64_t>(bits >> 2) << (k * 2);
    bits &= (swap_mask | invert_mask);
  }
  return n * 2U + 1U;
}

DEVICE ALWAYS_INLINE uint64_t s2_parent_bits(const uint64_t cell, const int32_t level) {
  const uint64_t new_lsb = 1ULL << (2 * (30 - level));
  return (cell & (0ULL - new_lsb)) | new_lsb;
}

DEVICE ALWAYS_INLINE bool s2_is_valid_bits(const uint64_t cell) {
  const uint32_t face = static_cast<uint32_t>(cell >> 61);
  const uint64_t lsb = cell & (0ULL - cell);
  return face < 6 && (lsb & 0x1555555555555555ULL) != 0;
}

DEVICE ALWAYS_INLINE double s2_normalize_lon(const double lon) {
  double result = fmod(lon, 360.0);
  if (result > 180.0) {
    result -= 360.0;
  } else if (result < -180.0) {
    result += 360.0;
  }
  return result;
}


// inverse direction: cell id -> boundary corner lon/lats. Ported from
// DGGSRuntime.cpp (constructor implementation) so scalar bounds UDFs can
// share the exact decode — bit-exact agreement with the polygon constructor
// is required, since bbox filters must agree with rendered geometry.
DEVICE ALWAYS_INLINE uint32_t s2_lookup_ij_1bit_inverse(const uint32_t idx) {
  switch (idx & 15U) {
    case 0: return 1;
    case 1: return 4;
    case 2: return 12;
    case 3: return 11;
    case 4: return 0;
    case 5: return 9;
    case 6: return 13;
    case 7: return 6;
    case 8: return 15;
    case 9: return 10;
    case 10: return 2;
    case 11: return 5;
    case 12: return 14;
    case 13: return 7;
    case 14: return 3;
    default: return 8;
  }
}

DEVICE ALWAYS_INLINE int32_t s2_cell_level_bits(const uint64_t cell) {
  const uint64_t lsb = cell & (0ULL - cell);
  int32_t trailing = 0;
  uint64_t x = lsb;
  while ((x & 1ULL) == 0ULL) {
    ++trailing;
    x >>= 1;
  }
  return 30 - trailing / 2;
}

DEVICE ALWAYS_INLINE void s2_decode_ij(const uint64_t cell,
                                       const int32_t level,
                                       uint32_t& face_out,
                                       uint32_t& i_out,
                                       uint32_t& j_out) {
  const uint32_t face = static_cast<uint32_t>(cell >> 61);
  uint32_t bits = face & 0x01U;
  uint32_t i = 0;
  uint32_t j = 0;
  for (int32_t l = 1; l <= level; ++l) {
    const int32_t k = 30 - l;
    const uint32_t pair = static_cast<uint32_t>((cell >> (k * 2 + 1)) & 3U);
    const uint32_t entry = s2_lookup_ij_1bit_inverse((bits << 2) + pair);
    i |= ((entry >> 3) & 1U) << k;
    j |= ((entry >> 2) & 1U) << k;
    bits = entry & 3U;
  }
  face_out = face;
  i_out = i;
  j_out = j;
}

DEVICE ALWAYS_INLINE double s2_st_to_uv_quadratic(const double s) {
  if (s >= 0.5) {
    return (4.0 * s * s - 1.0) / 3.0;
  }
  const double t = 1.0 - s;
  return (1.0 - 4.0 * t * t) / 3.0;
}

DEVICE ALWAYS_INLINE void s2_face_uv_to_xyz(const uint32_t face,
                                            const double u,
                                            const double v,
                                            double& x,
                                            double& y,
                                            double& z) {
  switch (face) {
    case 0: x = 1.0; y = u; z = v; break;
    case 1: x = -u; y = 1.0; z = v; break;
    case 2: x = -u; y = -v; z = 1.0; break;
    case 3: x = -1.0; y = -v; z = -u; break;
    case 4: x = v; y = -1.0; z = -u; break;
    default: x = v; y = u; z = -1.0; break;
  }
}

// writes 4 corners as interleaved lon/lat degrees (8 doubles) — identical
// math to the constructor's s2rt_cell_boundary.
DEVICE ALWAYS_INLINE void s2_cell_boundary_deg(const uint64_t cell,
                                               const int32_t level,
                                               double* xy8) {
  uint32_t face = 0;
  uint32_t i0 = 0;
  uint32_t j0 = 0;
  s2_decode_ij(cell, level, face, i0, j0);
  const uint32_t size = 1U << (30 - level);
  constexpr double inv_max = 1.0 / static_cast<double>(1U << 30);
  constexpr double rad_to_deg = 57.2957795130823208767981548141;
  for (int32_t c = 0; c < 4; ++c) {
    const uint32_t ii = i0 + ((c == 1 || c == 2) ? size : 0U);
    const uint32_t jj = j0 + ((c >= 2) ? size : 0U);
    const double u = s2_st_to_uv_quadratic(static_cast<double>(ii) * inv_max);
    const double v = s2_st_to_uv_quadratic(static_cast<double>(jj) * inv_max);
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    s2_face_uv_to_xyz(face, u, v, x, y, z);
    const double n = sqrt(x * x + y * y + z * z);
    x /= n;
    y /= n;
    z /= n;
    xy8[c * 2] = atan2(y, x) * rad_to_deg;
    xy8[c * 2 + 1] = atan2(z, sqrt(x * x + y * y)) * rad_to_deg;
  }
}

// NOTE lon semantics: antimeridian-aware min/max over corner longitudes.
// Corners arrive in boundary order; lon is unwrapped along the walk. If the
// unwrapped span is materially smaller than the naive span the cell crosses
// +-180 and no single normalized-lon interval represents it correctly for
// overlap filtering — fall back to the conservative full width [-180, 180]
// (never a false negative). Non-crossing cells keep bit-identical naive
// bounds.
DEVICE ALWAYS_INLINE double s2_cell_bound_impl(const int64_t cell_in,
                                               const int32_t which) {
  const uint64_t cell = static_cast<uint64_t>(cell_in);
  if (!s2_is_valid_bits(cell)) {
    return inline_null_value<double>();
  }
  const int32_t level = s2_cell_level_bits(cell);
  double xy[8];
  s2_cell_boundary_deg(cell, level, xy);
  double mn_x = xy[0], mx_x = xy[0], mn_y = xy[1], mx_y = xy[1];
  double ulast = xy[0], umin = xy[0], umax = xy[0];
  for (int32_t c = 1; c < 4; ++c) {
    const double lo = xy[c * 2];
    const double la = xy[c * 2 + 1];
    if (lo < mn_x) mn_x = lo;
    if (lo > mx_x) mx_x = lo;
    if (la < mn_y) mn_y = la;
    if (la > mx_y) mx_y = la;
    double delta = lo - ulast;
    while (delta >= 180.0) delta -= 360.0;
    while (delta < -180.0) delta += 360.0;
    const double ulon = ulast + delta;
    ulast = ulon;
    if (ulon < umin) umin = ulon;
    if (ulon > umax) umax = ulon;
  }
  if (umax - umin < (mx_x - mn_x) - 1e-9) {
    mn_x = -180.0;
    mx_x = 180.0;
  }
  switch (which) {
    case 0: return mn_x;
    case 1: return mx_x;
    case 2: return mn_y;
    default: return mx_y;
  }
}

}  // namespace s2_detail


EXTENSION_NOINLINE int64_t S2_LonLatToCell(double lon, double lat, int32_t level) {
  if (lon == inline_null_value<double>() || lat == inline_null_value<double>() ||
      level < 0 || level > 30 || lat < -90.0 || lat > 90.0 || !std::isfinite(lon) ||
      !std::isfinite(lat)) {
    return inline_null_value<int64_t>();
  }

  lon = s2_detail::s2_normalize_lon(lon);
  const double phi = s2_detail::s2_deg_to_rad(lat);
  const double theta = s2_detail::s2_deg_to_rad(lon);
  const double cosphi = cos(phi);
  const double x = cos(theta) * cosphi;
  const double y = sin(theta) * cosphi;
  const double z = sin(phi);

  const double ax = fabs(x);
  const double ay = fabs(y);
  const double az = fabs(z);
  uint32_t component = 0;
  if (ax > ay) {
    component = ax > az ? 0 : 2;
  } else {
    component = ay > az ? 1 : 2;
  }
  const double component_value = component == 0 ? x : (component == 1 ? y : z);
  const uint32_t face = component_value < 0.0 ? component + 3U : component;

  double u = 0.0;
  double v = 0.0;
  s2_detail::s2_valid_face_xyz_to_uv(face, x, y, z, u, v);
  const uint32_t i = s2_detail::s2_st_to_ij(s2_detail::s2_uv_to_st_quadratic(u));
  const uint32_t j = s2_detail::s2_st_to_ij(s2_detail::s2_uv_to_st_quadratic(v));
  const uint64_t leaf = s2_detail::s2_from_face_ij(face, i, j);
  const uint64_t parent = s2_detail::s2_parent_bits(leaf, level);
  return static_cast<int64_t>(parent);
}

EXTENSION_NOINLINE int64_t S2_CellToParent(int64_t cell_in, int32_t level) {
  if (level < 0 || level > 30) {
    return inline_null_value<int64_t>();
  }
  const uint64_t cell = static_cast<uint64_t>(cell_in);
  if (!s2_detail::s2_is_valid_bits(cell)) {
    return inline_null_value<int64_t>();
  }
  return static_cast<int64_t>(s2_detail::s2_parent_bits(cell, level));
}

EXTENSION_NOINLINE bool S2_IsValidCell(int64_t cell_in) {
  return s2_detail::s2_is_valid_bits(static_cast<uint64_t>(cell_in));
}

EXTENSION_NOINLINE int32_t S2_CellLevel(int64_t cell_in) {
  const uint64_t cell = static_cast<uint64_t>(cell_in);
  if (!s2_detail::s2_is_valid_bits(cell)) {
    return inline_null_value<int32_t>();
  }
  const uint64_t lsb = cell & (0ULL - cell);
  int32_t trailing_zeroes = 0;
  uint64_t x = lsb;
  while ((x & 1ULL) == 0ULL) {
    ++trailing_zeroes;
    x >>= 1;
  }
  return 30 - trailing_zeroes / 2;
}

// S2_CellXMin/XMax/YMin/YMax(BIGINT cell) -> DOUBLE
// Constructor-fused cell bounds: identical output to ST_XMin/... over the
// boundary polygon, without materializing geometry. Foundation for both
// view-level bounds columns and (later) translator fusion.
EXTENSION_NOINLINE double S2_CellXMin(int64_t cell) {
  return s2_detail::s2_cell_bound_impl(cell, 0);
}

EXTENSION_NOINLINE double S2_CellXMax(int64_t cell) {
  return s2_detail::s2_cell_bound_impl(cell, 1);
}

EXTENSION_NOINLINE double S2_CellYMin(int64_t cell) {
  return s2_detail::s2_cell_bound_impl(cell, 2);
}

EXTENSION_NOINLINE double S2_CellYMax(int64_t cell) {
  return s2_detail::s2_cell_bound_impl(cell, 3);
}
