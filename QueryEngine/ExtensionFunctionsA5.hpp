/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Device-compatible A5 cell indexing functions.
 *
 * Cell ids are raw unsigned 64-bit A5 bit patterns returned as signed BIGINTs
 * by bit reinterpretation. SQL callers must not interpret the signed value
 * numerically; equality, grouping, and parent operations are stable under
 * this representation.
 */

#include "A5Device.hpp"
#include "A5BoundaryDevice.hpp"

EXTENSION_NOINLINE int64_t A5_LonLatToCell(double lon, double lat, int32_t resolution) {
  if (lon == inline_null_value<double>() || lat == inline_null_value<double>() ||
      resolution < 0 || resolution > 30 || lat < -90.0 || lat > 90.0 ||
      !std::isfinite(lon) || !std::isfinite(lat)) {
    return inline_null_value<int64_t>();
  }
  const uint64_t cell = a5dev::a5_lonlat_to_cell(lon, lat, resolution);
  if (cell == a5dev::A5_INVALID_CELL) {
    return inline_null_value<int64_t>();
  }
  return a5dev::a5_cell_bits_as_i64(cell);
}

EXTENSION_NOINLINE int64_t A5_CellToParent(int64_t cell_in, int32_t resolution) {
  if (cell_in == inline_null_value<int64_t>() || resolution < 0 || resolution > 30) {
    return inline_null_value<int64_t>();
  }
  const uint64_t cell = a5dev::a5_i64_as_cell_bits(cell_in);
  const int cell_res = a5dev::a5_get_resolution(cell);
  if (resolution > cell_res) {
    return inline_null_value<int64_t>();
  }
  const uint64_t parent = a5dev::a5_cell_to_parent(cell, resolution);
  if (parent == a5dev::A5_INVALID_CELL) {
    return inline_null_value<int64_t>();
  }
  return a5dev::a5_cell_bits_as_i64(parent);
}

EXTENSION_NOINLINE int32_t A5_CellResolution(int64_t cell_in) {
  if (cell_in == inline_null_value<int64_t>()) {
    return inline_null_value<int32_t>();
  }
  return a5dev::a5_get_resolution(a5dev::a5_i64_as_cell_bits(cell_in));
}

// A5 cell bounds via the constructor's own boundary routine — bit-exact
// agreement with the rendered polygon by construction.
// which: 0=xmin 1=xmax 2=ymin 3=ymax. Antimeridian-aware: vertices arrive in
// ring order, lon is unwrapped along the walk; when the unwrapped span is
// materially smaller than the naive span the cell crosses +-180 and the
// conservative full width [-180, 180] is emitted (never a false negative in
// overlap filtering). Non-crossing cells keep bit-identical naive bounds.
DEVICE ALWAYS_INLINE double a5_cell_bound_impl(int64_t cell_in, int32_t which) {
  double xy[12];
  const int n = a5bd::a5_cell_boundary_options(
      static_cast<uint64_t>(cell_in), xy, 6, /*closed_ring=*/false, /*segments=*/1);
  if (n < 3) {
    return inline_null_value<double>();
  }
  for (int32_t c = 0; c < n; ++c) {
    double lon = xy[c * 2];
    while (lon >= 180.0) lon -= 360.0;
    while (lon < -180.0) lon += 360.0;
    xy[c * 2] = lon;
  }
  double mn_x = xy[0], mx_x = xy[0], mn_y = xy[1], mx_y = xy[1];
  double ulast = xy[0], umin = xy[0], umax = xy[0];
  for (int32_t c = 1; c < n; ++c) {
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

EXTENSION_NOINLINE double A5_CellXMin(int64_t cell) {
  return a5_cell_bound_impl(cell, 0);
}

EXTENSION_NOINLINE double A5_CellXMax(int64_t cell) {
  return a5_cell_bound_impl(cell, 1);
}

EXTENSION_NOINLINE double A5_CellYMin(int64_t cell) {
  return a5_cell_bound_impl(cell, 2);
}

EXTENSION_NOINLINE double A5_CellYMax(int64_t cell) {
  return a5_cell_bound_impl(cell, 3);
}
