/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef __CUDACC__

#include "QueryEngine/DGGSRuntime.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

#include "Geospatial/Types.h"

#include "QueryEngine/A5BoundaryDevice.hpp"

namespace {

// inverse Hilbert lookup: index = state*4 + pos2, value = (i<<3)|(j<<2)|newstate
inline uint32_t s2rt_lookup_ij_1bit(const uint32_t idx) {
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

inline int32_t s2rt_cell_level(const uint64_t cell) {
  const uint64_t lsb = cell & (0ULL - cell);
  int32_t trailing = 0;
  uint64_t x = lsb;
  while ((x & 1ULL) == 0ULL) {
    ++trailing;
    x >>= 1;
  }
  return 30 - trailing / 2;
}

inline bool s2rt_is_valid(const uint64_t cell) {
  const uint32_t face = static_cast<uint32_t>(cell >> 61);
  if (face > 5) {
    return false;
  }
  const uint64_t lsb = cell & (0ULL - cell);
  return lsb != 0 && (lsb & 0x1555555555555555ULL) != 0;
}

inline void s2rt_decode_ij(const uint64_t cell,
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
    const uint32_t entry = s2rt_lookup_ij_1bit((bits << 2) + pair);
    i |= ((entry >> 3) & 1U) << k;
    j |= ((entry >> 2) & 1U) << k;
    bits = entry & 3U;
  }
  face_out = face;
  i_out = i;
  j_out = j;
}

inline double s2rt_st_to_uv(const double s) {
  if (s >= 0.5) {
    return (4.0 * s * s - 1.0) / 3.0;
  }
  const double t = 1.0 - s;
  return (1.0 - 4.0 * t * t) / 3.0;
}

inline void s2rt_face_uv_to_xyz(const uint32_t face,
                                const double u,
                                const double v,
                                double& x,
                                double& y,
                                double& z) {
  switch (face) {
    case 0:
      x = 1.0; y = u; z = v;
      break;
    case 1:
      x = -u; y = 1.0; z = v;
      break;
    case 2:
      x = -u; y = -v; z = 1.0;
      break;
    case 3:
      x = -1.0; y = -v; z = -u;
      break;
    case 4:
      x = v; y = -1.0; z = -u;
      break;
    default:
      x = v; y = u; z = -1.0;
      break;
  }
}

// writes 4 corners as interleaved lon/lat degrees (8 doubles)
inline void s2rt_cell_boundary(const uint64_t cell, const int32_t level, double* xy8) {
  uint32_t face = 0;
  uint32_t i0 = 0;
  uint32_t j0 = 0;
  s2rt_decode_ij(cell, level, face, i0, j0);
  const uint32_t size = 1U << (30 - level);
  constexpr double inv_max = 1.0 / static_cast<double>(1U << 30);
  constexpr double rad_to_deg = 57.2957795130823208767981548141;
  for (int32_t c = 0; c < 4; ++c) {
    const uint32_t ii = i0 + ((c == 1 || c == 2) ? size : 0U);
    const uint32_t jj = j0 + ((c >= 2) ? size : 0U);
    const double u = s2rt_st_to_uv(static_cast<double>(ii) * inv_max);
    const double v = s2rt_st_to_uv(static_cast<double>(jj) * inv_max);
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    s2rt_face_uv_to_xyz(face, u, v, x, y, z);
    const double n = sqrt(x * x + y * y + z * z);
    x /= n;
    y /= n;
    z /= n;
    xy8[c * 2] = atan2(y, x) * rad_to_deg;
    xy8[c * 2 + 1] = atan2(z, sqrt(x * x + y * y)) * rad_to_deg;
  }
}

}  // namespace

extern "C" RUNTIME_EXPORT bool S2_CellToBoundary_POLYGON(const int64_t cell_in,
                                                         int* result_type,
                                                         int8_t** result_coords,
                                                         int64_t* result_coords_size,
                                                         int32_t** result_ring_sizes,
                                                         int64_t* result_ring_sizes_size) {
  const uint64_t cell = static_cast<uint64_t>(cell_in);
  if (!s2rt_is_valid(cell)) {
    return false;
  }
  const int32_t level = s2rt_cell_level(cell);

  double xy[8];
  s2rt_cell_boundary(cell, level, xy);

  *result_type = static_cast<int>(kPOLYGON);

  const int64_t coords_size = sizeof(double) * 8;
  auto* coords_buf = malloc(coords_size);
  if (!coords_buf) {
    return false;
  }
  std::memcpy(coords_buf, xy, coords_size);
  *result_coords = reinterpret_cast<int8_t*>(coords_buf);
  *result_coords_size = coords_size;

  int32_t* ring_sizes_buf = reinterpret_cast<int32_t*>(malloc(sizeof(int32_t)));
  if (!ring_sizes_buf) {
    free(coords_buf);
    return false;
  }
  *ring_sizes_buf = 4;
  *result_ring_sizes = ring_sizes_buf;
  *result_ring_sizes_size = static_cast<int64_t>(1);

  return true;
}

extern "C" RUNTIME_EXPORT bool A5_CellToBoundary_POLYGON(const int64_t cell_in,
                                                         int* result_type,
                                                         int8_t** result_coords,
                                                         int64_t* result_coords_size,
                                                         int32_t** result_ring_sizes,
                                                         int64_t* result_ring_sizes_size) {
  // Geometric pentagon corners (segments=1, no duplicated closure vertex);
  // heavydb auto-closes polygon rings, matching the S2/H3 constructor behavior.
  double xy[12];
  const int n = a5bd::a5_cell_boundary_options(
      static_cast<uint64_t>(cell_in), xy, 6, /*closed_ring=*/false, /*segments=*/1);
  if (n < 3) {
    return false;
  }

  *result_type = static_cast<int>(kPOLYGON);

  const int64_t coords_size = sizeof(double) * 2 * n;
  auto* coords_buf = malloc(coords_size);
  if (!coords_buf) {
    return false;
  }
  std::memcpy(coords_buf, xy, coords_size);
  *result_coords = reinterpret_cast<int8_t*>(coords_buf);
  *result_coords_size = coords_size;

  int32_t* ring_sizes_buf = reinterpret_cast<int32_t*>(malloc(sizeof(int32_t)));
  if (!ring_sizes_buf) {
    free(coords_buf);
    return false;
  }
  *ring_sizes_buf = n;
  *result_ring_sizes = ring_sizes_buf;
  *result_ring_sizes_size = static_cast<int64_t>(1);

  return true;
}

#endif
