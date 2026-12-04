/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "QueryEngine/S2Covering.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>

// Order matters: heavydbTypes.h supplies RUNTIME_EXPORT/DEVICE/inline_null
// plumbing that ExtensionFunctionsS2.hpp relies on when host-compiled.
// Including the header (not duplicating the math) keeps host-side cell ids
// produced by the identical code path the kernels run. ExtensionsIR.cpp also
// host-compiles the public EXTENSION_* symbols, so neutralize the linkage on
// this include — static inline copies stay private to this TU.
#include "QueryEngine/heavydbTypes.h"
#undef EXTENSION_NOINLINE
#define EXTENSION_NOINLINE static inline __attribute__((unused))
#undef EXTENSION_INLINE
#define EXTENSION_INLINE static inline __attribute__((unused))
// Anonymous namespace gives every symbol here internal linkage — the
// s2_detail:: helpers carry no `inline` keyword under ALWAYS_INLINE, so
// without this they collide with ExtensionsIR.cpp's host copies at link time.
namespace {
#include "QueryEngine/ExtensionFunctionsS2.hpp"
}  // namespace

namespace heavydb {
namespace {

// Rough S2 cell edge in degrees at a level; level-0 faces span ~64 deg and
// each level approximately halves the edge. Only used to pick a level — the
// real extent is measured off a decoded cell afterward.
double approx_cell_deg(const int32_t level) {
  return 65.0 / static_cast<double>(1LL << level);
}

struct Rect {
  double xmin, xmax, ymin, ymax;
};

bool rects_overlap(const Rect& a, const Rect& b) {
  return a.xmin <= b.xmax && b.xmin <= a.xmax && a.ymin <= b.ymax &&
         b.ymin <= a.ymax;
}

// Even-odd parity over exterior + hole rings: a point inside a hole toggles
// back out, which is exactly the polygon-interior semantics the predicate
// kernels implement. Only invoked when the caller has already proven no
// polygon vertex lies inside the rect and no edge bbox overlaps it, so the
// test point cannot sit near a boundary — a plain ray cast is airtight here.
bool point_in_rings(const double px,
                    const double py,
                    const std::vector<double>& coords,
                    const std::vector<int32_t>& ring_sizes) {
  int64_t off = 0;
  bool inside = false;
  for (size_t r = 0; r < ring_sizes.size(); ++r) {
    const int32_t n = ring_sizes[r];
    int crossings = 0;
    for (int32_t v = 0; v < n; ++v) {
      const double x1 = coords[2 * (off + v)];
      const double y1 = coords[2 * (off + v) + 1];
      const double x2 = coords[2 * (off + (v + 1) % n)];
      const double y2 = coords[2 * (off + (v + 1) % n) + 1];
      if ((y1 > py) != (y2 > py)) {
        const double xi = x1 + (py - y1) * (x2 - x1) / (y2 - y1);
        if (xi > px) {
          ++crossings;
        }
      }
    }
    if (crossings & 1) {
      inside = !inside;
    }
    off += n;
  }
  return inside;
}

}  // namespace

bool s2_covering_build(const std::vector<double>& coords,
                       const std::vector<int32_t>& ring_sizes,
                       const int32_t max_cells,
                       S2Covering& out) {
  if (coords.empty() || ring_sizes.empty() || max_cells <= 0) {
    return false;
  }
  int64_t verts = 0;
  for (const auto n : ring_sizes) {
    if (n <= 0) {
      return false;
    }
    verts += n;
  }
  if (verts * 2 != static_cast<int64_t>(coords.size())) {
    return false;
  }

  Rect pb{std::numeric_limits<double>::max(),
          std::numeric_limits<double>::lowest(),
          std::numeric_limits<double>::max(),
          std::numeric_limits<double>::lowest()};
  for (size_t i = 0; i < coords.size(); i += 2) {
    pb.xmin = std::min(pb.xmin, coords[i]);
    pb.xmax = std::max(pb.xmax, coords[i]);
    pb.ymin = std::min(pb.ymin, coords[i + 1]);
    pb.ymax = std::max(pb.ymax, coords[i + 1]);
  }
  // Bail on empty/degenerate or antimeridian-crossing literals: the normal
  // predicate path already handles them, and a covering only exists when the
  // bbox is a well-formed lon/lat rect.
  if (!std::isfinite(pb.xmin) || pb.xmin > pb.xmax || pb.ymin > pb.ymax ||
      pb.ymin < -90.0 || pb.ymax > 90.0) {
    return false;
  }
  const double span_x = pb.xmax - pb.xmin;
  const double span_y = pb.ymax - pb.ymin;

  // Finest level whose estimated cell count stays within budget. Cells
  // subdivide ~4x per level; the 0.5 factor absorbs the estimate error.
  int32_t level = 0;
  for (; level < 24; ++level) {
    const double cd = approx_cell_deg(level);
    const double est =
        (span_x / cd + 1.0) * (span_y / cd + 1.0);
    if (est > static_cast<double>(max_cells) * 0.5) {
      break;
    }
  }
  --level;
  if (level < 0) {
    level = 0;
  }

  // Measure the true lon/lat extent of one cell at the polygon centroid —
  // S2 cells shrink toward the poles, so the constant above is only a guess.
  const double clon = s2_detail::s2_normalize_lon(0.5 * (pb.xmin + pb.xmax));
  const double clat = std::max(-89.9, std::min(89.9, 0.5 * (pb.ymin + pb.ymax)));
  const int64_t center_cell = S2_LonLatToCell(clon, clat, level);
  if (center_cell == inline_null_value<int64_t>()) {
    return false;
  }
  const double cw = s2_detail::s2_cell_bound_impl(center_cell, 1) -
                    s2_detail::s2_cell_bound_impl(center_cell, 0);
  const double ch = s2_detail::s2_cell_bound_impl(center_cell, 3) -
                    s2_detail::s2_cell_bound_impl(center_cell, 2);
  if (!(cw > 0.0) || !(ch > 0.0)) {
    return false;
  }
  const double extent = std::max(cw, ch);
  const double step = extent * 0.4;
  const double pad = extent * 1.5;  // find every cell touching the true bbox

  std::set<int64_t> cells;
  const double gx0 = std::max(-180.0, pb.xmin - pad);
  const double gx1 = std::min(180.0, pb.xmax + pad);
  const double gy0 = std::max(-90.0, pb.ymin - pad);
  const double gy1 = std::min(90.0, pb.ymax + pad);
  const int64_t nx = static_cast<int64_t>(std::ceil((gx1 - gx0) / step)) + 1;
  const int64_t ny = static_cast<int64_t>(std::ceil((gy1 - gy0) / step)) + 1;
  if (nx * ny > 200000) {
    return false;  // absurd grid — let the normal path handle it
  }
  for (int64_t i = 0; i < nx; ++i) {
    const double lon = std::min(gx1, gx0 + step * static_cast<double>(i));
    for (int64_t j = 0; j < ny; ++j) {
      const double lat = std::min(gy1, gy0 + step * static_cast<double>(j));
      const int64_t cell = S2_LonLatToCell(lon, lat, level);
      if (cell != inline_null_value<int64_t>()) {
        cells.insert(cell);
      }
    }
  }
  if (cells.empty() || static_cast<int64_t>(cells.size()) > max_cells * 4) {
    return false;
  }

  // Safety margin around each cell's lon/lat corner-rect. Cell edges are
  // great-circle arcs that can bulge slightly outside the corner box; the
  // pad keeps the boundary-contact tests conservative (over-report maybe,
  // never a wrong inside/outside verdict).
  const double margin = extent * 1e-3 + 1e-9;

  for (const int64_t cell : cells) {
    Rect cb{s2_detail::s2_cell_bound_impl(cell, 0) - margin,
            s2_detail::s2_cell_bound_impl(cell, 1) + margin,
            s2_detail::s2_cell_bound_impl(cell, 2) - margin,
            s2_detail::s2_cell_bound_impl(cell, 3) + margin};
    // A corner-rect spanning the full longitude range (antimeridian cell)
    // can overlap almost anything — treat as maybe rather than reasoning
    // about wrapped intervals.
    if (cb.xmax - cb.xmin >= 359.0) {
      out.maybe_ids.push_back(cell);
      continue;
    }
    if (!rects_overlap(cb, pb)) {
      continue;  // cell does not touch the polygon bbox — disjoint
    }

    bool boundary_contact = false;
    int64_t off = 0;
    for (size_t r = 0; r < ring_sizes.size() && !boundary_contact; ++r) {
      const int32_t n = ring_sizes[r];
      for (int32_t v = 0; v < n; ++v) {
        const int64_t a = off + v;
        const int64_t b = off + (v + 1) % n;
        const double x1 = coords[2 * a], y1 = coords[2 * a + 1];
        const double x2 = coords[2 * b], y2 = coords[2 * b + 1];
        if (x1 >= cb.xmin && x1 <= cb.xmax && y1 >= cb.ymin && y1 <= cb.ymax) {
          boundary_contact = true;  // polygon vertex inside the cell rect
          break;
        }
        const Rect sb{std::min(x1, x2), std::max(x1, x2), std::min(y1, y2),
                      std::max(y1, y2)};
        if (rects_overlap(sb, cb)) {
          boundary_contact = true;  // edge bbox overlaps — cannot prove clear
          break;
        }
      }
      off += n;
    }

    if (boundary_contact) {
      out.maybe_ids.push_back(cell);
      continue;
    }
    // Boundary-free cell: the whole cell shares one parity with corner 0.
    // Corner 0 of the true (curved) boundary is a point inside the rect.
    double xy[8];
    const uint64_t ucell = static_cast<uint64_t>(cell);
    const int32_t clevel = s2_detail::s2_cell_level_bits(ucell);
    s2_detail::s2_cell_boundary_deg(ucell, clevel, xy);
    if (point_in_rings(xy[0], xy[1], coords, ring_sizes)) {
      out.inside_ids.push_back(cell);
    }
    // Outside corner + no boundary contact: cell fully disjoint — omit.
  }

  if (out.inside_ids.empty() && out.maybe_ids.empty()) {
    return false;
  }
  out.level = level;
  return true;
}

}  // namespace heavydb
