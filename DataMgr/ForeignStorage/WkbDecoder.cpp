/*
 * Copyright 2026 HEAVY.AI, Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "DataMgr/ForeignStorage/WkbDecoder.h"

#include <cstring>
#include <functional>

namespace foreign_storage {

namespace {

// Reader — cursor over the blob with per-geometry endianness. WKB
// multi-geometries nest full endian+type headers, so byte order can
// theoretically vary within one blob; the flag is read fresh at every
// geometry header rather than hoisted.
struct Reader {
  const uint8_t* cur;
  const uint8_t* end;

  void need(size_t n, const char* what) const {
    if (static_cast<size_t>(end - cur) < n) {
      throw WkbError(std::string("truncated WKB reading ") + what);
    }
  }

  uint8_t byte(const char* what) {
    need(1, what);
    return *cur++;
  }

  uint32_t u32(bool little, const char* what) {
    need(4, what);
    uint32_t v;
    if (little) {
      v = static_cast<uint32_t>(cur[0]) | (static_cast<uint32_t>(cur[1]) << 8) |
          (static_cast<uint32_t>(cur[2]) << 16) | (static_cast<uint32_t>(cur[3]) << 24);
    } else {
      v = (static_cast<uint32_t>(cur[0]) << 24) | (static_cast<uint32_t>(cur[1]) << 16) |
          (static_cast<uint32_t>(cur[2]) << 8) | static_cast<uint32_t>(cur[3]);
    }
    cur += 4;
    return v;
  }

  double f64(bool little, const char* what) {
    need(8, what);
    double v;
    if (little) {
      std::memcpy(&v, cur, 8);  // x86/arm64 are little-endian: plain load
    } else {
      uint8_t rev[8];
      for (int i = 0; i < 8; ++i) {
        rev[i] = cur[7 - i];
      }
      std::memcpy(&v, rev, 8);
    }
    cur += 8;
    return v;
  }
};

struct Frame {
  int base_type;
  int dims;
  bool little;
};

// typeword — split the ISO type word into base type + ordinate count.
// 1-7 plain; +1000 Z, +2000 M, +3000 ZM. EWKB high bits are rejected
// deliberately: silently mishandling them is worse than failing loud.
Frame typeword(uint32_t tw) {
  if (tw & 0x80000000u || tw & 0x40000000u || tw & 0x20000000u) {
    throw WkbError("EWKB (PostGIS) type flags are not supported — ISO WKB only");
  }
  Frame f{0, 2, true};
  const uint32_t dimslot = tw / 1000;
  f.base_type = static_cast<int>(tw % 1000);
  if (f.base_type < 1 || f.base_type > 7) {
    throw WkbError("unknown WKB type " + std::to_string(tw));
  }
  if (dimslot == 1 || dimslot == 2) {
    f.dims = 3;
  } else if (dimslot == 3) {
    f.dims = 4;
  } else if (dimslot != 0) {
    throw WkbError("malformed WKB type word " + std::to_string(tw));
  }
  return f;
}

}  // namespace

void decodeWkb(const uint8_t* data,
               size_t len,
               WkbDecodeResult& result,
               std::vector<double>& coords,
               std::vector<int32_t>& ring_sizes,
               std::vector<int32_t>& poly_ring_counts) {
  Reader r{data, data + len};

  double xmin = 0, ymin = 0, xmax = 0, ymax = 0;
  bool any = false;

  // Iterative with an explicit work stack — multipolygons nest two
  // levels (multi → polygon → rings) and recursion depth is bounded
  // anyway, but a flat loop keeps the hot path branch-simple. The
  // stack holds pending geometry headers to process.
  struct Pending {
    uint32_t kind;  // 0: geometry header follows; 1: polygon member of multi
  };
  // We process geometry-by-geometry; nesting handled by counts.

  // Decode one geometry header and dispatch. Handles nesting of
  // multi-geometries inline — recursion depth equals nesting depth,
  // which WKB bounds at 2 for the types heavydb can store.
  struct Ctx {
    Reader* r;
    std::vector<double>* coords;
    std::vector<int32_t>* ring_sizes;
    std::vector<int32_t>* poly_ring_counts;
    double* xmin; double* ymin; double* xmax; double* ymax;
    bool* any;
    int dims = 0;
  } ctx{&r, &coords, &ring_sizes, &poly_ring_counts,
        &xmin, &ymin, &xmax, &ymax, &any, 0};

  // point run — the hot path: copy count*stride doubles, folding xy
  // bounds in the same pass. LE fast path coalesces consecutive reads.
  auto fold_bounds = [&](double x, double y) {
    if (!*ctx.any) {
      *ctx.xmin = *ctx.xmax = x;
      *ctx.ymin = *ctx.ymax = y;
      *ctx.any = true;
    } else {
      if (x < *ctx.xmin) *ctx.xmin = x;
      if (x > *ctx.xmax) *ctx.xmax = x;
      if (y < *ctx.ymin) *ctx.ymin = y;
      if (y > *ctx.ymax) *ctx.ymax = y;
    }
  };

  auto points = [&](uint32_t count, bool little, int dims) {
    if (count == 0) {
      return;
    }
    if (little) {
      // LE fast path — one bounds-checked bulk copy, then a strided
      // bounds pass over the appended memory. This is the hot loop of
      // the whole decoder: memcpy + minmax, memory-bandwidth speed.
      const size_t total = static_cast<size_t>(count) * dims;
      ctx.r->need(total * 8, "point run");
      const size_t base = ctx.coords->size();
      ctx.coords->resize(base + total);
      std::memcpy(ctx.coords->data() + base, ctx.r->cur, total * 8);
      ctx.r->cur += total * 8;
      const double* c = ctx.coords->data() + base;
      for (size_t k = 0; k < total; k += dims) {
        fold_bounds(c[k], c[k + 1]);
      }
      return;
    }
    // BE path — per-ordinate byte swap; correct, slower, rare in practice.
    for (uint32_t j = 0; j < count; ++j) {
      const double x = ctx.r->f64(false, "point x");
      const double y = ctx.r->f64(false, "point y");
      ctx.coords->push_back(x);
      ctx.coords->push_back(y);
      for (int d = 2; d < dims; ++d) {
        ctx.coords->push_back(ctx.r->f64(false, "point zm"));
      }
      fold_bounds(x, y);
    }
  };

  // geometry — one header + body, recursing into multi members.
  // Recursive depth ≤ 2 for storable types; collections throw.
  int top_type = 0;
  std::function<void(bool top)> geometry = [&](bool top) {
    const uint8_t order = ctx.r->byte("endianness");
    if (order > 1) {
      throw WkbError("invalid endianness byte " + std::to_string(order));
    }
    const bool little = order == 1;
    const Frame f = typeword(ctx.r->u32(little, "type word"));
    if (ctx.dims == 0) {
      ctx.dims = f.dims;
    } else if (f.dims != ctx.dims) {
      throw WkbError("mixed dimensionality within one geometry");
    }
    if (top) {
      top_type = f.base_type;
    }
    switch (f.base_type) {
      case 1:  // Point
        points(1, little, f.dims);
        break;
      case 2: {  // LineString
        const uint32_t n = ctx.r->u32(little, "linestring count");
        points(n, little, f.dims);
        // zero-point parts record nothing — empty geometries decode
        // uniformly empty regardless of type (matches polygon behavior
        // and heavydb's empty-is-empty storage semantics)
        if (n > 0) {
          ctx.ring_sizes->push_back(static_cast<int32_t>(n));
        }
        break;
      }
      case 3: {  // Polygon
        const uint32_t nrings = ctx.r->u32(little, "polygon ring count");
        for (uint32_t ring = 0; ring < nrings; ++ring) {
          const uint32_t n = ctx.r->u32(little, "ring point count");
          points(n, little, f.dims);
          ctx.ring_sizes->push_back(static_cast<int32_t>(n));
        }
        break;
      }
      case 4: {  // MultiPoint — members are full point geometries
        const uint32_t n = ctx.r->u32(little, "multipoint count");
        for (uint32_t i = 0; i < n; ++i) {
          geometry(false);
        }
        break;
      }
      case 5: {  // MultiLineString
        const uint32_t n = ctx.r->u32(little, "multilinestring count");
        for (uint32_t i = 0; i < n; ++i) {
          geometry(false);
        }
        break;
      }
      case 6: {  // MultiPolygon
        const uint32_t n = ctx.r->u32(little, "multipolygon count");
        for (uint32_t i = 0; i < n; ++i) {
          const size_t rings_before = ctx.ring_sizes->size();
          geometry(false);
          ctx.poly_ring_counts->push_back(
              static_cast<int32_t>(ctx.ring_sizes->size() - rings_before));
        }
        break;
      }
      case 7:
        throw WkbError(
            "GeometryCollection is unsupported — no heavydb column type stores one");
      default:
        throw WkbError("unreachable WKB type");
    }
    (void)top;
  };

  geometry(true);

  result.base_type = top_type;
  result.dims = ctx.dims;
  result.empty = !any;
  if (any) {
    result.bounds[0] = xmin;
    result.bounds[1] = ymin;
    result.bounds[2] = xmax;
    result.bounds[3] = ymax;
    result.has_bounds = true;
  }
}

}  // namespace foreign_storage
