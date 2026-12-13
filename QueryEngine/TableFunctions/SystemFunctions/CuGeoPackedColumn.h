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

#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

// G2-B/G2-C seam API — the light, heavydbTypes-free packed-GeoArrow
// column contract. TableFunctionExecutionContext packs cursor geo
// columns once at the fetch seam; the TF side (CuGeoArrowColumn.h)
// adopts the blob zero-copy; Option C1 additionally lets cuGeo overlay
// TFs emit the blob as their output column so chained consumers never
// touch a flatbuffer. ResultSetIteration decodes packed rows for
// display/materialization. Kept separate because heavydbTypes.h defines
// a TF-side TableFunctionManager that collides with the QueryEngine one
// in executor TUs.
//
// Packed blob layout — a single contiguous buffer so it can ride the
// existing {int8_t* flatbuffer_, int64_t num_rows_} TF cursor ABI:
//   [0,8)   magic "CUGEOA01"
//   [8,16)  int64 allocated_size — bytes this blob occupies in its
//           container (seam blobs: the payload size; TF output columns:
//           the arena the executor strides over)
//   [16,20) int32 family (GeoArrowFamily)
//   [20,24) int32 depth
//   [24,32) int64 rows
//   [32,40) int64 coords_count (doubles)
//   [40,64) int64 offsets_count[3]
//   [64,72) int64 validity_bytes
//   [72,80) int64 empties_bytes
//   [80,..) payload: coords f64 | offsets int32 × depth | validity | empties
//                | counts int32 × (depth-1)        [CUGEOA02 only]
// Header is 80 bytes so coords land 8-aligned when the blob is 8-aligned.
// CUGEOA02 appends one counts section per offsets level l < depth-1:
// counts[l][g] = offsets[l][g+1] - offsets[l][g] (offs_n[l]-1 entries),
// laid out in ascending l after empties. Scalar geo codegen needs counts
// (ring_sizes/poly_rings element counts), not prefix-sum offsets — storing
// them at pack time keeps reads pointer-into-blob zero-copy. A01 blobs
// simply lack the trailing sections; adopters never read past empties.
class RowSetMemoryOwner;
class SQLTypeInfo;

namespace cugeo_tf_detail {

// TF input format — true when CUGEO_INPUT_FORMAT=wkb (bridge decodes WKB
// instead of GeoArrow; the seam must NOT pack in that mode).
inline bool input_format_is_wkb() {
  static const bool wkb = [] {
    const char* env = std::getenv("CUGEO_INPUT_FORMAT");
    return env != nullptr && std::string(env) == "wkb";
  }();
  return wkb;
}

// Gate for the seam-side pack: enabled by default, CUGEO_PACKED_COLUMNS=0
// forces flatbuffer delivery (differential A/B escape hatch).
inline bool geoarrow_packed_columns_enabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("CUGEO_PACKED_COLUMNS");
    return env == nullptr || std::string(env) != "0";
  }();
  return enabled;
}

// Gate for packed TF OUTPUT columns (Option C1): cuGeo overlay TFs write
// the packed blob straight into the output arena instead of flatbuffer
// items, so chained cuGeo consumers adopt zero-copy and the flatbuffer
// round-trip disappears. Off by default — only the GeoArrow bridge and
// the packed-aware row decoder read this format; scalar geo codegen
// paths still require flatbuffer intermediates.
inline bool geoarrow_packed_output_enabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("CUGEO_PACKED_OUTPUT");
    return env != nullptr && std::string(env) == "1";
  }();
  return enabled;
}

enum class GeoArrowFamily {
  Point,
  LineString,
  Polygon,
  MultiPoint,
  MultiLineString,
  MultiPolygon
};

// Host-side GeoArrow marshal — interleaved float64 xy pairs + int32 list
// offsets + top-level validity bitmap, the shape
// cugeo_geometry_cuda_geometry_import_arrow_device reads device-side.
// Two modes: owning (vectors filled by column_to_geoarrow's marshal) or
// borrowed (pointer views into a packed blob set by geoarrow_adopt). When
// coords_b is non-null the views win; readers must use the *_data()/
// *_size() accessors, never the vectors directly.
struct GeoArrowColumn {
  GeoArrowFamily family{GeoArrowFamily::Point};
  int depth{0};
  int64_t rows{0};
  std::vector<double> coords;
  std::vector<int32_t> level_offsets[3];
  std::vector<uint8_t> validity;
  // Same empty-row contract as WkbColumn: EMPTY geometries contribute no
  // elements, read as invalid, and produce NULL outputs.
  std::vector<uint8_t> empties;

  // Borrowed views into a packed blob.
  const double* coords_b{nullptr};
  int64_t coords_n{0};
  const int32_t* offs_b[3]{nullptr, nullptr, nullptr};
  int64_t offs_n[3]{0, 0, 0};
  const uint8_t* validity_b{nullptr};
  int64_t validity_n{0};
  const uint8_t* empties_b{nullptr};

  const double* coords_data() const { return coords_b ? coords_b : coords.data(); }
  size_t coords_size() const {
    return coords_b ? static_cast<size_t>(coords_n) : coords.size();
  }
  const int32_t* offsets_data(const int level) const {
    return offs_b[level] ? offs_b[level] : level_offsets[level].data();
  }
  size_t offsets_size(const int level) const {
    return offs_b[level] ? static_cast<size_t>(offs_n[level])
                         : level_offsets[level].size();
  }
  int32_t offsets_last(const int level) const {
    return offsets_data(level)[offsets_size(level) - 1];
  }
  const uint8_t* validity_data() const {
    return validity_b ? validity_b : validity.data();
  }
  size_t validity_size() const {
    return validity_b ? static_cast<size_t>(validity_n) : validity.size();
  }
  bool is_valid(const int64_t row) const {
    return (validity_data()[static_cast<size_t>(row) / 8] >> (row % 8)) & 1;
  }

  const uint8_t* empties_data() const {
    return empties_b ? empties_b : empties.data();
  }
  size_t empties_size() const {
    return empties_b ? static_cast<size_t>((rows + 7) / 8) : empties.size();
  }
  bool is_empty(const int64_t row) const {
    return (empties_data()[static_cast<size_t>(row) / 8] >> (row % 8)) & 1;
  }
};

// Packed-blob codec (layout documented at the top of this file).
inline constexpr char kGeoArrowPackedMagic[8] = {'C', 'U', 'G', 'E', 'O', 'A', '0', '1'};
inline constexpr char kGeoArrowPackedMagicV2[8] = {'C', 'U', 'G', 'E', 'O', 'A', '0', '2'};
inline constexpr size_t kGeoArrowPackedHeaderSize = 80;

inline bool geoarrow_is_packed(const int8_t* buf) {
  return buf != nullptr &&
         (std::memcmp(buf, kGeoArrowPackedMagic, sizeof(kGeoArrowPackedMagic)) == 0 ||
          std::memcmp(buf, kGeoArrowPackedMagicV2, sizeof(kGeoArrowPackedMagicV2)) == 0);
}

// True when the blob carries the trailing per-level counts sections
// (CUGEOA02) that scalar geo codegen reads directly.
inline bool geoarrow_packed_has_counts(const int8_t* buf) {
  return buf != nullptr &&
         std::memcmp(buf, kGeoArrowPackedMagicV2, sizeof(kGeoArrowPackedMagicV2)) == 0;
}

template <typename T>
inline void pack_scalar(int8_t*& dst, const T value) {
  std::memcpy(dst, &value, sizeof(T));
  dst += sizeof(T);
}

template <typename T>
inline T unpack_scalar(const int8_t*& src) {
  T value;
  std::memcpy(&value, src, sizeof(T));
  src += sizeof(T);
  return value;
}

inline size_t geoarrow_packed_size(const GeoArrowColumn& c) {
  size_t size = kGeoArrowPackedHeaderSize + c.coords_size() * sizeof(double) +
                c.validity_size() + c.empties_size();
  for (int level = 0; level < c.depth; ++level) {
    size += c.offsets_size(level) * sizeof(int32_t);
  }
  // CUGEOA02 trailing counts sections: offs_n[l]-1 int32 per level.
  for (int level = 0; level + 1 < c.depth; ++level) {
    size += (c.offsets_size(level) ? c.offsets_size(level) - 1 : 0) * sizeof(int32_t);
  }
  return size;
}

// Serialize a GeoArrowColumn (owning or borrowed) into dst
// (geoarrow_packed_size bytes of payload; allocated_size is the
// container footprint recorded in the header — callers packing into a
// fixed arena pass the arena size).
inline void geoarrow_pack(const GeoArrowColumn& c,
                          int8_t* dst,
                          const int64_t allocated_size) {
  std::memcpy(dst, kGeoArrowPackedMagicV2, sizeof(kGeoArrowPackedMagicV2));
  int8_t* p = dst + sizeof(kGeoArrowPackedMagic);
  pack_scalar(p, allocated_size);
  pack_scalar(p, static_cast<int32_t>(c.family));
  pack_scalar(p, static_cast<int32_t>(c.depth));
  pack_scalar(p, static_cast<int64_t>(c.rows));
  pack_scalar(p, static_cast<int64_t>(c.coords_size()));
  for (int level = 0; level < 3; ++level) {
    pack_scalar(p, static_cast<int64_t>(level < c.depth ? c.offsets_size(level) : 0));
  }
  pack_scalar(p, static_cast<int64_t>(c.validity_size()));
  pack_scalar(p, static_cast<int64_t>(c.empties_size()));
  std::memcpy(p, c.coords_data(), c.coords_size() * sizeof(double));
  p += c.coords_size() * sizeof(double);
  for (int level = 0; level < c.depth; ++level) {
    std::memcpy(p, c.offsets_data(level), c.offsets_size(level) * sizeof(int32_t));
    p += c.offsets_size(level) * sizeof(int32_t);
  }
  std::memcpy(p, c.validity_data(), c.validity_size());
  p += c.validity_size();
  std::memcpy(p, c.empties_data(), c.empties_size());
  p += c.empties_size();
  // CUGEOA02 trailing counts sections: diffs of each non-top offsets
  // level, so scalar geo codegen gets (ptr,size) reads with no unpack.
  for (int level = 0; level + 1 < c.depth; ++level) {
    const size_t n = c.offsets_size(level);
    const int32_t* offs = c.offsets_data(level);
    for (size_t g = 0; g + 1 < n; ++g) {
      const int32_t count = offs[g + 1] - offs[g];
      std::memcpy(p, &count, sizeof(count));
      p += sizeof(count);
    }
  }
}

// Borrow a packed blob — the returned column's views point INTO buf; buf
// must outlive the column.
inline GeoArrowColumn geoarrow_adopt(const int8_t* buf) {
  GeoArrowColumn c;
  const int8_t* p = buf + sizeof(kGeoArrowPackedMagic);
  p += sizeof(int64_t);  // allocated_size — container bookkeeping, not a view
  c.family = static_cast<GeoArrowFamily>(unpack_scalar<int32_t>(p));
  c.depth = static_cast<int>(unpack_scalar<int32_t>(p));
  c.rows = unpack_scalar<int64_t>(p);
  c.coords_n = unpack_scalar<int64_t>(p);
  for (int level = 0; level < 3; ++level) {
    c.offs_n[level] = unpack_scalar<int64_t>(p);
  }
  c.validity_n = unpack_scalar<int64_t>(p);
  const int64_t empties_n = unpack_scalar<int64_t>(p);
  c.coords_b = reinterpret_cast<const double*>(p);
  p += c.coords_n * static_cast<int64_t>(sizeof(double));
  for (int level = 0; level < c.depth; ++level) {
    c.offs_b[level] = reinterpret_cast<const int32_t*>(p);
    p += c.offs_n[level] * static_cast<int64_t>(sizeof(int32_t));
  }
  c.validity_b = reinterpret_cast<const uint8_t*>(p);
  p += c.validity_n;
  c.empties_b = reinterpret_cast<const uint8_t*>(p);
  if (empties_n != static_cast<int64_t>((c.rows + 7) / 8)) {
    throw std::runtime_error("cuGeo packed column: corrupt empties bitmap");
  }
  return c;
}

// Container footprint of a packed blob — for striding over packed
// columns laid back-to-back in an output buffer.
inline int64_t geoarrow_packed_alloc_size(const int8_t* buf) {
  int64_t size;
  std::memcpy(&size, buf + sizeof(kGeoArrowPackedMagic), sizeof(size));
  return size;
}

// Marshal a flatbuffer geo column into a single packed GeoArrow blob
// allocated from `owner` (query-lifetime). Returns the blob.
const int8_t* pack_geoarrow_column(const SQLTypeInfo& ti,
                                   const int8_t* col_buf,
                                   int64_t num_rows,
                                   RowSetMemoryOwner* owner);

}  // namespace cugeo_tf_detail
