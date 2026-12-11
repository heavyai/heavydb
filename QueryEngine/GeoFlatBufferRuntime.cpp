/*
 * Copyright 2026 HEAVY.AI, Inc.
 *
 * Runtime helpers for accessing geospatial columns stored in FlatBuffer
 * layout (temporary/intermediate table columns materialized through
 * ColumnarResults). These let geo extension functions and geo operators
 * consume a geo column flowing through an intermediate result the same
 * way they consume physical columns: per-row (ptr,size) values for each
 * encoding part (coords, ring_sizes/linestring_sizes, poly_rings).
 *
 * Mapping from physical geo column layout to FlatBuffer layout:
 *   - POINT: GeoPointFormatId fixed-size items (2 int32 or 2 double).
 *   - Other geo types: NestedArrayFormatId. getItem(row) yields the
 *     leaf values buffer (coords) plus one sizes buffer per grouping
 *     level. For a column with ndims levels, physical part j
 *     (1-based, after coords) maps to sizes_buffers[ndims - j - 1]:
 *       ndims=1: LINESTRING/MULTIPOINT - coords only
 *       ndims=2: POLYGON/MULTILINESTRING - sizes_buffers[0] = ring/line sizes
 *       ndims=3: MULTIPOLYGON - sizes_buffers[1] = ring_sizes,
 *                                 sizes_buffers[0] = poly_rings
 *   - bounds columns do not exist in this layout; callers emit
 *     (nullptr, 0) and callee bounding-box checks are skipped.
 *
 * Null convention: null items resolve to a nullptr coords pointer, a
 * coords_size of INT32_MIN (the same sentinel array_size_nullable uses
 * for null cells), and empty (nullptr, 0) sizes arrays so iterating
 * implementations see an empty geometry rather than dereferencing null.
 */

#include "Utils/FlatBuffer.h"
#include <cstdint>
#include <limits>

namespace {

ALWAYS_INLINE void flatbuffer_geo_item(
    int8_t* flatbuffer,
    const int64_t pos,
    FlatBufferManager::NestedArrayItem<3>& item) {
  FlatBufferManager m{flatbuffer};
  if (m.getItem<3>(pos, item) != FlatBufferManager::Status::Success ||
      item.is_null) {
    item.values = nullptr;
    item.nof_values = 0;
    item.nof_sizes = 0;
    item.is_null = true;
  }
}

}  // namespace

extern "C" RUNTIME_EXPORT ALWAYS_INLINE int8_t* flatbuffer_geo_coords(
    int8_t* flatbuffer,
    const int64_t pos) {
  FlatBufferManager m{flatbuffer};
  if (m.format() == FlatBufferFormat::GeoPointFormatId) {
    const int64_t item_size = m.valueByteSize();
    auto* values = m.get_values();
    if (values == nullptr || item_size <= 0) {
      return nullptr;
    }
    return values + pos * item_size;
  }
  FlatBufferManager::NestedArrayItem<3> item;
  flatbuffer_geo_item(flatbuffer, pos, item);
  return item.values;
}

// Number of coordinate elements (int32 or double components) for the row,
// matching the semantics of `array_size` over a physical coords column.
// Null rows return INT32_MIN, matching `array_size_nullable`.
extern "C" RUNTIME_EXPORT ALWAYS_INLINE int32_t flatbuffer_geo_coords_size(
    int8_t* flatbuffer,
    const int64_t pos,
    const int64_t log2_elem_bytes) {
  FlatBufferManager m{flatbuffer};
  if (m.format() == FlatBufferFormat::GeoPointFormatId) {
    return static_cast<int32_t>(m.valueByteSize() >> log2_elem_bytes);
  }
  FlatBufferManager::NestedArrayItem<3> item;
  flatbuffer_geo_item(flatbuffer, pos, item);
  if (item.is_null) {
    return static_cast<int32_t>(std::numeric_limits<int32_t>::min());
  }
  // nof_values counts leaf values of getValueSize() bytes; geo leaves are
  // stored as raw bytes so this is a byte count. Convert to element count.
  const int64_t nof_bytes =
      static_cast<int64_t>(item.nof_values) * m.getValueSize();
  return static_cast<int32_t>(nof_bytes >> log2_elem_bytes);
}

// Grouping array (ring_sizes / linestring_sizes / poly_rings) for the row.
// `level` indexes sizes_buffers as described above.
extern "C" RUNTIME_EXPORT ALWAYS_INLINE int32_t* flatbuffer_geo_sizes(
    int8_t* flatbuffer,
    const int64_t pos,
    const int32_t level) {
  FlatBufferManager::NestedArrayItem<3> item;
  FlatBufferManager m{flatbuffer};
  if (m.format() == FlatBufferFormat::GeoPointFormatId) {
    return nullptr;
  }
  flatbuffer_geo_item(flatbuffer, pos, item);
  if (item.is_null || level >= item.nof_sizes) {
    return nullptr;
  }
  return item.sizes_buffers[level];
}

extern "C" RUNTIME_EXPORT ALWAYS_INLINE int32_t flatbuffer_geo_sizes_count(
    int8_t* flatbuffer,
    const int64_t pos,
    const int32_t level) {
  FlatBufferManager::NestedArrayItem<3> item;
  FlatBufferManager m{flatbuffer};
  if (m.format() == FlatBufferFormat::GeoPointFormatId) {
    return 0;
  }
  flatbuffer_geo_item(flatbuffer, pos, item);
  if (item.is_null || level >= item.nof_sizes) {
    return 0;
  }
  return item.sizes_lengths[level];
}
