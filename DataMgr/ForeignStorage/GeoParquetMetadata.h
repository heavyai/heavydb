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

#include <memory>
#include <optional>
#include <string>
#include <unordered_map>

#include <arrow/util/key_value_metadata.h>
#include <parquet/metadata.h>

// GeoParquet kv-metadata (the "geo" key in the parquet footer,
// spec 1.0/1.1). This is the keystone input the scan path needs:
// which column is geometry, how it is encoded (WKB vs WKT-string vs
// native), its CRS, and — for 1.1 files — the bbox covering struct
// that makes row groups spatially self-indexing.
//
// Parse once per file set at metadata-scan time; thread into encoder
// construction (encoding selects WKB vs WKT decode) and into schema
// inference (primary column types as GEOMETRY). Absent or malformed
// metadata is not an error — files without it behave exactly as
// before (WKT-string assumption for geometry-typed columns).

namespace foreign_storage {

struct GeoParquetColumn {
  std::string encoding;             // "WKB" | "WKT" | "point" | ...
  std::optional<std::string> crs;   // PROJJSON serialized, if present
  std::vector<std::string> geometry_types;  // spec strings, e.g. "Polygon"
  // covering (1.1): the bbox struct column name, e.g. "bbox" with
  // children xmin/ymin/xmax/ymax — the spatial zone-map substrate
  std::optional<std::string> covering_bbox_column;
};

struct GeoParquetMetadata {
  std::string primary_column;
  std::string version;
  std::unordered_map<std::string, GeoParquetColumn> columns;

  const GeoParquetColumn* columnNamed(const std::string& column) const {
    auto it = columns.find(column);
    return it == columns.end() ? nullptr : &it->second;
  }

  // encoding for a column, or nullopt when the column is not declared
  // geo (or no metadata exists at all)
  std::optional<std::string> encodingFor(const std::string& column) const {
    auto it = columns.find(column);
    if (it == columns.end()) {
      return std::nullopt;
    }
    return it->second.encoding;
  }

  bool isWkbPrimary() const {
    const auto enc = encodingFor(primary_column);
    return enc.has_value() && enc.value() == "WKB";
  }
};

// Parse the "geo" kv entry from parquet file metadata. Returns a
// default-constructed (empty) metadata when no geo key exists; throws
// only on structurally valid JSON that violates the spec in ways we
// cannot interpret — malformed JSON degrades to empty with a warning,
// since a corrupt geo key must not make an otherwise-readable file
// unusable.
// Extract the EPSG code from a serialized PROJJSON crs object via its
// standard id.code member. Returns 0 when absent or unparseable —
// 0 means "unknown CRS", never a false-confident default.
int epsg_from_projjson_crs(const std::string& crs_json);
GeoParquetMetadata parseGeoParquetMetadata(
    const std::shared_ptr<const parquet::KeyValueMetadata>& kv_metadata);

}  // namespace foreign_storage
