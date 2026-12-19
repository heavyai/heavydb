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

#include "DataMgr/ForeignStorage/GeoParquetMetadata.h"

#include <arrow/util/key_value_metadata.h>

#include <rapidjson/document.h>
#include <rapidjson/stringbuffer.h>
#include <rapidjson/writer.h>

#include "Logger/Logger.h"

namespace foreign_storage {

namespace {

std::string get_string_or(const rapidjson::Value& obj,
                          const char* key,
                          const std::string& fallback = "") {
  if (obj.IsObject() && obj.HasMember(key) && obj[key].IsString()) {
    return obj[key].GetString();
  }
  return fallback;
}

}  // namespace

GeoParquetMetadata parseGeoParquetMetadata(
    const std::shared_ptr<const parquet::KeyValueMetadata>& kv_metadata) {
  GeoParquetMetadata out;
  if (!kv_metadata) {
    return out;
  }
  const auto idx = kv_metadata->FindKey("geo");
  if (idx < 0) {
    return out;
  }
  const std::string geo_json = kv_metadata->value(idx);

  rapidjson::Document doc;
  doc.Parse(geo_json.c_str(), geo_json.size());
  if (doc.HasParseError() || !doc.IsObject()) {
    LOG(WARNING) << "GeoParquet metadata: malformed JSON in geo key — "
                    "treating file as non-geo parquet";
    return out;
  }

  out.primary_column = get_string_or(doc, "primary_column");
  out.version = get_string_or(doc, "version");

  if (!doc.HasMember("columns") || !doc["columns"].IsObject()) {
    return out;
  }

  for (auto it = doc["columns"].MemberBegin(); it != doc["columns"].MemberEnd();
       ++it) {
    if (!it->value.IsObject()) {
      continue;
    }
    GeoParquetColumn col;
    col.encoding = get_string_or(it->value, "encoding");
    if (it->value.HasMember("crs") && it->value["crs"].IsObject()) {
      // PROJJSON — keep serialized form; a full CRS parse is projection
      // library territory and unnecessary for decode decisions. The
      // scan path only needs to know a CRS was declared (vs implicit
      // EPSG:4326 default) for future reprojection support.
      rapidjson::StringBuffer buf;
      rapidjson::Writer<rapidjson::StringBuffer> writer(buf);
      it->value["crs"].Accept(writer);
      col.crs = buf.GetString();
    }
    if (it->value.HasMember("geometry_types") &&
        it->value["geometry_types"].IsArray()) {
      for (const auto& t : it->value["geometry_types"].GetArray()) {
        if (t.IsString()) {
          col.geometry_types.emplace_back(t.GetString());
        }
      }
    }
    // covering (GeoParquet 1.1): {"covering": {"bbox": {"xmin":
    // ["bbox","xmin"], ...}}} — we only need the struct column name,
    // which is the first path element of any covering member.
    if (it->value.HasMember("covering") && it->value["covering"].IsObject()) {
      const auto& covering = it->value["covering"];
      if (covering.HasMember("bbox") && covering["bbox"].IsObject()) {
        const auto& bbox = covering["bbox"];
        if (bbox.HasMember("xmin") && bbox["xmin"].IsArray() &&
            bbox["xmin"].Size() > 0 && bbox["xmin"][0].IsString()) {
          col.covering_bbox_column = bbox["xmin"][0].GetString();
        }
      }
    }
    out.columns[it->name.GetString()] = col;
  }
  return out;
}

int epsg_from_projjson_crs(const std::string& crs_json) {
  if (crs_json.empty()) {
    return 0;
  }
  rapidjson::Document doc;
  doc.Parse(crs_json.c_str());
  if (doc.HasParseError() || !doc.IsObject()) {
    return 0;
  }
  if (doc.HasMember("id") && doc["id"].IsObject() && doc["id"].HasMember("code") &&
      doc["id"]["code"].IsInt()) {
    return doc["id"]["code"].GetInt();
  }
  return 0;
}

}  // namespace foreign_storage
