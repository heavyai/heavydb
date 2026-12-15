/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "QueryRenderer/Data/Parsers/RasterMeshFormatJson.h"

#include "QueryRenderer/Data/Utils.h"

namespace QueryRenderer {

void RasterMeshFormatJson::validateCoordinateProp(const JSONLocation& parent_loc,
                                                  const std::string_view prop_name) {
  const auto coordinate_loc = parent_loc.getMember(std::string(prop_name));
  RUNTIME_EX_ASSERT(coordinate_loc.isValid() && coordinate_loc.isString(),
                    RapidJSONUtils::createJsonParseError(
                        coordinate_loc.isValid() ? coordinate_loc : parent_loc,
                        "The '" + std::string(prop_name) + "' " +
                            std::string(JSONSchema_v1::Data::kCoordsProp) +
                            " property must exist and be a string"));
}

void RasterMeshFormatJson::validate(const JSONLocation& parent_loc) {
  const auto coords_loc = parent_loc.getMember(JSONSchema_v1::Data::kCoordsProp);
  RUNTIME_EX_ASSERT(coords_loc.isValid() && coords_loc.isObject(),
                    RapidJSONUtils::createJsonParseError(
                        coords_loc,
                        "The '" + std::string(JSONSchema_v1::Data::kCoordsProp) +
                            "' format property must exist and be an object."));

  validateCoordinateProp(coords_loc, JSONSchema_v1::Data::kXCoordProp);
  validateCoordinateProp(coords_loc, JSONSchema_v1::Data::kYCoordProp);

  if (parent_loc.hasMember(JSONSchema_v1::Data::kFlatProp)) {
    const auto flat_loc = parent_loc.getMember(JSONSchema_v1::Data::kFlatProp);
    RUNTIME_EX_ASSERT(flat_loc.isBool(),
                      RapidJSONUtils::createJsonParseError(
                          flat_loc,
                          "The '" + std::string(JSONSchema_v1::Data::kFlatProp) +
                              "' format property must be a boolean when present."));
  }

  for (const char* prop :
       {JSONSchema_v1::Data::kWidthProp, JSONSchema_v1::Data::kHeightProp}) {
    if (parent_loc.hasMember(prop)) {
      const auto dim_loc = parent_loc.getMember(prop);
      RUNTIME_EX_ASSERT(
          dim_loc.isUint() && dim_loc.getUint() > 0,
          RapidJSONUtils::createJsonParseError(
              dim_loc, "The '" + std::string(prop) +
                           "' format property must be a positive integer when present."));
    }
  }
}

void RasterMeshFormatJson::parse(RasterMeshFormatJson& mesh_format_json,
                                 const JSONLocation& parent_loc) {
  auto const coords_loc = parent_loc.getMember(JSONSchema_v1::Data::kCoordsProp);
  CHECK(coords_loc.isValid());
  CHECK(coords_loc.isObject());

  auto const x_loc = coords_loc.getMember(JSONSchema_v1::Data::kXCoordProp);
  CHECK(x_loc.isValid());
  CHECK(x_loc.isString());
  mesh_format_json.x_coord_name = x_loc.getString();

  auto const y_loc = coords_loc.getMember(JSONSchema_v1::Data::kYCoordProp);
  CHECK(y_loc.isValid());
  CHECK(y_loc.isString());
  mesh_format_json.y_coord_name = y_loc.getString();

  if (parent_loc.hasMember(JSONSchema_v1::Data::kFlatProp)) {
    const auto flat_loc = parent_loc.getMember(JSONSchema_v1::Data::kFlatProp);
    CHECK(flat_loc.isValid());
    CHECK(flat_loc.isBool());
    mesh_format_json.flat = flat_loc.getBool();
  }

  if (parent_loc.hasMember(JSONSchema_v1::Data::kWidthProp)) {
    mesh_format_json.declared_width =
        parent_loc.getMember(JSONSchema_v1::Data::kWidthProp).getUint();
  }
  if (parent_loc.hasMember(JSONSchema_v1::Data::kHeightProp)) {
    mesh_format_json.declared_height =
        parent_loc.getMember(JSONSchema_v1::Data::kHeightProp).getUint();
  }
}

}  // namespace QueryRenderer
