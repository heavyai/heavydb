/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <string>

#include "QueryRenderer/Data/Enums/DataFormatType.h"
#include "QueryRenderer/Utils/RapidJSONUtils.h"

namespace QueryRenderer {

struct RasterMeshFormatJson {
  static constexpr DataFormatType data_format_type = DataFormatType::kRasterMesh2d;

  std::string x_coord_name = "";
  std::string y_coord_name = "";
  // flat mode: each row is a raster CELL, drawn as its own quad (4 verts
  // per row, all carrying the row's color -> per-cell sharp bounds).
  // default (false): rows are shared mesh vertices -> lerped surface.
  bool flat = false;
  // Optional declared grid dimensions (0 = not declared). When both are
  // present the validator skips the per-dimension GROUP BY prequeries.
  // In flat mode a row count < declared W*H is a valid clipped subset.
  uint32_t declared_width = 0;
  uint32_t declared_height = 0;

  // Optional uniform cell pitch in coordinate units (0 = not declared).
  // Declaring both enables the in-situ instanced draw: quad edges are
  // center ± pitch/2 computed in the vertex shader, so no CPU lattice
  // derivation or index build is needed at all.
  double cell_width = 0.0;
  double cell_height = 0.0;

  static void validate(const JSONLocation& parent_loc);
  static void parse(RasterMeshFormatJson& mesh_format_json,
                    const JSONLocation& parent_loc);

 protected:
  static void validateCoordinateProp(const JSONLocation& parent_loc,
                                     const std::string_view prop_name);
};

}  // namespace QueryRenderer
