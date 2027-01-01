/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "QueryRenderer/Data/Parsers/CrossSectionFormatJson.h"
#include "QueryRenderer/Data/Parsers/RasterMeshFormatJson.h"

namespace QueryRenderer {

struct RasterMeshMetadata : public RasterMeshFormatJson {
  uint32_t width = 0;
  uint32_t height = 0;

  // Lattice-indexed mode for oriented and/or masked (non-dense) rasters. When
  // true, result rows are scattered into the vertex buffer at grid slots
  // computed from (x, y) via the inverse-basis below, instead of the dense
  // row-major assumption, and triangle indices are only emitted for grid cells
  // whose corner vertices are actually present.
  bool lattice_index = false;
  // Fractional grid coordinates of a vertex at (x, y):
  //   i = (x - lattice_ox) * lattice_ia + (y - lattice_oy) * lattice_ib
  //   j = (x - lattice_ox) * lattice_ic + (y - lattice_oy) * lattice_id
  double lattice_ox = 0.0;
  double lattice_oy = 0.0;
  double lattice_ia = 0.0;
  double lattice_ib = 0.0;
  double lattice_ic = 0.0;
  double lattice_id = 0.0;
  // Rounded index offsets: slot_i = round_i - lattice_i_min, etc.
  int64_t lattice_i_min = 0;
  int64_t lattice_j_min = 0;
};

struct CrossSectionMetadata : public CrossSectionFormatJson {
  uint32_t width = 0;
  uint32_t height = 0;
};

}  // namespace QueryRenderer
