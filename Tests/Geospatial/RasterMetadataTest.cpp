/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include "Geospatial/GDAL.h"
#include "ImportExport/RasterImporter.h"

TEST(RasterMetadata, ReadsOmeTiffChannelNames) {
  using RasterImporter = import_export::RasterImporter;
  RasterImporter importer;
  ASSERT_NO_THROW(importer.detect(
      RASTER_TEST_DATA_DIR "/H2021-192_exp2_s04_HP-224388BR_small.ome.tiff",
      "BLUE",
      "",
      RasterImporter::PointType::kNone,
      RasterImporter::PointTransform::kNone,
      true,
      {}));
  const RasterImporter::NamesAndSQLTypes expected{{"BLUE", kINT}};
  EXPECT_EQ(importer.getBandNamesAndSQLTypes(), expected);
}

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  Geospatial::GDAL::init();
  return RUN_ALL_TESTS();
}
