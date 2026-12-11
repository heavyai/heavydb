/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <boost/filesystem/operations.hpp>
#include <gtest/gtest.h>

#include "Shared/heavyai_path.h"

TEST(ExecutablePath, FindsBuildRootFromUnrelatedWorkingDirectory) {
  EXPECT_EQ(heavyai::get_root_abs_path(),
            boost::filesystem::canonical(HEAVYDB_BUILD_ROOT).string());
}

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
