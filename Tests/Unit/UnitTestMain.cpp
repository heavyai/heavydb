/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Shared main() for unit tests (see Tests/Unit/README.md).
//
// Deliberately depends only on gtest and Logger so that a unit test needs to
// link nothing above its own component layer. Do not include
// Tests/TestHelpers.h here: it pulls in DataMgr and QueryEngine headers.

#include <gtest/gtest.h>

#include <exception>

#include "Logger/Logger.h"

int main(int argc, char** argv) {
  logger::LogOptions log_options(argv[0]);
  log_options.max_files_ = 0;  // stderr only by default
#ifdef BASE_PATH
  log_options.set_base_path(BASE_PATH);
#endif
  log_options.parse_command_line(argc, argv);
  logger::init(log_options);

  testing::InitGoogleTest(&argc, argv);

  int err{0};
  try {
    err = RUN_ALL_TESTS();
  } catch (const std::exception& e) {
    LOG(ERROR) << e.what();
    err = 1;
  }
  return err;
}
