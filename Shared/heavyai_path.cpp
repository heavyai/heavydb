/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "Shared/heavyai_path.h"

#include <limits.h>

#ifdef __APPLE__
#include <mach-o/dyld.h>
#include <vector>
#else
#include <unistd.h>
#endif

#include <boost/filesystem/operations.hpp>
#include <boost/filesystem/path.hpp>

#include "Logger/Logger.h"

namespace heavyai {

std::string get_root_abs_path() {
#ifdef __APPLE__
  // dyld may report a relative path or the name of a symlink used to launch us.
  uint32_t path_size = PATH_MAX;
  std::vector<char> abs_exe_path(path_size);
  if (_NSGetExecutablePath(abs_exe_path.data(), &path_size) != 0) {
    abs_exe_path.resize(path_size);
    CHECK_EQ(_NSGetExecutablePath(abs_exe_path.data(), &path_size), 0);
  }
  const auto executable = boost::filesystem::canonical(abs_exe_path.data());
#else
  char abs_exe_path[PATH_MAX] = {0};
  auto path_len = readlink("/proc/self/exe", abs_exe_path, sizeof(abs_exe_path));
  CHECK_GT(path_len, 0);
  CHECK_LT(static_cast<size_t>(path_len), sizeof(abs_exe_path));
  const boost::filesystem::path executable(std::string(abs_exe_path, path_len));
#endif
  return executable.parent_path().parent_path().string();
}

}  // namespace heavyai
