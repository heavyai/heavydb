/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "Geospatial/GeosVersion.h"

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <limits.h>
#include <stdlib.h>

#define GEOS_USE_ONLY_R_API
#include "geos_c.h"

#include "Logger/Logger.h"
#include "Shared/StringTransform.h"

namespace Geospatial {

std::string geos_version_required() {
  return std::string(GEOS_CAPI_VERSION);
}

std::string geos_version_expected() {
#ifdef GEOS_VERSION
  return std::string(GEOS_VERSION);
#else
  return {};
#endif
}

bool geos_validate_alignment(const std::string& version_str) {
  const auto expected = geos_version_expected();
  if (expected.empty()) {
    return true;
  }
  // version_str is "3.15.1-CAPI-1.20.0"; compare the GEOS component
  // numerically. Backward compatibility is assumed: a loaded library at
  // least as new as the configured version satisfies the build; an older
  // one is not assumed to provide the behavior it was built for.
  const auto tokens = split(split(version_str, "-CAPI-").front(), ".");
  const auto expected_tokens = split(expected, ".");
  if (tokens.size() != 3 || expected_tokens.size() != 3) {
    return false;
  }
  try {
    const auto loaded = std::stoi(tokens[0]) * 10000 + std::stoi(tokens[1]) * 100 +
                        std::stoi(tokens[2]);
    const auto pinned = std::stoi(expected_tokens[0]) * 10000 +
                        std::stoi(expected_tokens[1]) * 100 +
                        std::stoi(expected_tokens[2]);
    return loaded >= pinned;
  } catch (...) {
    return false;
  }
}

std::string geos_library_path_for_symbol(const void* symbol) {
  if (!symbol) {
    return {};
  }
  Dl_info info{};
  if (!dladdr(symbol, &info) || !info.dli_fname) {
    return {};
  }
  char resolved[PATH_MAX];
  if (realpath(info.dli_fname, resolved)) {
    return std::string(resolved);
  }
  return std::string(info.dli_fname);
}

bool geos_validate_version(const std::string& version_str) {
  // version string will be of the form
  // 3.11.1-CAPI-1.17.1
  auto const outer_tokens = split(version_str, "-CAPI-");
  if (outer_tokens.size() != 2) {
    return false;
  }
  auto const& geos_version = outer_tokens[0];
  auto const& geos_c_version = outer_tokens[1];
  auto const geos_version_tokens = split(geos_version, ".");
  auto const geos_c_version_tokens = split(geos_c_version, ".");
  if (geos_version_tokens.size() != 3 || geos_c_version_tokens.size() != 3) {
    return false;
  }
  auto const geos_major = std::stoi(geos_version_tokens[0]);
  auto const geos_minor = std::stoi(geos_version_tokens[1]);
  auto const geos_patch = std::stoi(geos_version_tokens[2]);
  auto const geos_c_major = std::stoi(geos_c_version_tokens[0]);
  auto const geos_c_minor = std::stoi(geos_c_version_tokens[1]);
  auto const geos_c_patch = std::stoi(geos_c_version_tokens[2]);
  auto const geos_numeric_version =
      (geos_major * 10000) + (geos_minor * 100) + geos_patch;
  auto const geos_c_numeric_version =
      (geos_c_major * 10000) + (geos_c_minor * 100) + geos_c_patch;
  auto const geos_min_numeric_version =
      (GEOS_VERSION_MAJOR * 10000) + (GEOS_VERSION_MINOR * 100) + GEOS_VERSION_PATCH;
  auto const geos_c_min_numeric_version = (GEOS_CAPI_VERSION_MAJOR * 10000) +
                                          (GEOS_CAPI_VERSION_MINOR * 100) +
                                          GEOS_CAPI_VERSION_PATCH;
  return (geos_numeric_version >= geos_min_numeric_version &&
          geos_c_numeric_version >= geos_c_min_numeric_version);
}

}  // namespace Geospatial
