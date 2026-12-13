/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <string>

namespace Geospatial {

// Minimum GEOS C-API version required by the headers this binary was
// built against.
std::string geos_version_required();

// The exact GEOS version the build was configured with
// (geos-config --version); empty when it could not be determined.
std::string geos_version_expected();

bool geos_validate_version(const std::string& version_str);

// True when the loaded library's version is at least
// geos_version_expected(): GEOS backward compatibility is assumed, so a
// newer library is fine; an older one is not (forward compatibility is
// not assumed). Also true when the expected version is unknown.
bool geos_validate_alignment(const std::string& version_str);

// Canonical filesystem path of the shared object that provides `symbol`
// (e.g. the dlsym'd GEOSversion pointer); empty when unresolvable.
std::string geos_library_path_for_symbol(const void* symbol);

}  // namespace Geospatial
