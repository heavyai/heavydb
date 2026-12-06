/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "Geospatial/GeosValidation.h"

#if defined(ENABLE_GEOS)

#include <mutex>

#define GEOS_USE_ONLY_R_API
#include <geos_c.h>

#include "Geospatial/GeosVersion.h"
#include "Logger/Logger.h"

namespace Geospatial {

static bool geos_can_validate = true;
static bool geos_version_checked = false;

static std::mutex geos_init_mutex;

bool geos_init() {
  // take lock
  std::lock_guard<std::mutex> guard(geos_init_mutex);

  // already failed
  if (!geos_can_validate) {
    return false;
  }

  // already initialized
  if (geos_version_checked) {
    return true;
  }

  // GEOS is linked into this binary at build time (statically by default);
  // validate the version once.
  std::string geos_version = GEOSversion();
  if (!geos_validate_version(geos_version)) {
    // report
    LOG(ERROR) << "Invalid GEOS library version found (" << geos_version << "). Version "
               << geos_version_required() << " or higher is required.";
    // don't try again
    geos_can_validate = false;
    return false;
  }
  geos_version_checked = true;
  LOG(INFO) << "Using linked GEOS library v" << geos_version
            << ". Geometry validation enabled.";
  return true;
}

bool geos_validation_available() {
  return geos_init();
}

bool geos_validate_wkb(const unsigned char* wkb, const size_t wkb_size) {
  // available?
  if (!geos_init()) {
    return true;
  }
  // validate
  auto* context = GEOS_init_r();
  CHECK(context);
  auto* geom = GEOSGeomFromWKB_buf_r(context, wkb, wkb_size);
  bool result = false;
  if (geom) {
    char* reason{};
    GEOSGeometry* location{};
    const int flags = 0;
    result = GEOSisValidDetail_r(context, geom, flags, &reason, &location) != 0;
    if (!result) {
      LOG(WARNING) << "GEOS invalid reason: " << reason;
    }
    GEOSFree_r(context, reason);
    GEOSGeom_destroy_r(context, location);
    GEOSGeom_destroy_r(context, geom);
  }
  GEOS_finish_r(context);
  return result;
}

}  // namespace Geospatial

#else

namespace Geospatial {

bool geos_validation_available() {
  return false;
}

bool geos_validate_wkb(const unsigned char* /* wkb */, const size_t /* wkb_size */) {
  return true;
}

}  // namespace Geospatial

#endif
