/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "Geospatial/GeosValidation.h"

#if defined(ENABLE_GEOS)

#include <dlfcn.h>
#include <mutex>

#define GEOS_USE_ONLY_R_API
#include <geos_c.h>

#include "Geospatial/GeosVersion.h"
#include "Logger/Logger.h"

#ifndef GEOS_LIBRARY_FILENAME
#error Configuration should include GEOS library file name
#endif

// this is externed in DBHandler.cpp and NativeCodegen.cpp
std::unique_ptr<std::string> g_libgeos_so_filename(
    new std::string(GEOS_LIBRARY_FILENAME));

namespace Geospatial {

using PFN_GEOSversion = const char* (*)();
using PFN_GEOS_init_r = GEOSContextHandle_t (*)();
using PFN_GEOS_finish_r = void (*)(GEOSContextHandle_t);
using PFN_GEOSisValidDetail_r =
    char (*)(GEOSContextHandle_t, const GEOSGeometry*, int, char**, GEOSGeometry**);
using PFN_GEOSGeomFromWKB_buf_r = GEOSGeometry* (*)(GEOSContextHandle_t,
                                                    const unsigned char*,
                                                    size_t);
using PFN_GEOSGeom_destroy_r = void (*)(GEOSContextHandle_t, GEOSGeometry*);
using PFN_GEOSFree_r = void (*)(GEOSContextHandle_t, void*);

static bool geos_can_validate = true;
static void* geos_dso_handle = nullptr;

static std::mutex geos_dso_mutex;

static PFN_GEOS_init_r pfn_GEOS_init_r = nullptr;
static PFN_GEOS_finish_r pfn_GEOS_finish_r = nullptr;
static PFN_GEOSisValidDetail_r pfn_GEOSisValidDetail_r = nullptr;
static PFN_GEOSGeomFromWKB_buf_r pfn_GEOSGeomFromWKB_buf_r = nullptr;
static PFN_GEOSGeom_destroy_r pfn_GEOSGeom_destroy_r = nullptr;
static PFN_GEOSFree_r pfn_GEOSFree_r = nullptr;

bool geos_init() {
  // take lock
  std::lock_guard<std::mutex> guard(geos_dso_mutex);

  // already failed
  if (!geos_can_validate) {
    return false;
  }

  // already initialized
  if (geos_dso_handle) {
    return true;
  }

  // validate filename
  if (!g_libgeos_so_filename) {
    LOG(WARNING)
        << "GEOS dynamic library filename unspecified. Geometry validation unavailable.";
    geos_can_validate = false;
    return false;
  }

  auto log_ld_library_path = []() {
    auto const* llp = getenv("LD_LIBRARY_PATH");
    if (llp) {
      LOG(ERROR) << "  LD_LIBRARY_PATH is set to '" << llp << "'";
    } else {
      LOG(ERROR) << "  LD_LIBRARY_PATH is unset";
    }
  };

  // attempt to load DSO
  auto const* geos_dso_filename = g_libgeos_so_filename->c_str();
  geos_dso_handle = dlopen(geos_dso_filename, RTLD_NOW | RTLD_LOCAL);
  if (!geos_dso_handle) {
    LOG(ERROR) << "Failed to load GEOS library. To use Geometry Validation, ensure that "
                  "the GEOS library files are separately installed and that their "
                  "location is set in $LD_LIBRARY_PATH in the server environment.";
    log_ld_library_path();
    geos_can_validate = false;
    return false;
  }

  // fetch version function pointer and validate version
  // any failure here permanently disables GEOS validation
  // @TODO(se) move version validation to startup
  PFN_GEOSversion pfn_GEOSversion =
      (PFN_GEOSversion)dlsym(geos_dso_handle, "GEOSversion");
  if (!pfn_GEOSversion) {
    // report
    LOG(ERROR) << "Loaded GEOS library but failed to determine version. Version "
               << geos_version_required() << "or higher is required.";
    log_ld_library_path();
    // unload the DSO
    dlclose(geos_dso_handle);
    geos_dso_handle = nullptr;
    // don't try again
    geos_can_validate = false;
    return false;
  }
  std::string geos_version = pfn_GEOSversion();
  if (!geos_validate_version(geos_version)) {
    // report
    LOG(ERROR) << "Invalid GEOS library version found (" << geos_version << "). Version "
               << geos_version_required() << " or higher is required.";
    log_ld_library_path();
    // unload the DSO
    dlclose(geos_dso_handle);
    geos_dso_handle = nullptr;
    // don't try again
    geos_can_validate = false;
    return false;
  }
  const auto lib_path = geos_library_path_for_symbol(
      reinterpret_cast<const void*>(pfn_GEOSversion));
  LOG(INFO) << "Loaded GEOS library v" << geos_version << " from '"
            << (lib_path.empty() ? std::string(geos_dso_filename) : lib_path)
            << "'. Geometry validation enabled.";
  if (!geos_validate_alignment(geos_version)) {
    LOG(WARNING) << "Loaded GEOS library v" << geos_version << " from '"
                 << (lib_path.empty() ? std::string(geos_dso_filename) : lib_path)
                 << "' is older than the version this build was configured "
                    "against (v"
                 << geos_version_expected()
                 << "). Predicate results may differ from the pinned GEOS.";
  }

  // fetch all other required function pointers
  pfn_GEOS_init_r = (PFN_GEOS_init_r)dlsym(geos_dso_handle, "GEOS_init_r");
  pfn_GEOS_finish_r = (PFN_GEOS_finish_r)dlsym(geos_dso_handle, "GEOS_finish_r");
  pfn_GEOSisValidDetail_r =
      (PFN_GEOSisValidDetail_r)dlsym(geos_dso_handle, "GEOSisValidDetail_r");
  pfn_GEOSGeomFromWKB_buf_r =
      (PFN_GEOSGeomFromWKB_buf_r)dlsym(geos_dso_handle, "GEOSGeomFromWKB_buf_r");
  pfn_GEOSGeom_destroy_r =
      (PFN_GEOSGeom_destroy_r)dlsym(geos_dso_handle, "GEOSGeom_destroy_r");
  pfn_GEOSFree_r = (PFN_GEOSFree_r)dlsym(geos_dso_handle, "GEOSFree_r");

  if (!pfn_GEOS_init_r || !pfn_GEOS_finish_r || !pfn_GEOSisValidDetail_r ||
      !pfn_GEOSGeomFromWKB_buf_r || !pfn_GEOSGeom_destroy_r || !pfn_GEOSFree_r) {
    LOG(WARNING) << "Failed to dynamically load required GEOS function pointers. Check "
                    "GEOS DSO version. Geometry validation unavailable.";
    geos_can_validate = false;
    return false;
  }

  // done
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
  auto* context = pfn_GEOS_init_r();
  CHECK(context);
  auto* geom = pfn_GEOSGeomFromWKB_buf_r(context, wkb, wkb_size);
  bool result = false;
  if (geom) {
    char* reason{};
    GEOSGeometry* location{};
    const int flags = 0;
    result = pfn_GEOSisValidDetail_r(context, geom, flags, &reason, &location) != 0;
    if (!result) {
      LOG(WARNING) << "GEOS invalid reason: " << reason;
    }
    pfn_GEOSFree_r(context, reason);
    pfn_GEOSGeom_destroy_r(context, location);
    pfn_GEOSGeom_destroy_r(context, geom);
  }
  pfn_GEOS_finish_r(context);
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
