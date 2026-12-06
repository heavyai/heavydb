# Distributed under the OSI-approved BSD 3-Clause License.  See accompanying
# file Copyright.txt or https://cmake.org/licensing for details.

#.rst:
# FindGeos
# --------
#
# Locate geos
#
# This module defines the following CMake variables:
#
#     GEOS_NOTFOUND        - Set to TRUE if geos was not found
#     GEOS_LIBRARY         - The libgeos_c library (static preferred)
#     GEOS_LIBRARIES       - Libraries to link (libgeos_c + libgeos when static,
#                            wrapped for whole-archive inclusion)
#     GEOS_INCLUDE_DIR     - Where to find the headers
#     GEOS_VERSION         - Version reported by geos-config
#
# GEOS_USE_STATIC_LIBS (default ON) prefers the static archives so the server
# ships a pinned GEOS with no runtime .so dependency. When static archives are
# not available the module falls back to the shared library with a warning.

option(GEOS_USE_STATIC_LIBS "Prefer static libgeos archives" ON)

find_program(GEOS_CONFIG geos-config
    PATH_SUFFIXES bin
    PATHS
        /sw # Fink
        /opt/local # DarwinPorts
        /opt/csw # Blastwave
        /opt
)

if(GEOS_CONFIG)
  execute_process(COMMAND ${GEOS_CONFIG} --prefix OUTPUT_VARIABLE GEOS_CONFIG_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE)
  execute_process(COMMAND ${GEOS_CONFIG} --version OUTPUT_VARIABLE GEOS_VERSION OUTPUT_STRIP_TRAILING_WHITESPACE)
else()
  message(FATAL_ERROR "Failed to find geos-config executable in PATH")
endif()

find_path(GEOS_INCLUDE_DIR geos_c.h
  HINTS
     ${GEOS_CONFIG_PREFIX}
  PATH_SUFFIXES
     include
  PATHS
      ~/Library/Frameworks/gdal.framework/Headers
      /Library/Frameworks/gdal.framework/Headers
      /sw # Fink
      /opt/local # DarwinPorts
      /opt/csw # Blastwave
      /opt
      /usr/freeware
)

set(_GEOS_SEARCH_HINTS
  HINTS
    ${GEOS_CONFIG_PREFIX}
  PATH_SUFFIXES lib lib64
  PATHS
    /sw
    /opt/local
    /opt/csw
    /opt
    /usr/freeware
)

set(GEOS_LIBRARIES "")

if(GEOS_USE_STATIC_LIBS)
  find_library(GEOS_C_STATIC_LIBRARY NAMES libgeos_c.a ${_GEOS_SEARCH_HINTS})
  find_library(GEOS_CXX_STATIC_LIBRARY NAMES libgeos.a ${_GEOS_SEARCH_HINTS})
  if(GEOS_C_STATIC_LIBRARY AND GEOS_CXX_STATIC_LIBRARY)
    set(GEOS_LIBRARY ${GEOS_C_STATIC_LIBRARY})
    # The GEOS symbols referenced by the JIT-linked runtime bitcode module are
    # not referenced by any compiled object, so archive members would
    # otherwise be skipped at link time. Whole-archive inclusion forces every
    # member in; the binary is linked with exported dynamic symbols, which is
    # how the JIT resolves them at runtime.
    if(APPLE)
      list(APPEND GEOS_LIBRARIES
        "-Wl,-force_load,${GEOS_C_STATIC_LIBRARY}"
        "-Wl,-force_load,${GEOS_CXX_STATIC_LIBRARY}")
    else()
      list(APPEND GEOS_LIBRARIES
        "-Wl,--whole-archive"
        ${GEOS_C_STATIC_LIBRARY}
        ${GEOS_CXX_STATIC_LIBRARY}
        "-Wl,--no-whole-archive")
    endif()
    message(STATUS "GEOS: using static libraries (${GEOS_C_STATIC_LIBRARY}, ${GEOS_CXX_STATIC_LIBRARY})")
  else()
    message(WARNING "GEOS static archives not found; falling back to shared library. "
                    "The built server will need libgeos_c on its library path.")
  endif()
endif()

if(NOT GEOS_LIBRARIES)
  find_library(GEOS_LIBRARY
    NAMES libgeos_c.so libgeos_c.dylib
    ${_GEOS_SEARCH_HINTS}
  )
  set(GEOS_LIBRARIES ${GEOS_LIBRARY})
endif()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(GEOS DEFAULT_MSG GEOS_LIBRARY GEOS_INCLUDE_DIR)

set(GEOS_LIBRARY ${GEOS_LIBRARY})
set(GEOS_INCLUDE_DIR ${GEOS_INCLUDE_DIR})
