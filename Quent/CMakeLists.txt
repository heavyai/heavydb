# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(HeavyDBQuent INTERFACE)
target_include_directories(HeavyDBQuent INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/..")

if(NOT ENABLE_QUENT)
  return()
endif()

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR "ENABLE_QUENT requires a 64-bit Linux build")
endif()
find_program(QUENT_CARGO cargo REQUIRED)
find_package(Threads REQUIRED)
execute_process(
  COMMAND git rev-parse --short=12 HEAD
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  OUTPUT_VARIABLE heavydb_revision
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET)

# Build from a copy so generation and compilation remain out of the source tree.
set(crate_dir "${CMAKE_CURRENT_BINARY_DIR}/crate")
set(cargo_dir "${CMAKE_CURRENT_BINARY_DIR}/cargo")
file(MAKE_DIRECTORY "${crate_dir}/src")
foreach(file IN ITEMS Cargo.toml Cargo.lock build.rs model.yaml Telemetry.cpp Telemetry.h Resources.h ResourceSampler.h ResourceCapture.h src/lib.rs)
  configure_file("${file}" "${crate_dir}/${file}" COPYONLY)
endforeach()
file(CONFIGURE OUTPUT "${crate_dir}/revision.txt" CONTENT "${heavydb_revision}\n")

set(archive "${cargo_dir}/release/libheavydb_quent.a")
add_custom_command(
  OUTPUT "${archive}"
  COMMAND "${CMAKE_COMMAND}" -E env "CXX=${CMAKE_CXX_COMPILER}"
          "${QUENT_CARGO}" build --release --locked
          --manifest-path "${crate_dir}/Cargo.toml" --target-dir "${cargo_dir}"
  DEPENDS "${crate_dir}/Cargo.toml" "${crate_dir}/Cargo.lock" "${crate_dir}/build.rs"
          "${crate_dir}/model.yaml" "${crate_dir}/Telemetry.cpp" "${crate_dir}/Telemetry.h"
          "${crate_dir}/Resources.h" "${crate_dir}/ResourceSampler.h"
          "${crate_dir}/ResourceCapture.h"
          "${crate_dir}/src/lib.rs" "${crate_dir}/revision.txt"
  VERBATIM)
add_custom_target(heavydb_quent_archive DEPENDS "${archive}")
add_library(heavydb_quent_native STATIC IMPORTED GLOBAL)
set_target_properties(heavydb_quent_native PROPERTIES IMPORTED_LOCATION "${archive}")
add_dependencies(heavydb_quent_native heavydb_quent_archive)
target_compile_definitions(HeavyDBQuent INTERFACE HEAVYDB_ENABLE_QUENT=1)
target_link_libraries(HeavyDBQuent INTERFACE
                      heavydb_quent_native Threads::Threads ${CMAKE_DL_LIBS} m rt)
