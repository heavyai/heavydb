# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on

# Conventions for per-component unit tests. See Tests/Unit/README.md.
#
# Included from Tests/CMakeLists.txt, which provides TEST_ARGS and the
# SANITY_TEST_PROGRAMS list that drives CI partitioning.

# Shared main() (gtest + Logger only).
add_library(UnitTestMain STATIC ${CMAKE_CURRENT_SOURCE_DIR}/Unit/UnitTestMain.cpp)
target_link_libraries(UnitTestMain PUBLIC gtest Logger)

# Libraries a unit test must never link. They pull in the whole product or boot
# the engine, which is what unit tests exist to avoid.
set(UNIT_TEST_FORBIDDEN_LIBS QueryRunner thrift_handler mapd_thrift ${MAPD_LIBRARIES})
# A unit test may still link its own component and the layers below it; the
# per-layer rule is enforced separately by the dependency check (see #1063).
# MAPD_LIBRARIES lists every product library, so re-allow the ones that are
# legitimately low layers. Extend this list as layers are cleaned up.
set(UNIT_TEST_ALLOWED_LIBS Shared Logger Utils StringOps StringDictionary Geospatial
  SqliteConnector CudaMgr DataMgr)
list(REMOVE_ITEM UNIT_TEST_FORBIDDEN_LIBS ${UNIT_TEST_ALLOWED_LIBS})

# Names of all registered unit tests (labelled "unit" at the end of
# Tests/CMakeLists.txt, after the "_sanity_" labels are assigned).
set(UNIT_TESTS "")

#
# add_unit_test(<name> SOURCES <src>... [LIBS <lib>...])
#
#  * Builds <name> from SOURCES, linked against UnitTestMain (shared main()),
#    gtest, and LIBS only. Sources must not define main().
#  * Registers the CTest test <name> and adds it to SANITY_TEST_PROGRAMS, so
#    existing CI partitioning and the "_sanity_" label keep working. Call it
#    inside a HEAVYAI_PARTITION block of Tests/CMakeLists.txt.
#  * The "unit" label is added at the end of Tests/CMakeLists.txt, so
#    `ctest -L unit` runs exactly the unit tests.
#
function(add_unit_test name)
  cmake_parse_arguments(UT "" "" "SOURCES;LIBS" ${ARGN})
  if(NOT UT_SOURCES)
    message(FATAL_ERROR "add_unit_test(${name}): SOURCES is required")
  endif()
  foreach(_lib ${UT_LIBS})
    if(_lib IN_LIST UNIT_TEST_FORBIDDEN_LIBS)
      message(FATAL_ERROR
        "add_unit_test(${name}): unit tests must not link '${_lib}'. Link only "
        "the component under test and the layers below it (Tests/Unit/README.md).")
    endif()
  endforeach()

  add_executable(${name} ${UT_SOURCES})
  # Logger and Shared are listed last, in this order: Logger needs Shared's
  # getCurrentStackTrace() without declaring a link dependency on it (the
  # Logger <-> Shared cycle, see #1065), so Shared must follow Logger on the link
  # line. Drop this once StackTrace moves into Logger.
  target_link_libraries(${name} UnitTestMain gtest ${UT_LIBS} Logger Shared
    ${LLVM_LINKER_FLAGS})
  # Positional add_test form: see the comment above ExecuteTestTemporaryTables
  # in Tests/CMakeLists.txt (packed build images).
  add_test(${name} ${name} ${TEST_ARGS})

  set(SANITY_TEST_PROGRAMS ${SANITY_TEST_PROGRAMS} ${name} PARENT_SCOPE)
  set(UNIT_TESTS ${UNIT_TESTS} ${name} PARENT_SCOPE)
endfunction()
