# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on

# copy geo samples
install(DIRECTORY ${CMAKE_SOURCE_DIR}/ThirdParty/geo_samples DESTINATION "ThirdParty" COMPONENT "data")
add_custom_target(geo_samples ALL COMMAND ${CMAKE_COMMAND} -E copy_directory "${CMAKE_SOURCE_DIR}/ThirdParty/geo_samples" "${CMAKE_BINARY_DIR}/ThirdParty/geo_samples")
add_dependencies(initheavy geo_samples)

# copy PROJ/GDAL data files from deps
# MAPD_DEPS_PATH is set to CMAKE_BINARY_DIR for builds that don't use it,
# and don't want to see the below warning about it not being set.
if(MAPD_DEPS_PATH AND NOT MAPD_DEPS_PATH STREQUAL CMAKE_BINARY_DIR)
  set(PROJ_DATA_PATH "${MAPD_DEPS_PATH}/share/proj")
  set(GDAL_DATA_PATH "${MAPD_DEPS_PATH}/share/gdal")
elseif(APPLE)
  find_path(PROJ_DATA_PATH NAMES proj.db PATH_SUFFIXES share/proj REQUIRED)
  find_path(GDAL_DATA_PATH NAMES gdalvrt.xsd HINTS "${GDAL_CONFIG_PREFIX}"
    PATH_SUFFIXES share/gdal REQUIRED)
elseif(NOT DEFINED MAPD_DEPS_PATH)
  message(WARNING "MAPD_DEPS_PATH not set. Not copying PROJ/GDAL data files.")
endif()

if(PROJ_DATA_PATH AND GDAL_DATA_PATH)
  message(STATUS "Copying PROJ_DATA from ${PROJ_DATA_PATH}")
  message(STATUS "Copying GDAL_DATA from ${GDAL_DATA_PATH}")
  install(DIRECTORY "${PROJ_DATA_PATH}/" DESTINATION "ThirdParty/proj" COMPONENT "data")
  install(DIRECTORY "${GDAL_DATA_PATH}/" DESTINATION "ThirdParty/gdal" COMPONENT "data")
  add_custom_target(proj-data ALL COMMAND ${CMAKE_COMMAND} -E copy_directory "${PROJ_DATA_PATH}" "${CMAKE_BINARY_DIR}/ThirdParty/proj" VERBATIM)
  add_custom_target(gdal-data ALL COMMAND ${CMAKE_COMMAND} -E copy_directory "${GDAL_DATA_PATH}" "${CMAKE_BINARY_DIR}/ThirdParty/gdal" VERBATIM)
  add_dependencies(initheavy proj-data gdal-data)
endif()


add_library(Geospatial Compression.cpp Types.cpp GDAL.cpp GeosValidation.cpp GeosVersion.cpp H3Shim.cpp)
find_library(H3_LIB h3)
target_link_libraries(Geospatial Shared ${GDAL_LIBRARIES} ${CURL_LIBRARIES} ${GDAL_EXTRA_LIBRARIES} ${H3_LIB})
