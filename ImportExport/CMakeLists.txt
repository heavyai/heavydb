# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on

if(ENABLE_AWS_S3)
  include_directories(${LibAwsS3_INCLUDE_DIRS})
  list(APPEND IMPORT_EXPORT_LIBRARIES "${LibAwsS3_LIBRARIES}")
  list(APPEND S3Archive ../Archive/S3Archive.cpp)
endif()

if(ENABLE_IMPORT_PARQUET)
  list(APPEND IMPORT_EXPORT_LIBRARIES "${Parquet_LIBRARIES}")
endif()

list(APPEND IMPORT_EXPORT_LIBRARIES muparserx)

set(IMPORT_SOURCES
  Importer.cpp
  ForeignDataImporter.cpp
  DelimitedParserUtils.cpp
  RasterImporter.cpp
  MetadataColumn.cpp
  ExpressionParser.cpp)

set(EXPORT_SOURCES
  QueryExporter.cpp
  QueryExporterCSV.cpp
  QueryExporterGDAL.cpp)

add_library(ImportExport ${IMPORT_SOURCES} ${EXPORT_SOURCES} ${S3Archive})

find_package(XercesC REQUIRED)

target_link_libraries(ImportExport mapd_thrift Logger Shared Catalog DataMgr StringDictionary ${GDAL_LIBRARIES} ${CMAKE_DL_LIBS} XercesC::XercesC ${LibArchive_LIBRARIES} ${IMPORT_EXPORT_LIBRARIES} ${Arrow_LIBRARIES})

if(CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang" AND
   CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 21 AND
   Boost_VERSION EQUAL 108600)
  # Boost 1.86 QVM uses a bare template disambiguator in quat_traits.hpp.
  set_property(SOURCE Importer.cpp APPEND PROPERTY COMPILE_OPTIONS
    -Wno-missing-template-arg-list-after-template-kw)
endif()

add_library(RowToColumn RowToColumnLoader.cpp RowToColumnLoader.h DelimitedParserUtils.cpp DelimitedParserUtils.h)
target_link_libraries(RowToColumn ThriftClient)
add_dependencies(RowToColumn mapd_thrift)

add_executable(StreamImporter StreamImporter.cpp)
target_link_libraries(StreamImporter RowToColumn mapd_thrift Logger Shared ${CMAKE_DL_LIBS} ${Boost_LIBRARIES} ${PROFILER_LIBS})

add_executable(KafkaImporter KafkaImporter.cpp)
target_link_libraries(KafkaImporter RowToColumn mapd_thrift ${RdKafka_LIBRARIES} Logger Shared ${CMAKE_DL_LIBS} ${Boost_LIBRARIES} ${PROFILER_LIBS})

install(TARGETS StreamImporter KafkaImporter DESTINATION bin  COMPONENT "exe")
