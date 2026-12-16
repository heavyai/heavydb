# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2015-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on

##########

########## Settings.

##########

set(EXECUTABLE_OUTPUT_PATH ${CMAKE_CURRENT_BINARY_DIR})
include_directories(${CMAKE_CURRENT_BINARY_DIR})

set(TEST_BASE_PATH "./tmp")
add_definitions("-DBASE_PATH=\"${TEST_BASE_PATH}\"")

file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/Udf/udf_sample.cpp DESTINATION ${CMAKE_BINARY_DIR}/Tests/Udf)

if(ENABLE_CUDA)
  set(MAPD_DEFINITIONS -DHAVE_CUDA)
  if (SUPPRESS_NULL_LOGGER_DEPRECATION_WARNINGS)
    list(APPEND MAPD_DEFINITIONS -DSUPPRESS_NULL_LOGGER_DEPRECATION_WARNINGS)
  endif()
endif()

find_package(absl REQUIRED)
# If ENABLE_AWS_S3=off AwsS3_CURL_SUPPORT will be empty
set(EXECUTE_TEST_LIBS gtest mapd_thrift QueryRunner absl::str_format ${MAPD_LIBRARIES}
  ${CMAKE_DL_LIBS} ${CUDA_LIBRARIES} ${Boost_LIBRARIES} ${ZLIB_LIBRARIES}
  ${AwsS3_CURL_SUPPORT})
set(THRIFT_HANDLER_TEST_LIBRARIES thrift_handler ${EXECUTE_TEST_LIBS})

set(TF_TEST_LIBS ${EXECUTE_TEST_LIBS})
if(ENABLE_SYSTEM_TFS AND ENABLE_GFX_TFS AND ENABLE_RENDERING)
  list(APPEND TF_TEST_LIBS QueryEngineShaderTemplates)
endif()

#parse s3 credentials
file(READ aws/s3client.conf S3CLIENT_CONF)
if("${S3CLIENT_CONF}" MATCHES "AWS_ACCESS_KEY_ID=([^\n]+)")
  set(AWS_ACCESS_KEY_ID "${CMAKE_MATCH_1}")
endif()
if("${S3CLIENT_CONF}" MATCHES "AWS_SECRET_ACCESS_KEY=([^\n]+)")
  set(AWS_SECRET_ACCESS_KEY "${CMAKE_MATCH_1}")
endif()
if("${S3CLIENT_CONF}" MATCHES "AWS_REGION=([^\n]+)")
  set(AWS_REGION "${CMAKE_MATCH_1}")
endif()

set(TEST_ARGS "--gtest_output=xml:../")

add_executable(WideDecimalSumStateTest WideDecimalSumStateTest.cpp)
target_link_libraries(WideDecimalSumStateTest gtest ${CMAKE_THREAD_LIBS_INIT})
add_test(WideDecimalSumStateTest WideDecimalSumStateTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS WideDecimalSumStateTest)
# Keep unavailable public-S3 fixture tests named normally in source, but omit
# them from CTest sanity runs until the fixture access issue is resolved.
string(CONCAT IMPORT_EXPORT_UNAVAILABLE_S3_FILTER
  "-ParquetSpecificS3PublicImportAndSelectTest.WithDebugTimersEnabled:"
  "ImportTest.S3_Regex_path_filter_parquet_match:"
  "ImportTest.S3_Regex_path_filter_parquet_no_match:"
  "ImportTest.S3_One_csv_file:"
  "ImportTest.S3_One_gz_file:"
  "ImportTest.S3_One_bz2_file:"
  "ImportTest.S3_One_tar_with_many_csv_files:"
  "ImportTest.S3_One_tgz_with_many_csv_files:"
  "ImportTest.S3_One_rar_with_many_csv_files:"
  "ImportTest.S3_One_zip_with_many_csv_files:"
  "ImportTest.S3_One_7z_with_many_csv_files:"
  "ImportTest.S3_All_files:"
  "ImportTest.S3_Regex_path_filter_match:"
  "ImportTest.S3_Regex_path_filter_no_match:"
  "*S3PublicImportAndSelectTest.OneInvalidSchema*")
set(RASTER_TABLE_UNAVAILABLE_S3_FILTER "-S3IntegrationTest.Import")

# Partition settings for the sanity_tests.
set(HEAVYAI_PARTITION 0 CACHE STRING "Partition number to build or zero to disable partitioning.")
set(HEAVYAI_MAX_PARTITION 4)
if(${HEAVYAI_PARTITION} LESS 0 OR ${HEAVYAI_PARTITION} GREATER ${HEAVYAI_MAX_PARTITION})
  message(FATAL_ERROR "invalid HEAVYAI_PARTITION ${HEAVYAI_PARTITION}, expected 1-${HEAVYAI_MAX_PARTITION}, or 0 to disable")
endif()
if(${HEAVYAI_PARTITION} GREATER_EQUAL 1 AND ${HEAVYAI_PARTITION} LESS_EQUAL ${HEAVYAI_MAX_PARTITION})
  message(STATUS "Building only sanity tests from partition: ${HEAVYAI_PARTITION} (of ${HEAVYAI_MAX_PARTITION})")
endif()

##########

########## Sanity tests (sanity_tests).

##########

if(${HEAVYAI_PARTITION} EQUAL 0 OR ${HEAVYAI_PARTITION} EQUAL 1)  # Partition 1
list(LENGTH SANITY_TEST_PROGRAMS _P1_START_P)
list(LENGTH SANITY_TESTS _P1_START_T)

##########

add_executable(AlterSystemTest AlterSystemTest.cpp)
target_link_libraries(AlterSystemTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(AlterSystemTest AlterSystemTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS AlterSystemTest)

##########

add_executable(AlterTableDdlTest AlterTableDdlTest.cpp)
target_link_libraries(AlterTableDdlTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(AlterTableDdlTest AlterTableDdlTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS AlterTableDdlTest)

##########

add_executable(ArrayTest ArrayTest.cpp)
target_link_libraries(ArrayTest ${EXECUTE_TEST_LIBS})
add_test(ArrayTest ArrayTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS ArrayTest)

##########

add_executable(BufferMgrTest BufferMgrTest.cpp)
# CudaMgr constructor requires the dependency on QueryEngineCudaTargets and QueryEngine.
if(ENABLE_CUDA)
  add_dependencies(BufferMgrTest QueryEngineCudaTargets)
  target_link_libraries(BufferMgrTest CudaMgr)
endif()
target_link_libraries(BufferMgrTest DataMgr ${EXECUTE_TEST_LIBS})
if(ENABLE_RENDERING)
  target_link_libraries(BufferMgrTest QueryRenderer GfxDriver GfxInterop)
endif()
add_test(BufferMgrTest BufferMgrTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS BufferMgrTest)

##########

add_executable(UnionDictionaryTest UnionDictionaryTest.cpp)
target_link_libraries(UnionDictionaryTest ${EXECUTE_TEST_LIBS})
add_test(UnionDictionaryTest UnionDictionaryTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS UnionDictionaryTest)

##########

add_executable(BumpAllocatorTest BumpAllocatorTest.cpp)
target_link_libraries(BumpAllocatorTest ${EXECUTE_TEST_LIBS})
add_test(BumpAllocatorTest BumpAllocatorTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS BumpAllocatorTest)

##########

add_executable(CardinalityEstimatorTest CardinalityEstimatorTest.cpp)
target_link_libraries(CardinalityEstimatorTest ${EXECUTE_TEST_LIBS})
add_test(CardinalityEstimatorTest CardinalityEstimatorTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS CardinalityEstimatorTest)

##########

add_executable(CachedHashTableTest CachedHashTableTest.cpp)
target_link_libraries(CachedHashTableTest ${EXECUTE_TEST_LIBS})
add_test(CachedHashTableTest CachedHashTableTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS CachedHashTableTest)

##########

add_executable(CachingFileMgrTest CachingFileMgrTest.cpp)
target_link_libraries(CachingFileMgrTest DataMgr ${EXECUTE_TEST_LIBS})
add_test(CachingFileMgrTest CachingFileMgrTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS CachingFileMgrTest)

##########

add_executable(FragmentSkippingTest FragmentSkippingTest.cpp)
target_link_libraries(FragmentSkippingTest ${EXECUTE_TEST_LIBS})
add_test(FragmentSkippingTest FragmentSkippingTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS FragmentSkippingTest)

##########

add_executable(CalciteOptimizeTest CalciteOptimizeTest.cpp)
target_link_libraries(CalciteOptimizeTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(CalciteOptimizeTest CalciteOptimizeTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS CalciteOptimizeTest)

##########

add_executable(CatalogMigrationTest CatalogMigrationTest.cpp)
target_link_libraries(CatalogMigrationTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(CatalogMigrationTest CatalogMigrationTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS CatalogMigrationTest)

##########

add_executable(LazyComparisonTest LazyComparisonTest.cpp)
target_link_libraries(LazyComparisonTest ${EXECUTE_TEST_LIBS})
add_test(LazyComparisonTest LazyComparisonTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS LazyComparisonTest)

##########

add_executable(CodeCacheTest CodeCacheTest.cpp)
target_link_libraries(CodeCacheTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(CodeCacheTest CodeCacheTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS CodeCacheTest)

##########

add_executable(CodeGeneratorTest CodeGeneratorTest.cpp WideDecimalIRTest.cpp)
if(ENABLE_CUDA)
  target_sources(CodeGeneratorTest PRIVATE CachedCubinLoadTest.cpp)
endif()
target_link_libraries(CodeGeneratorTest ${EXECUTE_TEST_LIBS})
add_test(CodeGeneratorTest CodeGeneratorTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS CodeGeneratorTest)

##########

add_executable(ColumnarResultsTest ColumnarResultsTest.cpp ResultSetTestUtils.cpp)
target_link_libraries(ColumnarResultsTest ${EXECUTE_TEST_LIBS})
add_test(ColumnarResultsTest ColumnarResultsTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS ColumnarResultsTest)

##########

add_executable(CommandLineTest CommandLineTest.cpp)
target_link_libraries(CommandLineTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(CommandLineTest CommandLineTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS CommandLineTest)

##########

add_executable(ComputeMetadataTest ComputeMetadataTest.cpp)
target_link_libraries(ComputeMetadataTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(ComputeMetadataTest ComputeMetadataTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS ComputeMetadataTest)

##########

add_executable(ConcurrencyTest ConcurrencyTest.cpp)
target_link_libraries(ConcurrencyTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(ConcurrencyTest ConcurrencyTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS ConcurrencyTest)

##########

add_executable(CorrelatedSubqueryTest CorrelatedSubqueryTest.cpp)
target_link_libraries(CorrelatedSubqueryTest ${EXECUTE_TEST_LIBS})
add_test(CorrelatedSubqueryTest CorrelatedSubqueryTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS CorrelatedSubqueryTest)

##########

add_executable(SysCatalogConcurrencyTest SysCatalogConcurrencyTest.cpp)
target_link_libraries(SysCatalogConcurrencyTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(SysCatalogConcurrencyTest SysCatalogConcurrencyTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS SysCatalogConcurrencyTest)

add_executable(DBHandlerLifecycleTest DBHandlerLifecycleTest.cpp)
target_link_libraries(DBHandlerLifecycleTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(DBHandlerLifecycleTest DBHandlerLifecycleTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS DBHandlerLifecycleTest)

add_executable(CreateAndDropTableDdlTest CreateAndDropTableDdlTest.cpp)
target_link_libraries(CreateAndDropTableDdlTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(CreateAndDropTableDdlTest CreateAndDropTableDdlTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS CreateAndDropTableDdlTest)

find_package(Java REQUIRED COMPONENTS Runtime Development)
set(STATISTICS_TEST_JAR ${CMAKE_BINARY_DIR}/bin/calcite-1.41.0-SNAPSHOT-jar-with-dependencies.jar)
set(STATISTICS_TEST_CLASSES ${CMAKE_CURRENT_BINARY_DIR}/java)
add_custom_command(
  OUTPUT ${STATISTICS_TEST_CLASSES}/com/mapd/calcite/parser/PlannerMetadataProbe.class
  COMMAND ${CMAKE_COMMAND} -E make_directory ${STATISTICS_TEST_CLASSES}
  COMMAND ${Java_JAVAC_EXECUTABLE} -source 8 -target 8
    -cp ${STATISTICS_TEST_JAR} -d ${STATISTICS_TEST_CLASSES}
    ${CMAKE_CURRENT_SOURCE_DIR}/PlannerMetadataProbe.java
  DEPENDS mapd_java_components ${STATISTICS_TEST_JAR} PlannerMetadataProbe.java
  VERBATIM)
add_custom_target(planner_metadata_probe DEPENDS ${STATISTICS_TEST_CLASSES}/com/mapd/calcite/parser/PlannerMetadataProbe.class)
add_executable(TableStatisticsTest TableStatisticsTest.cpp CalciteMetadataTest.cpp)
add_dependencies(TableStatisticsTest planner_metadata_probe)
target_link_libraries(TableStatisticsTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(TableStatisticsTest TableStatisticsTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS TableStatisticsTest)

add_executable(TableConstraintTransactionTest TableConstraintTransactionTest.cpp)
target_link_libraries(TableConstraintTransactionTest ${EXECUTE_TEST_LIBS})
add_test(TableConstraintTransactionTest TableConstraintTransactionTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS TableConstraintTransactionTest)

##########

add_executable(CrossDatabaseQueryTest CrossDatabaseQueryTest.cpp)
target_link_libraries(CrossDatabaseQueryTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(CrossDatabaseQueryTest CrossDatabaseQueryTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS CrossDatabaseQueryTest)

##########

add_executable(CtasUpdateTest CtasUpdateTest.cpp FinalizedDecimalInsertTest.cpp)
target_link_libraries(CtasUpdateTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(CtasUpdateTest CtasUpdateTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS CtasUpdateTest)

##########

if(ENABLE_CUDA)
  # Exercise the host-side jump queue with a private driver double, without GPUs.
  add_executable(JumpBufferQueueTest JumpBufferQueueTest.cpp ../CudaMgr/JumpBufferTransferMgr.cpp)
  target_link_libraries(JumpBufferQueueTest gtest Logger Shared)
  add_test(JumpBufferQueueTest JumpBufferQueueTest ${TEST_ARGS})
  set_tests_properties(JumpBufferQueueTest PROPERTIES TIMEOUT 60)
  list(APPEND SANITY_TEST_PROGRAMS JumpBufferQueueTest)

  add_executable(CudaMgrTest CudaMgrTest.cpp)

  # CudaMgr constructor requires the dependency on QueryEngine.
  # Transitive deps must be listed explicitly for mold (used on aarch64) which
  # does single-pass linking and does not re-scan archives like GNU ld does.
  add_dependencies(CudaMgrTest QueryEngineCudaTargets)
  target_link_libraries(CudaMgrTest CudaMgr gtest DataMgr QueryEngine Geospatial LockMgr ${Parquet_LIBRARIES} ImportExport Parser)
  if(ENABLE_RENDERING)
    target_link_libraries(CudaMgrTest QueryRenderer GfxDriver GfxInterop)
  endif()

  add_test(CudaMgrTest CudaMgrTest ${TEST_ARGS})
  list(APPEND SANITY_TEST_PROGRAMS CudaMgrTest)
endif()

##########

add_executable(DashboardAndCustomExpressionTest DashboardAndCustomExpressionTest.cpp)
target_link_libraries(DashboardAndCustomExpressionTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(DashboardAndCustomExpressionTest DashboardAndCustomExpressionTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS DashboardAndCustomExpressionTest)

##########

add_executable(DataMgrTest DataMgrTest.cpp)
target_link_libraries(DataMgrTest DataMgr ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(DataMgrTest DataMgrTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS DataMgrTest)

##########

add_executable(DataRecyclerTest DataRecyclerTest.cpp)
target_link_libraries(DataRecyclerTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(DataRecyclerTest DataRecyclerTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS DataRecyclerTest)

##########

add_executable(DateTimeUtilsTest Shared/DateTimeUtilsTest.cpp)
target_link_libraries(DateTimeUtilsTest gtest Logger Shared ${LLVM_LINKER_FLAGS})
add_test(DateTimeUtilsTest DateTimeUtilsTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS DateTimeUtilsTest)

add_executable(WideDecimalTest Shared/WideDecimalTest.cpp
                               ${CMAKE_SOURCE_DIR}/QueryEngine/WideDecimalAverage.cpp)
target_link_libraries(WideDecimalTest gtest)
add_test(WideDecimalTest WideDecimalTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS WideDecimalTest)

##########

add_executable(DBObjectPrivilegesTest DBObjectPrivilegesTest.cpp)
target_link_libraries(DBObjectPrivilegesTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(DBObjectPrivilegesTest DBObjectPrivilegesTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS DBObjectPrivilegesTest)

##########

add_executable(DiskCacheQueryTest DiskCacheQueryTest.cpp)
target_link_libraries(DiskCacheQueryTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(DiskCacheQueryTest DiskCacheQueryTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS DiskCacheQueryTest)

##########

add_executable(DumpRestoreTest DumpRestoreTest.cpp)
target_link_libraries(DumpRestoreTest ${EXECUTE_TEST_LIBS})
add_test(DumpRestoreTest DumpRestoreTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS DumpRestoreTest)

##########

add_executable(EncoderTest EncoderTest.cpp)
target_link_libraries(EncoderTest gtest DataMgr Catalog Shared Logger Geospatial LockMgr ${Parquet_LIBRARIES}
    ImportExport Parser)
if(ENABLE_RENDERING)
  target_link_libraries(EncoderTest QueryRenderer GfxDriver GfxInterop)
endif()
add_test(EncoderTest EncoderTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS EncoderTest)

##########

list(LENGTH SANITY_TEST_PROGRAMS _P1_END_P)
list(LENGTH SANITY_TESTS _P1_END_T)
math(EXPR _P1_COUNT_P "${_P1_END_P} - ${_P1_START_P}")
math(EXPR _P1_COUNT_T "${_P1_END_T} - ${_P1_START_T}")
if(_P1_COUNT_P GREATER 0)
  list(SUBLIST SANITY_TEST_PROGRAMS ${_P1_START_P} ${_P1_COUNT_P} _P1_NEW_P)
  list(APPEND PARTITION_1_TEST_PROGRAMS ${_P1_NEW_P})
endif()
if(_P1_COUNT_T GREATER 0)
  list(SUBLIST SANITY_TESTS ${_P1_START_T} ${_P1_COUNT_T} _P1_NEW_T)
  list(APPEND PARTITION_1_TEST_PROGRAMS ${_P1_NEW_T})
endif()
endif()  # Partition 1
if(${HEAVYAI_PARTITION} EQUAL 0 OR ${HEAVYAI_PARTITION} EQUAL 2)  # Partition 2
list(LENGTH SANITY_TEST_PROGRAMS _P2_START_P)
list(LENGTH SANITY_TESTS _P2_START_T)

##########

add_executable(ExecuteTest ExecuteTest.cpp DecimalProductTest.cpp)
if(ENABLE_CUDA)
  target_sources(ExecuteTest PRIVATE PersistentCubinTest.cpp)
endif()
target_link_libraries(ExecuteTest ${EXECUTE_TEST_LIBS})
if(ENABLE_CUDA AND nvcomp_INCLUDE_DIR AND nvcomp_LIBRARY)
  target_compile_definitions(ExecuteTest PRIVATE HAVE_NVCOMP)
endif()
if(ENABLE_CUDA AND nvcomp_cpu_INCLUDE_DIR AND nvcomp_cpu_LIBRARY)
  target_compile_definitions(ExecuteTest PRIVATE HAVE_NVCOMP_GDEFLATE)
endif()
if(nvcomp_cpu_INCLUDE_DIR AND nvcomp_cpu_LIBRARY)
  target_compile_definitions(ExecuteTest PRIVATE HAVE_NVCOMP_GDEFLATE_CPU)
endif()
if(ENABLE_CUDA AND nvcomp_BITCOMP_FOUND)
  target_compile_definitions(ExecuteTest PRIVATE HAVE_NVCOMP_BITCOMP)
endif()
if(ENABLE_TSAN)
  set(_EXECUTE_TEST_TSAN_SHARDS 4)
  math(EXPR _EXECUTE_TEST_TSAN_LAST_SHARD "${_EXECUTE_TEST_TSAN_SHARDS} - 1")
  foreach(_shard RANGE 0 ${_EXECUTE_TEST_TSAN_LAST_SHARD})
    math(EXPR _shard_name_index "${_shard} + 1")
    set(_test_name ExecuteTestTsanShard${_shard_name_index})
    add_test(${_test_name} ExecuteTest ${TEST_ARGS})
    set_tests_properties(${_test_name} PROPERTIES
      ENVIRONMENT "GTEST_TOTAL_SHARDS=${_EXECUTE_TEST_TSAN_SHARDS};GTEST_SHARD_INDEX=${_shard}")
    list(APPEND SANITY_TESTS ${_test_name})
  endforeach()
  list(APPEND SANITY_TEST_BUILD_TARGETS ExecuteTest)
else()
  add_test(ExecuteTest ExecuteTest ${TEST_ARGS})
  list(APPEND SANITY_TEST_PROGRAMS ExecuteTest)
endif()
# Positional add_test form: ctest looks up the binary relative to
# WORKING_DIRECTORY at run time. The NAME ... COMMAND <target> ... form
# resolves <target> to a TARGET_FILE absolute path at configure time,
# which gets baked into CTestTestfile.cmake; that path no longer exists
# once we run from a packed pr-build image (built at /__w/..., run at
# /workspace/...), and ctest reports "Not Run" with an empty command.
add_test(ExecuteTestTemporaryTables ExecuteTest ${TEST_ARGS} "--use-temporary-tables")
add_test(ExecuteTestExecutorResourceMgr ExecuteTest ${TEST_ARGS} "--enable-executor-resource-mgr")
list(APPEND INSANITY_TEST_PROGRAMS ExecuteTest)
list(APPEND INSANITY_TESTS ExecuteTestTemporaryTables)
list(APPEND INSANITY_TESTS ExecuteTestExecutorResourceMgr)

##########

list(LENGTH SANITY_TEST_PROGRAMS _P2_END_P)
list(LENGTH SANITY_TESTS _P2_END_T)
math(EXPR _P2_COUNT_P "${_P2_END_P} - ${_P2_START_P}")
math(EXPR _P2_COUNT_T "${_P2_END_T} - ${_P2_START_T}")
if(_P2_COUNT_P GREATER 0)
  list(SUBLIST SANITY_TEST_PROGRAMS ${_P2_START_P} ${_P2_COUNT_P} _P2_NEW_P)
  list(APPEND PARTITION_2_TEST_PROGRAMS ${_P2_NEW_P})
endif()
if(_P2_COUNT_T GREATER 0)
  list(SUBLIST SANITY_TESTS ${_P2_START_T} ${_P2_COUNT_T} _P2_NEW_T)
  list(APPEND PARTITION_2_TEST_PROGRAMS ${_P2_NEW_T})
endif()
endif()  # Partition 2
if(${HEAVYAI_PARTITION} EQUAL 0 OR ${HEAVYAI_PARTITION} EQUAL 3)  # Partition 3
list(LENGTH SANITY_TEST_PROGRAMS _P3_START_P)
list(LENGTH SANITY_TESTS _P3_START_T)

##########

add_executable(ExecutorResourceMgrTest ExecutorResourceMgrTest.cpp)
# Linking in EXECUTE_TEST_LIBS is a hacky solution, but this test has a lot of circular deps.
target_link_libraries(ExecutorResourceMgrTest ${EXECUTE_TEST_LIBS} ${EXECUTE_TEST_LIBS})
add_test(ExecutorResourceMgrTest ExecutorResourceMgrTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS ExecutorResourceMgrTest)

##########

add_executable(ExplainTest ExplainTest.cpp)
target_link_libraries(ExplainTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(ExplainTest ExplainTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS ExplainTest)

##########

add_executable(FileMgrTest FileMgrTest.cpp)
target_link_libraries(FileMgrTest DataMgr ${EXECUTE_TEST_LIBS})
if(nvcomp_cpu_INCLUDE_DIR AND nvcomp_cpu_LIBRARY)
  target_compile_definitions(FileMgrTest PRIVATE HAVE_NVCOMP_GDEFLATE)
endif()
if(ENABLE_CUDA AND nvcomp_BITCOMP_FOUND)
  target_compile_definitions(FileMgrTest PRIVATE HAVE_NVCOMP_BITCOMP)
endif()
add_test(FileMgrTest FileMgrTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS FileMgrTest)

add_executable(SqliteConnectorTest SqliteConnectorTest.cpp)
target_link_libraries(SqliteConnectorTest ${EXECUTE_TEST_LIBS})
add_test(SqliteConnectorTest SqliteConnectorTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS SqliteConnectorTest)

##########

add_executable(FilePathWhitelistTest FilePathWhitelistTest.cpp)
target_link_libraries(FilePathWhitelistTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(FilePathWhitelistTest FilePathWhitelistTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS FilePathWhitelistTest)

##########

add_executable(ForeignServerDdlTest ForeignServerDdlTest.cpp)
target_link_libraries(ForeignServerDdlTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(ForeignServerDdlTest ForeignServerDdlTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS ForeignServerDdlTest)

##########

add_executable(ForeignStorageCacheTest ForeignStorageCacheTest.cpp)
target_link_libraries(ForeignStorageCacheTest gtest ${MAPD_LIBRARIES}
  ${AwsS3_CURL_SUPPORT})
add_test(ForeignStorageCacheTest ForeignStorageCacheTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS ForeignStorageCacheTest)

##########

add_executable(ForeignTableDmlTest ForeignTableDmlTest.cpp)
target_link_libraries(ForeignTableDmlTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(ForeignTableDmlTest ForeignTableDmlTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS ForeignTableDmlTest)

##########

add_executable(ForeignDataWrapperUnitTest ForeignDataWrapperUnitTest.cpp)
target_link_libraries(ForeignDataWrapperUnitTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(ForeignDataWrapperUnitTest ForeignDataWrapperUnitTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS ForeignDataWrapperUnitTest)

##########

add_executable(FromTableReorderingTest FromTableReorderingTest.cpp)
target_link_libraries(FromTableReorderingTest ${EXECUTE_TEST_LIBS})
add_test(FromTableReorderingTest FromTableReorderingTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS FromTableReorderingTest)

##########

add_executable(GeospatialTest GeospatialTest.cpp)
target_link_libraries(GeospatialTest ${EXECUTE_TEST_LIBS})
add_test(GeospatialTest GeospatialTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS GeospatialTest)

##########

add_executable(GeoTypesTest Geospatial/GeoTypesTest.cpp)
target_link_libraries(GeoTypesTest gtest Logger Shared Geospatial ${OPENSSL_LIBRARIES})
if (NOT USE_ALTERNATE_LINKER STREQUAL "mold")
  # Libraries are just out-of-order in the link.txt file which mold can handle.
  target_link_libraries(GeoTypesTest ${GDAL_LIBRARIES})
endif()
add_test(GeoTypesTest GeoTypesTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS GeoTypesTest)

##########

if(ENABLE_CUDA)
  add_executable(GpuSharedMemoryTest GpuSharedMemoryTest.cpp ResultSetTestUtils.cpp)
  target_link_libraries(GpuSharedMemoryTest ${EXECUTE_TEST_LIBS})
  add_test(GpuSharedMemoryTest GpuSharedMemoryTest ${TEST_ARGS})
  list(APPEND SANITY_TEST_PROGRAMS GpuSharedMemoryTest)
endif()

##########

add_executable(GroupByTest GroupByTest.cpp)
target_link_libraries(GroupByTest ${EXECUTE_TEST_LIBS})
add_test(GroupByTest GroupByTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS GroupByTest)

##########

add_executable(ImportExportTest ImportExportTest.cpp)
target_link_libraries(ImportExportTest gtest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(ImportExportTest
         ImportExportTest
         ${TEST_ARGS}
         "--gtest_filter=${IMPORT_EXPORT_UNAVAILABLE_S3_FILTER}")
list(APPEND SANITY_TEST_PROGRAMS ImportExportTest)

##########

add_executable(JoinHashTableTest JoinHashTableTest.cpp)
target_link_libraries(JoinHashTableTest ${EXECUTE_TEST_LIBS})
add_test(JoinHashTableTest JoinHashTableTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS JoinHashTableTest)

##########

add_executable(JSONTest JSONTest.cpp)
add_dependencies(JSONTest system_dashboard_data)
target_link_libraries(JSONTest gtest Logger Shared)
add_test(JSONTest JSONTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS JSONTest)

##########

if(ENABLE_CUDA)
  foreach(bench IN ITEMS JumpBufferBenchmark DeviceToDeviceBenchmark)
    add_executable(${bench} ${bench}/${bench}.cpp)
    # CudaMgr needs QueryEngine. Keep its transitive dependencies for static linkers.
    add_dependencies(${bench} QueryEngineCudaTargets)
    target_link_libraries(${bench} benchmark::benchmark CudaMgr gtest DataMgr QueryEngine Geospatial LockMgr ${Parquet_LIBRARIES} ImportExport Parser)
    if(ENABLE_RENDERING)
      target_link_libraries(${bench} QueryRenderer GfxDriver GfxInterop)
    endif()
    list(APPEND CUDA_BENCHMARK_PROGRAMS ${bench})
  endforeach()
endif()

##########

add_executable(LlmTransformIntegrationTest LlmTransform/LlmTransformIntegrationTest.cpp)
target_link_libraries(LlmTransformIntegrationTest gtest Logger Shared mapd_thrift ThriftClient)

##########

add_executable(LoadTableTest LoadTableTest.cpp)
target_link_libraries(LoadTableTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(LoadTableTest LoadTableTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS LoadTableTest)

##########

add_executable(MigrationMgrTest MigrationMgrTest.cpp)
target_link_libraries(MigrationMgrTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(MigrationMgrTest MigrationMgrTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS MigrationMgrTest)

##########

if(ENABLE_SYSTEM_TFS)
  if (ENABLE_ML_ONEDAL_TFS OR ENABLE_ML_MLPACK_TFS)
    add_executable(MLFunctionsTest MLFunctionsTest.cpp)
    target_include_directories(MLFunctionsTest PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/../QueryEngine/gen-cpp/ShaderTemplates)
    target_link_libraries(MLFunctionsTest ${TF_TEST_LIBS})
    add_test(MLFunctionsTest MLFunctionsTest ${TEST_ARGS})
    list(APPEND SANITY_TEST_PROGRAMS MLFunctionsTest)
  endif()
endif()

##########

if(ENABLE_SYSTEM_TFS)
  if (ENABLE_TORCH_TFS)
    add_executable(TorchTableFunctionsTest TorchTableFunctionsTest.cpp)
    add_dependencies(TorchTableFunctionsTest TorchTableFunctions TestRuntimeLib RuntimeLibTestTableFunctions)
    target_link_libraries(TorchTableFunctionsTest ${EXECUTE_TEST_LIBS})
    add_test(TorchTableFunctionsTest ${TEST_ARGS})
    list(APPEND SANITY_TEST_PROGRAMS TorchTableFunctionsTest)
  endif()
endif()

##########

add_executable(OmniSQLCommandTest OmniSQLCommandTest.cpp)
target_link_libraries(OmniSQLCommandTest gtest Logger Shared ${Boost_LIBRARIES} mapd_thrift)
add_test(OmniSQLCommandTest OmniSQLCommandTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS OmniSQLCommandTest)

##########

add_executable(OmniSQLUtilitiesTest OmniSQLUtilitiesTest.cpp)
target_link_libraries(OmniSQLUtilitiesTest gtest ${Boost_LIBRARIES})
add_test(OmniSQLUtilitiesTest OmniSQLUtilitiesTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS OmniSQLUtilitiesTest)

##########

list(LENGTH SANITY_TEST_PROGRAMS _P3_END_P)
list(LENGTH SANITY_TESTS _P3_END_T)
math(EXPR _P3_COUNT_P "${_P3_END_P} - ${_P3_START_P}")
math(EXPR _P3_COUNT_T "${_P3_END_T} - ${_P3_START_T}")
if(_P3_COUNT_P GREATER 0)
  list(SUBLIST SANITY_TEST_PROGRAMS ${_P3_START_P} ${_P3_COUNT_P} _P3_NEW_P)
  list(APPEND PARTITION_3_TEST_PROGRAMS ${_P3_NEW_P})
endif()
if(_P3_COUNT_T GREATER 0)
  list(SUBLIST SANITY_TESTS ${_P3_START_T} ${_P3_COUNT_T} _P3_NEW_T)
  list(APPEND PARTITION_3_TEST_PROGRAMS ${_P3_NEW_T})
endif()
endif()  # Partition 3
if(${HEAVYAI_PARTITION} EQUAL 0 OR ${HEAVYAI_PARTITION} EQUAL 4)  # Partition 4
list(LENGTH SANITY_TEST_PROGRAMS _P4_START_P)
list(LENGTH SANITY_TESTS _P4_START_T)

##########

add_executable(OverlapsJoinTest GeospatialJoinTest.cpp)
target_link_libraries(OverlapsJoinTest ${EXECUTE_TEST_LIBS})
add_test(OverlapsJoinTest OverlapsJoinTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS OverlapsJoinTest)

##########

add_executable(ParallelExecutorsTest ParallelExecutorsTest.cpp)
target_link_libraries(ParallelExecutorsTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(ParallelExecutorsTest ParallelExecutorsTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS ParallelExecutorsTest)
add_test(ParallelExecutorsResourceMgrTest ParallelExecutorsTest ${TEST_ARGS} "--enable-executor-resource-mgr")
list(APPEND SANITY_TESTS ParallelExecutorsResourceMgrTest)

##########

add_executable(PersistentStorageTest PersistentStorageTest.cpp)
target_link_libraries(PersistentStorageTest gtest ${MAPD_LIBRARIES} ${CURL_LIBRARY})
if(ENABLE_CUDA AND nvcomp_BITCOMP_FOUND)
  target_compile_definitions(PersistentStorageTest PRIVATE HAVE_NVCOMP_BITCOMP)
endif()
add_test(PersistentStorageTest PersistentStorageTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS PersistentStorageTest)

##########

add_executable(PkiEncryptorTest PkiEncryptorTest.cpp)
target_link_libraries(PkiEncryptorTest gtest Logger Shared)
add_test(PkiEncryptorTest PkiEncryptorTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS PkiEncryptorTest)

##########

add_executable(ReadOnlyTest ReadOnlyTest.cpp)
target_link_libraries(ReadOnlyTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(ReadOnlyTest ReadOnlyTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS ReadOnlyTest)

##########

# RelScanTree lives in ExecuteRenderInterface, which is only built when rendering is
# enabled, but RelScanTree.{h,cpp} depend on nothing beyond QueryEngine/RelAlgDag.h.
# Compile that one translation unit directly in a non-render build so this test is not
# confined to the render CI job (which configures with ENABLE_TESTS=OFF). When
# rendering is on, link the library instead: ExecuteRenderInterface is in
# MAPD_LIBRARIES then, and compiling the source in as well would offer the linker two
# definitions. Name the library explicitly even so, because mold (used on aarch64 and
# in the render builds) links in a single pass and does not re-scan archives.
if(ENABLE_RENDERING)
  add_executable(RelScanTreeTest RelScanTreeTest.cpp)
  target_link_libraries(RelScanTreeTest ExecuteRenderInterface ${THRIFT_HANDLER_TEST_LIBRARIES})
else()
  add_executable(RelScanTreeTest RelScanTreeTest.cpp
    ${CMAKE_SOURCE_DIR}/ExecuteRenderInterface/RenderQueryUtils/RelScanTree.cpp)
  target_link_libraries(RelScanTreeTest ${THRIFT_HANDLER_TEST_LIBRARIES})
endif()
add_test(RelScanTreeTest RelScanTreeTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS RelScanTreeTest)

##########

add_executable(ResultSetBaselineRadixSortTest ResultSetBaselineRadixSortTest.cpp ResultSetTestUtils.cpp)
target_link_libraries(ResultSetBaselineRadixSortTest ${EXECUTE_TEST_LIBS})
add_test(ResultSetBaselineRadixSortTest ResultSetBaselineRadixSortTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS ResultSetBaselineRadixSortTest)

##########

add_executable(ResultSetTest ResultSetTest.cpp ResultSetTestUtils.cpp)
target_link_libraries(ResultSetTest ${EXECUTE_TEST_LIBS})
add_test(ResultSetTest ResultSetTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS ResultSetTest)

##########

if(ENABLE_SYSTEM_TFS)
  if(ENABLE_RF_PROP_TFS)
    add_executable(RFPropTableFunctionsTest SystemTableFunctions/RFPropTableFunctionsTest.cpp)
    target_link_libraries(RFPropTableFunctionsTest ${EXECUTE_TEST_LIBS})
    add_test(RFPropTableFunctionsTest RFPropTableFunctionsTest ${TEST_ARGS})
    list(APPEND SANITY_TEST_PROGRAMS RFPropTableFunctionsTest)
  endif()
endif()

##########

add_executable(RuntimeInterruptTest RuntimeInterruptTest.cpp)
target_link_libraries(RuntimeInterruptTest ${EXECUTE_TEST_LIBS})
add_test(RuntimeInterruptTest RuntimeInterruptTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS RuntimeInterruptTest)

##########

add_executable(ShardedTableEpochConsistencyTest ShardedTableEpochConsistencyTest.cpp)
target_link_libraries(ShardedTableEpochConsistencyTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(ShardedTableEpochConsistencyTest ShardedTableEpochConsistencyTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS ShardedTableEpochConsistencyTest)

##########

add_executable(ShowCommandsDdlTest ShowCommandsDdlTest.cpp)
target_link_libraries(ShowCommandsDdlTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(ShowCommandsDdlTest ShowCommandsDdlTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS ShowCommandsDdlTest)

##########

add_executable(SQLHintTest SQLHintTest.cpp)
target_link_libraries(SQLHintTest ${EXECUTE_TEST_LIBS})
add_test(SQLHintTest SQLHintTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS SQLHintTest)

##########

add_executable(SpecialCharsTest SpecialCharsTest.cpp)
target_link_libraries(SpecialCharsTest ${EXECUTE_TEST_LIBS})
add_test(SpecialCharsTest SpecialCharsTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS SpecialCharsTest)

##########

add_executable(StorageTest StorageTest.cpp PopulateTableRandom.cpp ScanTable.cpp)
target_link_libraries(StorageTest gtest ${EXECUTE_TEST_LIBS})
add_test(StorageTest StorageTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS StorageTest)

##########

add_executable(StringDictionaryTest StringDictionaryTest.cpp)
if (CPR_FOUND)
  target_link_libraries(StringDictionaryTest gtest mapd_thrift StringDictionary StringOps Logger Utils
    $<$<AND:$<CXX_COMPILER_ID:GNU>,$<VERSION_LESS:$<CXX_COMPILER_VERSION>,9.0>>:stdc++fs>
    ${Boost_LIBRARIES} ${CPR_LIBRARY} ${CURL_LIBRARIES} ${ZLIB_LIBRARIES} ${CMAKE_DL_LIBS})
else()
  target_link_libraries(StringDictionaryTest gtest mapd_thrift StringDictionary Logger Utils
    $<$<AND:$<CXX_COMPILER_ID:GNU>,$<VERSION_LESS:$<CXX_COMPILER_VERSION>,9.0>>:stdc++fs>
    ${Boost_LIBRARIES} ${ZLIB_LIBRARIES} ${CMAKE_DL_LIBS})
endif()

if(ENABLE_TSAN)
  add_test(StringDictionaryTest StringDictionaryTest ${TEST_ARGS} "--string-dictionary-size=10000")
else()
  add_test(StringDictionaryTest StringDictionaryTest ${TEST_ARGS})
endif()
list(APPEND SANITY_TEST_PROGRAMS StringDictionaryTest)

if(ENABLE_TSAN)
  add_test(StringDictionaryHashTest StringDictionaryTest ${TEST_ARGS} "--enable-string-dict-hash-cache" "--string-dictionary-size=10000")
else()
  add_test(StringDictionaryHashTest StringDictionaryTest ${TEST_ARGS} "--enable-string-dict-hash-cache")
endif()
list(APPEND SANITY_TESTS StringDictionaryHashTest)

##########

add_executable(StringFunctionsTest StringFunctionsTest.cpp)
target_link_libraries(StringFunctionsTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(StringFunctionsTest StringFunctionsTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS StringFunctionsTest)

##########

if(ENABLE_SYSTEM_TFS)
  add_executable(SystemTableFunctionsTest SystemTableFunctionsTest.cpp)
  target_include_directories(SystemTableFunctionsTest PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/../QueryEngine/gen-cpp/ShaderTemplates)
  target_link_libraries(SystemTableFunctionsTest ${TF_TEST_LIBS})
  add_test(SystemTableFunctionsTest SystemTableFunctionsTest ${TEST_ARGS})
  list(APPEND SANITY_TEST_PROGRAMS SystemTableFunctionsTest)
endif()

##########

add_executable(TableFunctionsTest TableFunctionsTest.cpp)
if(ENABLE_RUNTIME_LIBS)
  add_dependencies(TableFunctionsTest TestRuntimeLib RuntimeLibTestTableFunctions)
endif()
target_include_directories(TableFunctionsTest PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/../QueryEngine/gen-cpp/ShaderTemplates)
target_link_libraries(TableFunctionsTest ${TF_TEST_LIBS})
add_test(TableFunctionsTest TableFunctionsTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS TableFunctionsTest)

##########

add_executable(ThreadingTest Shared/ThreadingTest.cpp)
target_link_libraries(ThreadingTest ${CMAKE_DL_LIBS} gtest Logger Shared ${LLVM_LINKER_FLAGS} ${TBB_LIBRARIES})
add_test(ThreadingTest ThreadingTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS ThreadingTest)

##########

add_executable(ThreadingTestSTD Shared/ThreadingTest.cpp)
target_compile_options(ThreadingTestSTD PRIVATE -UENABLE_TBB -DENABLE_TBB=0)
target_link_libraries(ThreadingTestSTD gtest Logger Shared ${LLVM_LINKER_FLAGS} ${CMAKE_DL_LIBS})
add_test(ThreadingTestSTD ThreadingTestSTD ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS ThreadingTestSTD)

##########

add_executable(TokenCompletionHintsTest TokenCompletionHintsTest.cpp)
target_link_libraries(TokenCompletionHintsTest token_completion_hints gtest mapd_thrift Logger Shared ${Boost_LIBRARIES} ${CMAKE_DL_LIBS})
add_test(TokenCompletionHintsTest TokenCompletionHintsTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS TokenCompletionHintsTest)

##########

add_executable(TopKTest TopKTest.cpp)
target_link_libraries(TopKTest ${EXECUTE_TEST_LIBS})
add_test(TopKTest TopKTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS TopKTest)

##########

add_executable(UdfTest UdfTest.cpp)
target_link_libraries(UdfTest gtest UdfCompiler ${EXECUTE_TEST_LIBS})
add_test(UdfTest UdfTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS UdfTest)

##########

add_executable(UpdateMetadataTest UpdateMetadataTest.cpp)
target_link_libraries(UpdateMetadataTest ${EXECUTE_TEST_LIBS})
add_test(UpdateMetadataTest UpdateMetadataTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS UpdateMetadataTest)

##########

add_executable(UpdelStorageTest UpdelStorageTest.cpp)
target_link_libraries(UpdelStorageTest gtest ${EXECUTE_TEST_LIBS})
add_test(UpdelStorageTest UpdelStorageTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS UpdelStorageTest)

##########

add_executable(UserMappingDdlTest UserMappingDdlTest.cpp)
target_link_libraries(UserMappingDdlTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(UserMappingDdlTest UserMappingDdlTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS UserMappingDdlTest)

add_executable(RasterTableTests RasterTableTests.cpp)
target_link_libraries(RasterTableTests ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(RasterTableTests
         RasterTableTests
         ${TEST_ARGS}
         "--gtest_filter=${RASTER_TABLE_UNAVAILABLE_S3_FILTER}")
list(APPEND SANITY_TEST_PROGRAMS RasterTableTests)

##########

add_executable(SessionsStoreTest SessionsStoreTest.cpp)
target_link_libraries(SessionsStoreTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(SessionsStoreTest SessionsStoreTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS SessionsStoreTest)

##########

list(LENGTH SANITY_TEST_PROGRAMS _P4_END_P)
list(LENGTH SANITY_TESTS _P4_END_T)
math(EXPR _P4_COUNT_P "${_P4_END_P} - ${_P4_START_P}")
math(EXPR _P4_COUNT_T "${_P4_END_T} - ${_P4_START_T}")
if(_P4_COUNT_P GREATER 0)
  list(SUBLIST SANITY_TEST_PROGRAMS ${_P4_START_P} ${_P4_COUNT_P} _P4_NEW_P)
  list(APPEND PARTITION_4_TEST_PROGRAMS ${_P4_NEW_P})
endif()
if(_P4_COUNT_T GREATER 0)
  list(SUBLIST SANITY_TESTS ${_P4_START_T} ${_P4_COUNT_T} _P4_NEW_T)
  list(APPEND PARTITION_4_TEST_PROGRAMS ${_P4_NEW_T})
endif()
endif()  # Partition 4

##########

########## Other Insanity Tests

##########

find_library(URIPARSER_LIBRARY uriparser REQUIRED)
add_executable(FinalizedDecimalArrowTest FinalizedDecimalArrowTest.cpp)
target_link_libraries(FinalizedDecimalArrowTest gtest ${Arrow_LIBRARIES} ${URIPARSER_LIBRARY} ${ZLIB_LIBRARIES})
if(ZSTD_LIBRARY)
  target_link_libraries(FinalizedDecimalArrowTest ${ZSTD_LIBRARY})
endif()
add_test(FinalizedDecimalArrowTest FinalizedDecimalArrowTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS FinalizedDecimalArrowTest)

add_executable(ArrowIpcIntegrationTest ArrowIpcIntegrationTest.cpp)
target_link_libraries(ArrowIpcIntegrationTest gtest absl::str_format ThriftClient mapd_thrift Logger Shared ${Arrow_LIBRARIES} ${CUDA_LIBRARIES} ${URIPARSER_LIBRARY})
set(_arrow_ipc_server
    ${CMAKE_COMMAND} -E env
    BUILD_DIR=${CMAKE_BINARY_DIR}
    DATA=Tests/tmp
    BINARY=Tests/ArrowIpcIntegrationTest
    ${CMAKE_SOURCE_DIR}/scripts/ci/run_server.sh)
add_test(NAME ArrowIpcIntegrationTest COMMAND ${_arrow_ipc_server})
add_test(NAME ArrowIpcIntegrationTestAccelerationFlags
         COMMAND ${_arrow_ipc_server}
                 --enable-result-reduction-pipeline=true
                 --enable-deferred-lazy-fetch=true
                 --enable-partitioned-baseline-gpu-reduction=true)
# Both clients start a server on the same ports and use the same test catalog.
set_tests_properties(ArrowIpcIntegrationTest ArrowIpcIntegrationTestAccelerationFlags
                     PROPERTIES RESOURCE_LOCK heavydb_server)

# Standalone builds without the native planner-budget forwarding need a
# positive Calcite budget for the experimental lookup rule.
function(add_lookup_domain_test name rewrites budget client_args)
  add_test(NAME ${name} COMMAND ${CMAKE_COMMAND} -E env
           BUILD_DIR=${CMAKE_BINARY_DIR} DATA=Tests/tmp
           JAVA_TOOL_OPTIONS=-Dheavydb.maxProjectedRowsPerDevice=${budget}
           "CLIENT_CMD=python3 '${CMAKE_SOURCE_DIR}/Tests/LookupDomainServerTest.py' ${client_args}"
           ${CMAKE_SOURCE_DIR}/scripts/ci/run_server.sh
           --cpu-only --enable-experimental-query-rewrites=${rewrites}
           --trust-unenforced-table-constraints=true --enable-watchdog=false
           --watchdog-max-projected-rows-per-device=${budget})
  set_tests_properties(${name} PROPERTIES RESOURCE_LOCK heavydb_server)
endfunction()
add_lookup_domain_test(LookupDomainServerTest true 128000000 "--rewrites")
add_lookup_domain_test(LookupDomainServerTestZero true 0 "--rewrites --zero-budget")
add_lookup_domain_test(LookupDomainServerTestDisabled false 128000000 "")

##########

add_executable(MultiInstanceTest MultiInstanceTest.cpp)
target_link_libraries(MultiInstanceTest gtest ${MAPD_LIBRARIES} ${CURL_LIBRARIES})
add_dependencies(MultiInstanceTest thrift_gen)
add_dependencies(MultiInstanceTest heavydb) # test invokes heavydb bin directly
add_dependencies(MultiInstanceTest mapd_java_components)
add_test(MultiInstanceTest MultiInstanceTest ${TEST_ARGS})
list(APPEND INSANITY_TEST_PROGRAMS MultiInstanceTest)

##########

if(ENABLE_AWS_S3)
  add_executable(S3SelectClientTest S3SelectClientTest.cpp)
  target_link_libraries(S3SelectClientTest ${EXECUTE_TEST_LIBS})
  add_test(S3SelectClientTest S3SelectClientTest ${TEST_ARGS})
  list(APPEND INSANITY_TEST_PROGRAMS S3SelectClientTest)
endif()

##########

########## Other tests (non-sanity_tests).

##########

add_executable(CtasIntegrationTest CtasIntegrationTest.cpp)
target_link_libraries(CtasIntegrationTest gtest Logger Shared mapd_thrift ThriftClient ${LLVM_LINKER_FLAGS})


##########

add_executable(DotProductBenchmark DotProductBenchmark.cpp)
target_link_libraries(DotProductBenchmark benchmark ${EXECUTE_TEST_LIBS})

##########

add_executable(GeospatialBenchmark GeospatialBenchmark.cpp)
target_link_libraries(GeospatialBenchmark benchmark ${EXECUTE_TEST_LIBS})

##########

add_executable(QuantileCpuTest Quantile/QuantileCpuTest.cpp)
target_link_libraries(QuantileCpuTest gtest ${MAPD_LIBRARIES} ${ZLIB_LIBRARIES})

##########

add_executable(RunQueryLoop RunQueryLoop.cpp)
target_link_libraries(RunQueryLoop ${EXECUTE_TEST_LIBS} rg3_bcrypt)
# RunQueryLoop is a benchmark/helper binary requiring a storage path and SQL query;
# it is built by all_tests, but it is not a self-contained CTest test.


##########

add_executable(StoragePerfTest StoragePerfTest.cpp PopulateTableRandom.cpp ScanTable.cpp)
target_link_libraries(StoragePerfTest gtest ${EXECUTE_TEST_LIBS})
add_test(StoragePerfTest StoragePerfTest ${TEST_ARGS})

##########

add_executable(StringDictionaryBenchmark StringDictionaryBenchmark.cpp)
target_link_libraries(StringDictionaryBenchmark benchmark gtest mapd_thrift StringDictionary StringOps Logger Utils
  $<$<AND:$<CXX_COMPILER_ID:GNU>,$<VERSION_LESS:$<CXX_COMPILER_VERSION>,9.0>>:stdc++fs>
  ${Boost_LIBRARIES} ${CPR_LIBRARY} ${CURL_LIBRARIES} ${ZLIB_LIBRARIES})

##########

add_executable(StringTransformTest StringTransformTest.cpp)
target_link_libraries(StringTransformTest Logger Shared gtest ${Boost_LIBRARIES})
add_test(StringTransformTest StringTransformTest ${TEST_ARGS})

##########

add_executable(TableUpdateDeleteBenchmark TableUpdateDeleteBenchmark.cpp)
target_link_libraries(TableUpdateDeleteBenchmark benchmark ${EXECUTE_TEST_LIBS})

##########

add_executable(OneDALBenchmark OneDALBenchmark.cpp)
target_link_libraries(OneDALBenchmark benchmark ${EXECUTE_TEST_LIBS})

##########

add_executable(UtilTest UtilTest.cpp)
target_link_libraries(UtilTest Utils gtest Logger Shared ${Boost_LIBRARIES})
add_test(UtilTest UtilTest ${TEST_ARGS})

##########

add_executable(ValidationQueryTest ValidationQueryTest.cpp)
target_link_libraries(ValidationQueryTest ${THRIFT_HANDLER_TEST_LIBRARIES})
add_test(ValidationQueryTest ValidationQueryTest ${TEST_ARGS})
list(APPEND SANITY_TEST_PROGRAMS ValidationQueryTest)

##########

########## Build targets.

##########

add_custom_target(clean-unit-tests-tmp-dir
    COMMAND rm -rf ${TEST_BASE_PATH}
    USES_TERMINAL)
add_dependencies(clean-all clean-unit-tests-tmp-dir)

add_custom_target(init_test_dir
    COMMAND mkdir -p ${TEST_BASE_PATH}
    COMMAND initheavy -f ${TEST_BASE_PATH} || exit 0
    USES_TERMINAL)

if (ENABLE_INIT_DIR)
  foreach(PROGRAM ${SANITY_TEST_PROGRAMS} ${SANITY_TEST_BUILD_TARGETS} ${INSANITY_TEST_PROGRAMS})
    add_dependencies(${PROGRAM} init_test_dir)
  endforeach()
endif()

list(APPEND SANITY_TESTS ${SANITY_TEST_PROGRAMS})
list(APPEND SANITY_TEST_BUILD_TARGETS ${SANITY_TEST_PROGRAMS})
set_tests_properties(${SANITY_TESTS} PROPERTIES LABELS "_sanity_")
# Also tag each test with its partition number so a HEAVYAI_PARTITION=0 build
# (which compiles all four partitions' tests) can still be run partition-by-
# partition at test time via ctest --label-regex "_partitionN_".
foreach(_n RANGE 1 ${HEAVYAI_MAX_PARTITION})
  if(PARTITION_${_n}_TEST_PROGRAMS)
    set_property(TEST ${PARTITION_${_n}_TEST_PROGRAMS} APPEND PROPERTY LABELS "_partition${_n}_")
  endif()
endforeach()

add_custom_target(sanity_tests_build_only DEPENDS init_test_dir ${SANITY_TEST_BUILD_TARGETS})

add_custom_target(sanity_tests
    COMMAND env AWS_REGION=${AWS_REGION}
                AWS_ACCESS_KEY_ID=${AWS_ACCESS_KEY_ID}
                AWS_SECRET_ACCESS_KEY=${AWS_SECRET_ACCESS_KEY}
                ${CMAKE_CTEST_COMMAND} --verbose --label-regex "_sanity_"
    DEPENDS init_test_dir ${SANITY_TEST_BUILD_TARGETS}
    USES_TERMINAL)

if(${HEAVYAI_PARTITION} EQUAL 0 OR ${HEAVYAI_PARTITION} EQUAL 1)  # Partition 1

set_tests_properties(${INSANITY_TESTS} PROPERTIES LABELS "_insanity_")

add_custom_target(insanity_tests
    COMMAND env AWS_REGION=${AWS_REGION}
                AWS_ACCESS_KEY_ID=${AWS_ACCESS_KEY_ID}
                AWS_SECRET_ACCESS_KEY=${AWS_SECRET_ACCESS_KEY}
                ${CMAKE_CTEST_COMMAND} --verbose --label-regex "\"_sanity_|_insanity_\""
    DEPENDS init_test_dir ${SANITY_TEST_BUILD_TARGETS} ${INSANITY_TEST_PROGRAMS}
    USES_TERMINAL)

endif()  # Partition 1

set(ALL_TEST_EXTRA_PROGRAMS
    ArrowIpcIntegrationTest
    UtilTest
    RunQueryLoop
    StringTransformTest
    StoragePerfTest)
foreach(_all_test_optional_target StringDictionaryTest MultiInstanceTest)
  if(TARGET ${_all_test_optional_target})
    list(APPEND ALL_TEST_EXTRA_PROGRAMS ${_all_test_optional_target})
  endif()
endforeach()
list(APPEND ALL_TEST_EXTRA_PROGRAMS ${CUDA_BENCHMARK_PROGRAMS})

add_custom_target(all_tests
    COMMAND env AWS_REGION=${AWS_REGION}
                AWS_ACCESS_KEY_ID=${AWS_ACCESS_KEY_ID}
                AWS_SECRET_ACCESS_KEY=${AWS_SECRET_ACCESS_KEY}
                ${CMAKE_CTEST_COMMAND} --verbose
    DEPENDS init_test_dir ${SANITY_TEST_PROGRAMS} ${INSANITY_TEST_PROGRAMS} ${ALL_TEST_EXTRA_PROGRAMS}
    USES_TERMINAL)

add_custom_target(storage_perf_tests
    COMMAND ${CMAKE_CTEST_COMMAND} --verbose --tests-regex "\"(StoragePerfTest)\""
    DEPENDS init_test_dir StoragePerfTest)

add_custom_target(topk_tests
    COMMAND ${CMAKE_CTEST_COMMAND} --verbose --tests-regex "\"(TopKTest)\""
    DEPENDS init_test_dir TopKTest)
