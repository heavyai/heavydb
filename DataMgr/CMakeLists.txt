# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2014-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-unused-result")

set(datamgr_source_files
    AbstractBuffer.cpp
    Allocators/CpuMgrArenaAllocator.cpp
    Allocators/CudaAllocator.cpp
    Allocators/ThrustAllocator.cpp
    Chunk/Chunk.cpp
    DataMgr.cpp
    Encoder.cpp
    StringNoneEncoder.cpp
    FileMgr/CachingFileMgr.cpp
    FileMgr/GlobalFileMgr.cpp
    FileMgr/CachingGlobalFileMgr.cpp
    FileMgr/FileMgr.cpp
    FileMgr/FileBuffer.cpp
    FileMgr/FileInfo.cpp
    ForeignStorage/AbstractTextFileDataWrapper.cpp
    ForeignStorage/CacheEvictionAlgorithms/LRUEvictionAlgorithm.cpp
    ForeignStorage/CsvDataWrapper.cpp
    ForeignStorage/CachingForeignStorageMgr.cpp
    ForeignStorage/ForeignStorageBuffer.cpp
    ForeignStorage/PassThroughBuffer.cpp
    ForeignStorage/ForeignStorageMgr.cpp
    ForeignStorage/ForeignStorageCache.cpp
    ForeignStorage/ForeignTableSchema.cpp
    ForeignStorage/FsiChunkUtils.cpp
    ForeignStorage/FileReader.cpp
    ForeignStorage/FileRegions.cpp
    ForeignStorage/TextFileBufferParser.cpp
    ForeignStorage/CsvFileBufferParser.cpp
    ForeignStorage/DataPreview.cpp
    BufferMgr/GpuCudaBufferMgr/GpuCudaBufferMgr.cpp
    BufferMgr/GpuCudaBufferMgr/GpuCudaBuffer.cpp
    BufferMgr/CpuBufferMgr/CpuBufferMgr.cpp
    BufferMgr/CpuBufferMgr/CpuBuffer.cpp
    BufferMgr/BufferMgr.cpp
    BufferMgr/Buffer.cpp
    PersistentStorageMgr/PersistentStorageMgr.cpp
    ForeignStorage/ForeignTableRefresh.cpp
    ForeignStorage/AbstractFileStorageDataWrapper.cpp
    ForeignStorage/ForeignDataWrapperFactory.cpp
    ForeignStorage/InternalCatalogDataWrapper.cpp
    ForeignStorage/InternalExecutorStatsDataWrapper.cpp
    ForeignStorage/InternalMLModelMetadataDataWrapper.cpp
    ForeignStorage/InternalMemoryStatsDataWrapper.cpp
    ForeignStorage/InternalStorageStatsDataWrapper.cpp
    ForeignStorage/InternalSystemDataWrapper.cpp
    ForeignStorage/RegexParserDataWrapper.cpp
    ForeignStorage/RegexFileBufferParser.cpp
    ForeignStorage/LogFileBufferParser.cpp
    ForeignStorage/InternalLogsDataWrapper.cpp
)

if(NOT ENABLE_SYSTEM_TFS)
  # ForeignStorage/InternalMLModelMetadataDataWrapper.cpp uses class MLModelMetadata
  # but is only otherwise compiled in QueryEngine/CMakeLists.txt when ENABLE_SYSTEM_TFS.
  list(APPEND datamgr_source_files
       ${CMAKE_SOURCE_DIR}/QueryEngine/TableFunctions/SystemFunctions/ML/MLModelMetadata.cpp)
endif()

if(ENABLE_AWS_S3)
  list(APPEND datamgr_source_files ForeignStorage/S3FilePathUtil.cpp)
endif()

if(ENABLE_AWS_S3)
  list(APPEND datamgr_source_files ForeignStorage/FileReaderS3.cpp)
  list(APPEND datamgr_source_files ForeignStorage/S3Utils.cpp)
  list(APPEND datamgr_source_files ForeignStorage/S3SelectClient.cpp)
  list(APPEND datamgr_source_files ForeignStorage/S3SelectDataWrapper.cpp)
endif()
list(APPEND datamgr_source_files ForeignStorage/RasterDataWrapper.cpp)

if(ENABLE_IMPORT_PARQUET)
  list(APPEND datamgr_source_files ForeignStorage/ParquetDataWrapper.cpp)
  list(APPEND datamgr_source_files ForeignStorage/ParquetShared.cpp)
  list(APPEND datamgr_source_files ForeignStorage/LazyParquetChunkLoader.cpp)
  list(APPEND datamgr_source_files ForeignStorage/TypedParquetStorageBuffer.cpp)
  list(APPEND datamgr_source_files ForeignStorage/TypedParquetDetectBuffer.cpp)
  list(APPEND datamgr_source_files ForeignStorage/ParquetImporter.cpp)
endif()

if(ENABLE_FSI_ODBC)
  message(STATUS "Enabled FSI ODBC")
  include_directories(${CMAKE_SOURCE_DIR}/DataMgr/ForeignStorage)
  find_package(iODBC REQUIRED)
  include_directories(${iODBC_INCLUDE_DIR})
  list(APPEND datamgr_source_files 
    ForeignStorage/ODBC/OdbcDataWrapper.cpp
    ForeignStorage/ODBC/OdbcDataWrapper.h
    ForeignStorage/ODBC/odbc_utils.cpp
    ForeignStorage/ODBC/odbc_utils.h)
endif()

# On Linux, Arrow internally links symbols for its dependency libraries (such as the C++ AWS SDK)
# when it is built as a shared library. In this case, set a flag that would be used to determine
# how to handle AWS SDK initialization and shutdown.
function(set_arrow_has_private_aws_sdk)
  if(${CMAKE_SYSTEM_NAME} MATCHES "Linux")
    foreach(LIB_PATH ${Arrow_LIBRARIES})
      get_filename_component(LIB_NAME ${LIB_PATH} NAME)
      if (${LIB_NAME} STREQUAL "${CMAKE_SHARED_LIBRARY_PREFIX}arrow${CMAKE_SHARED_LIBRARY_SUFFIX}")
        add_definitions("-DARROW_HAS_PRIVATE_AWS_SDK")
      endif()
    endforeach()
  endif()
endfunction()

if(ENABLE_AWS_S3)
  list(APPEND datamgr_source_files HeavyDbAwsSdk.cpp)
  set_arrow_has_private_aws_sdk()
endif()

add_library(DataMgr ${datamgr_source_files})
add_dependencies(DataMgr Calcite)
target_include_directories(
  DataMgr
  PRIVATE ${CMAKE_SOURCE_DIR}/DataMgr/ForeignStorage ${Snappy_INCLUDE_DIRS})
if(nvcomp_cpu_INCLUDE_DIR AND nvcomp_cpu_LIBRARY)
  target_compile_definitions(DataMgr PRIVATE HAVE_NVCOMP_GDEFLATE)
  target_include_directories(DataMgr PRIVATE ${nvcomp_cpu_INCLUDE_DIR})
endif()
if(ENABLE_CUDA AND nvcomp_INCLUDE_DIR AND nvcomp_LIBRARY)
  target_compile_definitions(DataMgr PRIVATE HAVE_NVCOMP)
  target_include_directories(DataMgr PRIVATE ${nvcomp_INCLUDE_DIR})
endif()
if(ENABLE_CUDA AND nvcomp_BITCOMP_FOUND)
  target_compile_definitions(DataMgr PRIVATE HAVE_NVCOMP_BITCOMP)
  # Older SDKs have Bitcomp but lack the batched CRC32 API.
  include(CMakePushCheckState)
  include(CheckCXXSourceCompiles)
  cmake_push_check_state(RESET)
  set(CMAKE_REQUIRED_INCLUDES ${nvcomp_INCLUDE_DIR} ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  set(CMAKE_REQUIRED_LIBRARIES ${nvcomp_LIBRARY})
  check_cxx_source_compiles([=[
    #include <nvcomp/crc32.h>
    int main() {
      nvcompBatchedCRC32Opts_t opts{};
      opts.spec = nvcompCRC32;
      nvcompBatchedCRC32GetHeuristicConf(nullptr, 1, &opts.kernel_conf, 1, nullptr);
      return nvcompBatchedCRC32Async(nullptr, nullptr, 1, nullptr, opts,
                                     nvcompCRC32OnlySegment, nullptr, nullptr);
    }
  ]=] HAVE_NVCOMP_BATCHED_CRC32)
  cmake_pop_check_state()
  if(HAVE_NVCOMP_BATCHED_CRC32)
    target_compile_definitions(DataMgr PRIVATE HAVE_NVCOMP_BATCHED_CRC32)
  endif()
endif()

target_link_libraries(DataMgr CudaMgr Shared ${Boost_THREAD_LIBRARY} ${TBB_LIBS} ${lz4_LIBRARY} ${Snappy_LIBRARIES} ${CMAKE_DL_LIBS})
if(nvcomp_cpu_INCLUDE_DIR AND nvcomp_cpu_LIBRARY)
  target_link_libraries(DataMgr ${nvcomp_cpu_LIBRARY})
endif()
if(ENABLE_CUDA AND nvcomp_INCLUDE_DIR AND nvcomp_LIBRARY)
  target_link_libraries(DataMgr ${nvcomp_LIBRARY})
endif()
# Generator expressions such as "$<$<BOOL:${ENABLE_FOLLY}>:${XXX_LIBRARIES}>"
# cannot be used in target_link_libraries.
# See https://cmake.org/cmake/help/latest/command/target_link_libraries.html for details,
# specifically the section containing "These keywords are interpreted immediately by this command
# and therefore have no special meaning when produced by a generator expression."
if(ENABLE_FSI_ODBC)
  target_link_libraries(DataMgr ${iODBC_LIBRARIES})
endif()

option(ENABLE_CRASH_CORRUPTION_TEST "Enable crash using SIGUSR2 during page deletion to faster and affirmative test/repro db corruption" OFF)
if(ENABLE_CRASH_CORRUPTION_TEST)
  add_definitions("-DENABLE_CRASH_CORRUPTION_TEST")
endif()
