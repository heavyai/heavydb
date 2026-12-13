# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2014-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on

set(EXECUTABLE_OUTPUT_PATH ${CMAKE_CURRENT_BINARY_DIR})

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -D__STDC_LIMIT_MACROS -D__STDC_CONSTANT_MACROS -Wall -Wno-attributes")

# /opt/cuda/include/cub/detail/device_synchronize.cuh:33: warning: ignoring ‘#pragma nv_exec_check_disable ’
set_source_files_properties(JoinHashTable/Runtime/HashJoinRuntime.cpp PROPERTIES COMPILE_OPTIONS "-Wno-unknown-pragmas")

set_source_files_properties(RuntimeFunctionsCodegenWithIncludes.cpp PROPERTIES COMPILE_FLAGS -O0)
set(query_engine_source_files
  AggregatedColRange.cpp
  ArithmeticIR.cpp
  ArrayIR.cpp
  ArrayOps.cpp
  ArrowResultSetConverter.cpp
  ArrowResultSet.cpp
  CalciteAdapter.cpp
  CalciteDeserializerUtils.cpp
  CardinalityEstimator.cpp
  CaseIR.cpp
  CastIR.cpp
  CgenState.cpp
  Codec.cpp
  CodeCacheAccessor.cpp
  ColumnarResults.cpp
  ColumnFetcher.cpp
  ColumnIR.cpp
  CompareIR.cpp
  ConstantIR.cpp
  CodegenHelper.cpp
  DateTimeIR.cpp
  DateTimePlusRewrite.cpp
  DateTimeTranslator.cpp
  DateTruncate.cpp
  Descriptors/ColSlotContext.cpp
  Descriptors/InputDescriptors.cpp
  Descriptors/QueryCompilationDescriptor.cpp
  Descriptors/QueryFragmentDescriptor.cpp
  Descriptors/QueryMemoryDescriptor.cpp
  Descriptors/RelAlgExecutionDescriptor.cpp
  DeviceKernel.cpp
  EquiJoinCondition.cpp
  Execute.cpp
  ExecuteUpdate.cpp
  ExecutionKernel.cpp
  ExecutorDeviceType.cpp
  ExecutorResourceMgr/ExecutorResourcePool.cpp
  ExecutorResourceMgr/ExecutorResourceMgr.cpp
  ExecutorResourceMgr/ResourceGrantPolicy.cpp
  ExpressionRange.cpp
  ExpressionRewrite.cpp
  ExtensionFunctionsBinding.cpp
  ExtensionFunctionsWhitelist.cpp
  ExtensionFunctions.ast
  ExtensionsIR.cpp
  ExternalExecutor.cpp
  ExtractFromTime.cpp
  FromTableReordering.cpp
  GeoIR.cpp
  GpuInterrupt.cpp
  GpuMemUtils.cpp
  GpuSharedMemoryUtils.cpp
  InPlaceSort.cpp
  InValuesIR.cpp
  IRCodegen.cpp
  GeoOps.cpp
  GeoOperators/Codegen.cpp
  GroupByAndAggregate.cpp
  heavydbColumnOps.cpp
  InValuesBitmap.cpp
  InputMetadata.cpp
  JoinFilterPushDown.cpp
  JoinHashTable/BitmapJoinHashTable.cpp
  JoinHashTable/RankedBitmapJoinHashTable.cpp
  JoinHashTable/BaselineJoinHashTable.cpp
  JoinHashTable/HashJoin.cpp
  JoinHashTable/HashTable.cpp
  JoinHashTable/BoundingBoxIntersectJoinHashTable.cpp
  JoinHashTable/PerfectJoinHashTable.cpp
  JoinHashTable/Runtime/HashJoinRuntime.cpp
  JoinHashTable/RangeJoinHashTable.cpp
  LogicalIR.cpp
  LLVMFunctionAttributesUtil.cpp
  LLVMGlobalContext.cpp
  MLPredictCodegen.cpp
  MurmurHash.cpp
  NativeCodegen.cpp
  NvidiaKernel.cpp
  OutputBufferInitialization.cpp
  QueryPhysicalInputsCollector.cpp
  PlanState.cpp
  QueryEngine.cpp
  QueryRewrite.cpp
  QueryTemplateGenerator.cpp
  QueryExecutionContext.cpp
  QueryMemoryInitializer.cpp
  RelAlgDag.cpp
  RelAlgDagSerializer/Serializer.cpp
  RelLeftDeepInnerJoin.cpp
  RelAlgExecutor.cpp
  RelAlgTranslator.cpp
  RelAlgTranslatorGeo.cpp
  S2Covering.cpp
  RelAlgOptimizer.cpp
  ResultSet.cpp
  ResultSetBuilder.cpp
  ResultSetIteration.cpp
  WideDecimalAverage.cpp
  WideDecimalAvgPlan.cpp
  WideDecimalProject.cpp
  ResultSetReduction.cpp
  ResultSetReductionCodegen.cpp
  ResultSetReductionInterpreter.cpp
  ResultSetReductionInterpreterStubs.cpp
  ResultSetReductionJIT.cpp
  ResultSetStorage.cpp
  ${CMAKE_CURRENT_BINARY_DIR}/gen-cpp/serialized_result_set_types.cpp
  ${CMAKE_CURRENT_BINARY_DIR}/gen-cpp/TableFunctionsFactory_init.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/LoopControlFlow/JoinLoop.cpp
  ResultSetSort.cpp
  RuntimeFunctions.cpp
  RuntimeFunctions.bc
  DynamicWatchdog.cpp
  ScalarCodeGenerator.cpp
  SerializeToSql.cpp
  SpeculativeTopN.cpp
  StreamingTopN.cpp
  StringDictionaryGenerations.cpp
  TableFunctions/TestFunctions/ArrayTestTableFunctions.cpp
  TableFunctions/TestFunctions/FilterPushdownTestTableFunctions.cpp
  TableFunctions/TestFunctions/FlatBufferTableFunctions.cpp
  TableFunctions/TestFunctions/GeoTestTableFunctions.cpp
  TableFunctions/TestFunctions/OtherTestTableFunctions.cpp
  TableFunctions/TestFunctions/RbcTestTableFunctions.cpp
  TableFunctions/TestFunctions/SignatureTestTableFunctions.cpp
  TableFunctions/TestFunctions/StringTestTableFunctions.cpp
  TableFunctions/TableFunctionCompilationContext.cpp
  TableFunctions/TableFunctionExecutionContext.cpp
  TableFunctions/TableFunctionsFactory.cpp
  TableFunctions/TableFunctionOps.cpp
  TableGenerations.cpp
  TableOptimizer.cpp
  TargetExprBuilder.cpp
  TreeModelPredictionMgr.cpp
  Utils/DiamondCodegen.cpp
  StringDictionaryTranslationMgr.cpp
  StringFunctions.cpp
  StringOpsIR.cpp
  RegexpFunctions.cpp
  Visitors/RelRexDagVisitor.cpp
  Visitors/RexSubQueryIdCollector.cpp
  WindowContext.cpp
  WindowExpressionRewrite.cpp
  WindowFunctionIR.cpp
  QueryPlanDagCache.cpp
  QueryPlanDagExtractor.cpp
  ResultSetRecyclerHolder.cpp
  DataRecycler/HashtableRecycler.cpp
  DataRecycler/HashingSchemeRecycler.cpp
  DataRecycler/BoundingBoxIntersectTuningParamRecycler.cpp
  DataRecycler/ResultSetRecycler.cpp
  DataRecycler/ChunkMetadataRecycler.cpp
  Visitors/QueryPlanDagChecker.cpp
  Visitors/SQLOperatorDetector.cpp
  Visitors/GeospatialFunctionFinder.cpp
  Codec.h
  Execute.h
  NvidiaKernel.h
  QueryTemplateGenerator.h
  TableFunctions/TableFunctionManager.h
  Utils/SegmentTree.h)

if(ENABLE_GEOS)
  list(APPEND query_engine_source_files WKB.cpp)
endif()

set(SHARED_SQL_TYPES_H_AND_DEPS
  ${CMAKE_SOURCE_DIR}/Shared/sqltypes.h
  ${CMAKE_SOURCE_DIR}/Shared/funcannotations.h
  ${CMAKE_SOURCE_DIR}/Shared/Datum.h
  ${CMAKE_SOURCE_DIR}/Shared/InlineNullValues.h
  ${CMAKE_CURRENT_SOURCE_DIR}/DateAdd.h
  ${CMAKE_CURRENT_SOURCE_DIR}/DateTruncate.h
  ${CMAKE_CURRENT_SOURCE_DIR}/ExtractFromTime.h
  ${CMAKE_CURRENT_SOURCE_DIR}/Utils/FlatBuffer.h
)

set(query_engine_cuda_source_files
  Aggregate/AggModeHashTableGpu.cu
  TopKSort.cu
  InPlaceSortImpl.cu
  ResultSetSortImpl.cu
  GpuInitGroups.cu
  GpuReductionKernels.cu
  WindowGpu.cu
  JoinHashTable/Runtime/HashJoinRuntimeGpu.cu)

list(APPEND query_engine_source_files
  ${CMAKE_CURRENT_SOURCE_DIR}/Rendering/RenderAllocator.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/Rendering/RenderInfo.cpp)

set(group_by_hash_test_files
  GroupByHashTest.cpp
  MurmurHash.cpp
  DynamicWatchdog.cpp
  RuntimeFunctions.cpp
)

if(ENABLE_DECODERS_BOUNDS_CHECKING)
  list(APPEND MAPD_DEFINITIONS "-DWITH_DECODERS_BOUNDS_CHECKING")
endif()

if(NOT PREFER_STATIC_LIBS)
  list(APPEND MAPD_DEFINITIONS "-DBOOST_LOG_DYN_LINK")
endif()

if(SUPPRESS_NULL_LOGGER_DEPRECATION_WARNINGS)
  list(APPEND MAPD_DEFINITIONS "-DSUPPRESS_NULL_LOGGER_DEPRECATION_WARNINGS")
endif()

find_program(llvm_clangpp_cmd NAME clang++ HINTS ${LLVM_TOOLS_BINARY_DIR})

add_custom_command(
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/serialized_result_set.thrift ${CMAKE_SOURCE_DIR}/heavy.thrift ${CMAKE_SOURCE_DIR}/QueryEngine/extension_functions.thrift
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gen-cpp/serialized_result_set_types.cpp
  COMMAND ${Thrift_EXECUTABLE}
  ARGS -gen cpp -r -I ${CMAKE_SOURCE_DIR} -o ${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/serialized_result_set.thrift)
list(APPEND ADDITIONAL_MAKE_CLEAN_FILES ${CMAKE_CURRENT_BINARY_DIR}/gen-cpp/)
include_directories(${CMAKE_CURRENT_BINARY_DIR})

set_source_files_properties(${CMAKE_CURRENT_BINARY_DIR}/gen-cpp/serialized_result_set_types.cpp GENERATED)

if(ENABLE_JIT_DEBUG AND NOT ENABLE_CUDA)
  set(RT_OPT_FLAGS -O0 -g)
else()
  set(RT_OPT_FLAGS -O3)
endif()

if(ENABLE_CUDA)
  set(CUDA_TABLE_FUNCTION_FILES "")
  list(APPEND CUDA_TABLE_FUNCTION_FILES ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/TestFunctions/RbcTestTableFunctions.cpp)
  list(APPEND CUDA_TABLE_FUNCTION_FILES ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/TestFunctions/StringTestTableFunctions.cpp)
  list(APPEND CUDA_TABLE_FUNCTION_FILES ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/TestFunctions/SignatureTestTableFunctions.cpp)
  list(APPEND CUDA_TABLE_FUNCTION_FILES ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/TestFunctions/OtherTestTableFunctions.cpp)
endif()

set(TABLE_FUNCTION_HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/TestFunctions/TableFunctionsTesting.h)

if(ENABLE_SYSTEM_TFS)
  list(APPEND TABLE_FUNCTION_HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/Shared/TableFunctionsCommon.hpp)
  list(APPEND TABLE_FUNCTION_HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/Shared/TableFunctionsStats.hpp)
  list(APPEND TABLE_FUNCTION_HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/Shared/TableFunctionsMatrix.hpp)
  list(APPEND TABLE_FUNCTION_HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/ExampleTableFunctions.h)
  list(APPEND TABLE_FUNCTION_HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/UtilityTableFunctions.h)
  list(APPEND query_engine_source_files ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/ExampleTableFunctions.cpp)
  list(APPEND query_engine_source_files ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/GeoRasterTableFunctions.cpp)
  list(APPEND query_engine_source_files ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/ML/MLModelMetadata.cpp)
  list(APPEND query_engine_source_files ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/MLTableFunctions.cpp)
  list(APPEND query_engine_source_files ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/ML/OneHotEncoder.cpp)
  list(APPEND query_engine_source_files ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/UtilityTableFunctions.cpp)
  list(APPEND query_engine_source_files ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/Shared/TableFunctionsCommon.cpp)
  list(APPEND query_engine_source_files ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/Shared/TableFunctionsStats.cpp)
  list(APPEND query_engine_source_files ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/Shared/NullRowsRemoval.cpp)
  list(APPEND TABLE_FUNCTION_HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/GeoRasterTableFunctions.hpp)
  list(APPEND TABLE_FUNCTION_HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/GeoSetOpsTableFunctions.hpp)
  list(APPEND TABLE_FUNCTION_HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/Graph/GraphTableFunctions.hpp)
  list(APPEND TABLE_FUNCTION_HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/SessionizeTableFunctions.hpp)
  list(APPEND TABLE_FUNCTION_HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/SimilarityTableFunctions.hpp)
  list(APPEND TABLE_FUNCTION_HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/MLTableFunctions.hpp)
  list(APPEND TABLE_FUNCTION_HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/GDALTableFunctions.hpp)
  list(APPEND TABLE_FUNCTION_HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/CrossSectionTableFunctions.hpp)
  list(APPEND query_engine_source_files ${CMAKE_CURRENT_SOURCE_DIR}/../ThirdParty/kdtree-cpp/kdtree.cpp)
  list(APPEND TABLE_FUNCTION_HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/../ThirdParty/kdtree-cpp/kdtree.hpp)

  if(ENABLE_RUNTIME_LIBS AND ENABLE_TORCH_TFS)
    add_subdirectory(TableFunctions/SystemFunctions/Torch)
  endif()

  if(ENABLE_CUDA)
    list(APPEND CUDA_TABLE_FUNCTION_FILES ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/ExampleTableFunctions.cpp)
  endif()

  if(ENABLE_RF_PROP_TFS)
    list(APPEND TABLE_FUNCTION_HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/RFPropTableFunctions.hpp)
    list(APPEND TABLE_FUNCTION_HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/RFUtilityTableFunctions.hpp)
    list(APPEND query_engine_source_files ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/AntennaPattern.cpp)
    list(APPEND query_engine_source_files ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/RFPropTableFunctions.cpp)
  endif()

  if(ENABLE_POINT_CLOUD_TFS)
    list(APPEND TABLE_FUNCTION_HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/Shared/TableFunctionsDataCache.h)
    list(APPEND TABLE_FUNCTION_HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/Shared/Loaders/PdalLoader.h)
    list(APPEND TABLE_FUNCTION_HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/PointCloudTableFunctions.h)
    list(APPEND query_engine_source_files ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/Shared/Loaders/PdalLoader.cpp)
    list(APPEND query_engine_source_files ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/PointCloudTableFunctions.cpp)
  endif()

  if(ENABLE_GFX_TFS AND ENABLE_RENDERING)
    list(APPEND TABLE_FUNCTION_HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/GfxDriverTableFunctions.hpp)
    list(APPEND query_engine_source_files ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/TableFunctionRenderTest.cpp)
  endif()

  if(ENABLE_OMNIVERSE_CONNECTOR)
    list(APPEND TABLE_FUNCTION_HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/OmniverseExportTableFunctions.hpp)
    list(APPEND query_engine_source_files ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/OmniverseConnector.cpp)
    list(APPEND TABLE_FUNCTION_HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/OmniverseConnector.h)
  endif()
endif()

find_package(Python REQUIRED)

execute_process(
  COMMAND ${Python_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/scripts/generate_TableFunctionsFactory_init.py
    ${TABLE_FUNCTION_HEADERS}
    ${CMAKE_CURRENT_BINARY_DIR}/gen-cpp/TableFunctionsFactory_init.cpp)

# cpu files
file(GLOB GENERATED_TF_FILES ${CMAKE_CURRENT_BINARY_DIR}/gen-cpp/TableFunctionsFactory_init_cpu*.cpp)

# table function add functions
file(GLOB GENERATED_TF_ADD_FILES ${CMAKE_CURRENT_BINARY_DIR}/gen-cpp/TableFunctionsFactory_add*.cpp)

# gpu files
file(GLOB GENERATED_TF_GPU_FILES ${CMAKE_CURRENT_BINARY_DIR}/gen-cpp/TableFunctionsFactory_init_gpu*.cpp)

# set properties
set_property(DIRECTORY APPEND PROPERTY GENERATED SOURCE
  ${CMAKE_CURRENT_BINARY_DIR}/gen-cpp/TableFunctionsFactory_init.cpp
  ${GENERATED_TF_FILES}
  ${GENERATED_TF_GPU_FILES}
  ${GENERATED_TF_ADD_FILES})

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS SOURCE
  ${CMAKE_CURRENT_BINARY_DIR}/gen-cpp/TableFunctionsFactory_init.cpp
  ${GENERATED_TF_FILES}
  ${GENERATED_TF_GPU_FILES}
  ${GENERATED_TF_ADD_FILES})

set_property(DIRECTORY APPEND PROPERTY ADDITIONAL_CLEAN_FILES SOURCE
  ${CMAKE_CURRENT_BINARY_DIR}/gen-cpp/TableFunctionsFactory_init.cpp
  ${GENERATED_TF_FILES}
  ${GENERATED_TF_GPU_FILES}
  ${GENERATED_TF_ADD_FILES})

if(ENABLE_CUDA)
  list(APPEND CUDA_TABLE_FUNCTION_FILES ${GENERATED_TF_GPU_FILES})
endif()

add_library(QueryEngine
  ${query_engine_source_files}
  ${TABLE_FUNCTION_FILES}
  ${GENERATED_TF_FILES}
  ${GENERATED_TF_ADD_FILES}
  $<$<BOOL:ENABLE_CUDA>:${query_engine_cuda_source_files}>
)

add_dependencies(QueryEngine QueryEngineFunctionsTargets QueryEngineTableFunctionsFactory_init)

if(ENABLE_OMNIVERSE_CONNECTOR)
  target_compile_definitions(QueryEngine PRIVATE HAVE_OMNIVERSE_CONNECTOR)
endif()

add_custom_command(
  DEPENDS RuntimeFunctions.h RuntimeFunctions.cpp GeoOpsRuntime.cpp DecodersImpl.h JoinHashTable/Runtime/JoinHashTableQueryRuntime.cpp ${CMAKE_SOURCE_DIR}/Utils/StringLike.cpp GroupByRuntime.cpp TopKRuntime.cpp ${CMAKE_SOURCE_DIR}/Geospatial/Utm.h ${SHARED_SQL_TYPES_H_AND_DEPS}
          WideDecimalCast.h WideDecimalSumRuntime.h WideDecimalSumState.h ${CMAKE_SOURCE_DIR}/Shared/WideDecimal.h
          WideDecimalExtremaRuntime.h WideDecimalExtremaState.h
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/RuntimeFunctions.bc
  COMMAND ${llvm_clangpp_cmd}
  ARGS -std=c++${CMAKE_CXX_STANDARD} ${RT_OPT_FLAGS} -c -emit-llvm
  ${CLANG_SDK_INC}
  ${CLANG_CRT_INC}
  ${MAPD_DEFINITIONS}
  -I ${CMAKE_SOURCE_DIR}
  -I ${Boost_INCLUDE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/RuntimeFunctions.cpp)

if(ENABLE_GEOS)
  add_custom_command(
    DEPENDS GeosRuntime.cpp GeosRuntime.h WKB.cpp WKB.h ${SHARED_SQL_TYPES_H_AND_DEPS}
    OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/GeosRuntime.bc
    COMMAND ${llvm_clangpp_cmd}
    ARGS -DNO_BOOST -std=c++${CMAKE_CXX_STANDARD} ${RT_OPT_FLAGS} -c -emit-llvm
    ${CLANG_SDK_INC}
    ${CLANG_CRT_INC}
    -I ${Boost_INCLUDE_DIR}
    ${MAPD_DEFINITIONS}
    ${GEOS_RT_DEFINITIONS}
    -I ${CMAKE_SOURCE_DIR}
    -I ${GEOS_INCLUDE_DIR} -Qy
    ${CMAKE_CURRENT_SOURCE_DIR}/GeosRuntime.cpp)
endif()

add_custom_command(
  DEPENDS DGGSRuntime.cpp DGGSRuntime.h ${SHARED_SQL_TYPES_H_AND_DEPS}
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/DGGSRuntime.bc
  COMMAND ${llvm_clangpp_cmd}
  ARGS -DNO_BOOST -std=c++${CMAKE_CXX_STANDARD} ${RT_OPT_FLAGS} -c -emit-llvm
  ${CLANG_SDK_INC}
  ${CLANG_CRT_INC}
  ${MAPD_DEFINITIONS}
  -I ${CMAKE_SOURCE_DIR}
  -Qy
  ${CMAKE_CURRENT_SOURCE_DIR}/DGGSRuntime.cpp)

add_custom_command(
  DEPENDS H3Runtime.cpp H3Runtime.h ${SHARED_SQL_TYPES_H_AND_DEPS}
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/H3Runtime.bc
  COMMAND ${llvm_clangpp_cmd}
  ARGS -DNO_BOOST -std=c++${CMAKE_CXX_STANDARD} ${RT_OPT_FLAGS} -c -emit-llvm
  ${CLANG_SDK_INC}
  ${CLANG_CRT_INC}
  ${MAPD_DEFINITIONS}
  -I ${CMAKE_SOURCE_DIR}
  -Qy
  ${CMAKE_CURRENT_SOURCE_DIR}/H3Runtime.cpp)

add_custom_command(
  DEPENDS ExtensionFunctions.hpp ExtensionFunctionsGeo.hpp ExtensionFunctionsArray.hpp ExtensionFunctionsText.hpp ExtensionFunctionsTesting.hpp ExtensionFunctionsArrayTesting.hpp ExtensionFunctionsTextTesting.hpp ExtensionFunctionsH3.hpp ExtensionFunctionsS2.hpp ExtensionFunctionsA5.hpp A5Device.hpp A5BoundaryDevice.hpp
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/ExtensionFunctions.ast.raw
  COMMAND ${llvm_clangpp_cmd}
  ARGS -DNO_BOOST -std=c++${CMAKE_CXX_STANDARD} -fsyntax-only -Xclang -ast-dump -fno-diagnostics-color -Wno-return-type-c-linkage
  -I ${CMAKE_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/ExtensionFunctions.hpp > ${CMAKE_CURRENT_BINARY_DIR}/ExtensionFunctions.ast.raw)

add_custom_command(
  DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/ExtensionFunctions.ast.raw
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/ExtensionFunctions.ast
  COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/parse_ast.py ${CMAKE_CURRENT_BINARY_DIR}/ExtensionFunctions.ast.raw > ${CMAKE_CURRENT_BINARY_DIR}/ExtensionFunctions.ast)

if(ENABLE_GEOS)
  add_custom_target(QueryEngineFunctionsTargets
    DEPENDS
    ${CMAKE_CURRENT_BINARY_DIR}/RuntimeFunctions.bc
    ${CMAKE_CURRENT_BINARY_DIR}/ExtensionFunctions.ast
    ${CMAKE_CURRENT_BINARY_DIR}/GeosRuntime.bc
    ${CMAKE_CURRENT_BINARY_DIR}/H3Runtime.bc
    ${CMAKE_CURRENT_BINARY_DIR}/DGGSRuntime.bc
  )
else()
  add_custom_target(QueryEngineFunctionsTargets
    DEPENDS
    ${CMAKE_CURRENT_BINARY_DIR}/RuntimeFunctions.bc
    ${CMAKE_CURRENT_BINARY_DIR}/ExtensionFunctions.ast
    ${CMAKE_CURRENT_BINARY_DIR}/H3Runtime.bc
    ${CMAKE_CURRENT_BINARY_DIR}/DGGSRuntime.bc
  )
endif()

add_custom_command(
  DEPENDS ${TABLE_FUNCTION_HEADERS}
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gen-cpp/TableFunctionsFactory_init.cpp
  COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/generate_TableFunctionsFactory_init.py ${TABLE_FUNCTION_HEADERS} ${CMAKE_CURRENT_BINARY_DIR}/gen-cpp/TableFunctionsFactory_init.cpp)

add_custom_target(QueryEngineTableFunctionsFactory_init
  DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gen-cpp/TableFunctionsFactory_init.cpp ${GENERATED_TF_FILES} ${GENERATED_TF_GPU_FILES} ${GENERATED_TF_ADD_FILES})

file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/heavydbTypes.h DESTINATION ${CMAKE_BINARY_DIR}/QueryEngine/)
file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/Utils/FlatBuffer.h DESTINATION ${CMAKE_BINARY_DIR}/QueryEngine/Utils/)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/heavydbTypes.h ${CMAKE_CURRENT_BINARY_DIR}/Utils/FlatBuffer.h ${CMAKE_CURRENT_BINARY_DIR}/RuntimeFunctions.bc ${CMAKE_CURRENT_BINARY_DIR}/GeosRuntime.bc ${CMAKE_CURRENT_BINARY_DIR}/H3Runtime.bc ${CMAKE_CURRENT_BINARY_DIR}/DGGSRuntime.bc ${CMAKE_CURRENT_BINARY_DIR}/ExtensionFunctions.ast DESTINATION QueryEngine COMPONENT "QE")

target_precompile_headers(QueryEngine PRIVATE
  [["QueryEngine/Execute.h"]]
)

set(QUERY_ENGINE_INCLUDES ".") # fails to find other stuff if just ""

set(QUERY_ENGINE_LIBS
  StringOps
  Analyzer
  StringDictionary
  Utils
  Logger
  Shared
  SQLite::SQLite3
  ${Arrow_LIBRARIES}
  DataMgr # Needed for ArenaAllocator and others.
)

list(APPEND QUERY_ENGINE_LIBS ${llvm_libs})

if(ENABLE_SYSTEM_TFS AND ENABLE_GFX_TFS AND ENABLE_RENDERING)
  include(GenerateShaderTemplates)
  generateShaderTemplates(
    ${CMAKE_SOURCE_DIR}/scripts
    ${CMAKE_CURRENT_SOURCE_DIR}/TableFunctions/SystemFunctions/shaders/ShaderManifest.json
    ${CMAKE_CURRENT_BINARY_DIR}/gen-cpp/ShaderTemplates
    QueryEngineShaderTemplates
    QueryEngineShaders)
  list(APPEND QUERY_ENGINE_INCLUDES ${CMAKE_CURRENT_BINARY_DIR}/gen-cpp/ShaderTemplates)
  list(APPEND QUERY_ENGINE_LIBS QueryEngineShaderTemplates)
endif()

target_include_directories(QueryEngine PRIVATE ${QUERY_ENGINE_INCLUDES})
target_link_libraries(QueryEngine ${QUERY_ENGINE_LIBS})

add_custom_command(
  DEPENDS cuda_mapd_rt.cu JoinHashTable/Runtime/JoinHashTableQueryRuntime.cpp GpuInitGroups.cu GroupByRuntime.cpp TopKRuntime.cpp DateTruncate.cpp DateAdd.cpp ExtractFromTime.cpp GeoOps.cpp StringFunctions.cpp RegexpFunctions.cpp ${CMAKE_SOURCE_DIR}/Utils/ChunkIter.cpp ${CMAKE_SOURCE_DIR}/Utils/StringLike.cpp ${CMAKE_SOURCE_DIR}/Utils/Regexp.cpp ${CMAKE_CURRENT_SOURCE_DIR}/ExtensionFunctions.hpp ${CMAKE_CURRENT_SOURCE_DIR}/ExtensionFunctionsGeo.hpp ${CMAKE_CURRENT_SOURCE_DIR}/ExtensionFunctionsTesting.hpp
          WideDecimalCast.h WideDecimalSumRuntime.h WideDecimalSumState.h ${CMAKE_SOURCE_DIR}/Shared/WideDecimal.h
          WideDecimalExtremaRuntime.h WideDecimalExtremaState.h
          ${CMAKE_CURRENT_SOURCE_DIR}/ExtensionFunctionsS2.hpp ${CMAKE_CURRENT_SOURCE_DIR}/ExtensionFunctionsA5.hpp ${CMAKE_CURRENT_SOURCE_DIR}/A5Device.hpp ${CMAKE_CURRENT_SOURCE_DIR}/A5BoundaryDevice.hpp
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/cuda_mapd_rt.fatbin
  COMMAND ${CMAKE_CUDA_COMPILER}
  ARGS
  -I ${CMAKE_SOURCE_DIR}
  -I ${CMAKE_SOURCE_DIR}/ThirdParty/warpcore/include
  -I ${CMAKE_SOURCE_DIR}/ThirdParty/hpc_helpers/include
  -I ${CMAKE_CURRENT_BINARY_DIR}
  -I ${MAPD_DEPS_PATH}/include
  -I ${Boost_INCLUDE_DIR}
  ${MAPD_HOST_COMPILER_FLAG}
  -Xcompiler -fPIC
  -D__STDC_LIMIT_MACROS
  -D__STDC_CONSTANT_MACROS
  -D_FORCE_INLINES
  -DHAVE_CUDA
  ${CMAKE_CUDA_FLAGS}
  -Xcompiler -Wno-return-type-c-linkage --expt-relaxed-constexpr
  ${MAPD_DEFINITIONS}
  -fatbin
  -rdc=true
  ${CUSTOM_COMMAND_CUDA_ARCHITECTURES}
  -std=c++${CMAKE_CXX_STANDARD}
  ${NVCC_BUILD_TYPE_ARGS}
  ${NVCC_THREADS}
  -c ${CMAKE_CURRENT_SOURCE_DIR}/cuda_mapd_rt.cu
)

# TODO (Breno): Find a way to build as regular library (with cuda_add_library())
# There's no simple way to compile a file with two different compilers in CMake.
# Since we already compile these as C++ source files in libQueryEngine, we need
# to recompile them explicitly with nvcc.
add_custom_command(
  DEPENDS ${CUDA_TABLE_FUNCTION_FILES}
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/CudaTableFunctions.a
  COMMAND ${CMAKE_CUDA_COMPILER}
  ARGS
  -I ${CMAKE_SOURCE_DIR}
  -I ${CMAKE_CURRENT_BINARY_DIR}
  ${MAPD_HOST_COMPILER_FLAG}
  -DNO_BOOST
  -Xcompiler -fPIC
  -Xcompiler -Wno-return-type-c-linkage --expt-relaxed-constexpr
  ${MAPD_DEFINITIONS}
  ${compDef}
  --lib
  -rdc=true
  ${CUSTOM_COMMAND_CUDA_ARCHITECTURES}
  -std=c++${CMAKE_CXX_STANDARD}
  ${NVCC_BUILD_TYPE_ARGS}
  ${NVCC_THREADS}
  -x cu
  ${CUDA_TABLE_FUNCTION_FILES} -o ${CMAKE_CURRENT_BINARY_DIR}/CudaTableFunctions.a
)

if(ENABLE_CUDA)
  add_custom_target(QueryEngineCudaTargets
    ALL
    DEPENDS
    ${CMAKE_CURRENT_BINARY_DIR}/cuda_mapd_rt.fatbin
    ${CMAKE_CURRENT_BINARY_DIR}/CudaTableFunctions.a
  )
  add_dependencies(QueryEngine QueryEngineCudaTargets)
  string(TOUPPER "${CMAKE_BUILD_TYPE}" CMAKE_BUILD_TYPE_UPPERCASE)

  if(CMAKE_BUILD_TYPE_UPPERCASE MATCHES DEBUG)
    if(ENABLE_CUDA_KERNEL_DEBUG)
      target_compile_options(QueryEngine PUBLIC $<$<COMPILE_LANGUAGE:CUDA>:
        --device-debug>)
    endif()
  endif()

  if(ENABLE_UTM_TRANSFORM)
    target_compile_options(QueryEngine PUBLIC $<$<COMPILE_LANGUAGE:CUDA>:
      -DENABLE_UTM_TRANSFORM>)
  endif()

  # Suppress
  # /usr/include/boost/fusion/container/vector/vector.hpp(195):
  # warning #20012-D: __host__ annotation is ignored on a function("vector_data")
  # that is explicitly defaulted on its first declaration
  # This appears to be caused by Aggregate/AggModeHashTableGpu.cu
  # -> #include <boost/iterator/zip_iterator.hpp>
  # -> #include <boost/fusion/ ...
  # -> ...
  # -> #include <boost/fusion/container/vector/vector.hpp>
  target_compile_options(QueryEngine PUBLIC $<$<COMPILE_LANGUAGE:CUDA>:--diag-suppress=20012>)
  # similarly, new in CUDA SDK 12.8
  # warning #20014-D: calling a __host__ function from a __host__ __device__ function is not allowed
  # (stack of mostly boost::fusion headers omitted)
  # instantiation of "robin_hood::detail::Table<...>" at line 126 of
  #   QueryEngine/Aggregate/AggModeHashTableGpu.cu
  target_compile_options(QueryEngine PUBLIC $<$<COMPILE_LANGUAGE:CUDA>:--diag-suppress=20014>)

  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/CudaTableFunctions.a DESTINATION QueryEngine COMPONENT "QE")
endif()

add_executable(group_by_hash_test ${group_by_hash_test_files})
target_link_libraries(group_by_hash_test gtest Logger Shared ${Boost_LIBRARIES} ${PROFILER_LIBS} ${CMAKE_DL_LIBS})
