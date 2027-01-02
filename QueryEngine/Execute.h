/*
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef QUERYENGINE_EXECUTE_H
#define QUERYENGINE_EXECUTE_H

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <deque>
#include <functional>
#include <limits>
#include <list>
#include <map>
#include <mutex>
#include <queue>
#include <stack>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <llvm/IR/Function.h>
#include <llvm/IR/Value.h>
#include <llvm/Linker/Linker.h>
#include <llvm/Transforms/Utils/ValueMapper.h>
#include <rapidjson/document.h>

#include "QueryEngine/AggregatedColRange.h"
#include "QueryEngine/BufferCompaction.h"
#include "QueryEngine/CartesianProduct.h"
#include "QueryEngine/CgenState.h"
#include "QueryEngine/CodeCache.h"
#include "QueryEngine/CodeCacheAccessor.h"
#include "QueryEngine/CompilationOptions.h"
#include "QueryEngine/CpuKernelInterrupt.h"
#include "QueryEngine/DateTimeUtils.h"
#include "QueryEngine/Descriptors/QueryCompilationDescriptor.h"
#include "QueryEngine/Descriptors/QueryFragmentDescriptor.h"
#include "QueryEngine/ExecutionKernel.h"
#include "QueryEngine/ExecutorResourceMgr/ExecutorResourceMgr.h"
#include "QueryEngine/ExternalCacheInvalidators.h"
#include "QueryEngine/GpuSharedMemoryContext.h"
#include "QueryEngine/GroupByAndAggregate.h"
#include "QueryEngine/JoinHashTable/HashJoin.h"
#include "QueryEngine/LoopControlFlow/JoinLoop.h"
#include "QueryEngine/NvidiaKernel.h"
#include "QueryEngine/PlanState.h"
#include "QueryEngine/QueryPlanDagCache.h"
#include "QueryEngine/RelAlgExecutionUnit.h"
#include "QueryEngine/RelAlgTranslator.h"
#include "QueryEngine/ResultSetRecyclerHolder.h"
#include "QueryEngine/StringDictionaryGenerations.h"
#include "QueryEngine/TableGenerations.h"
#include "QueryEngine/TargetMetaInfo.h"
#include "QueryEngine/WindowContext.h"

#include "DataMgr/Chunk/Chunk.h"
#include "Logger/Logger.h"
#include "Shared/DbObjectKeys.h"
#include "Shared/SystemParameters.h"
#include "Shared/funcannotations.h"
#include "Shared/heavyai_shared_mutex.h"
#include "Shared/measure.h"
#include "Shared/scope.h"
#include "Shared/thread_count.h"
#include "Shared/toString.h"
#include "StringDictionary/StringDictionary.h"
#include "StringDictionary/StringDictionaryProxy.h"
#include "ThirdParty/LruCache/LruCache.h"
#include "ThriftHandler/CommandLineOptions.h"

namespace gfx {
class GfxContext;
}

using QueryCompilationDescriptorOwned = std::unique_ptr<QueryCompilationDescriptor>;
class QueryMemoryDescriptor;
using QueryMemoryDescriptorOwned = std::unique_ptr<QueryMemoryDescriptor>;
using QuerySessionId = std::string;
using CurrentQueryStatus = std::pair<QuerySessionId, std::string>;
using InterruptFlagMap = std::map<QuerySessionId, bool>;
class QuerySessionStatus {
  // A class that is used to describe the query session's info
 public:
  /* todo(yoonmin): support more query status
   * i.e., RUNNING_SORT, RUNNING_CARD_EST, CLEANUP, ... */
  enum QueryStatus {
    UNDEFINED = 0,
    PENDING_QUEUE,
    PENDING_EXECUTOR,
    RUNNING_QUERY_KERNEL,
    RUNNING_REDUCTION,
    RUNNING_IMPORTER
  };

  QuerySessionStatus(const QuerySessionId& query_session,
                     const std::string& query_str,
                     const std::string& submitted_time)
      : query_session_(query_session)
      , executor_id_(0)
      , query_str_(query_str)
      , submitted_time_(submitted_time)
      , query_status_(QueryStatus::UNDEFINED) {}
  QuerySessionStatus(const QuerySessionId& query_session,
                     const size_t executor_id,
                     const std::string& query_str,
                     const std::string& submitted_time)
      : query_session_(query_session)
      , executor_id_(executor_id)
      , query_str_(query_str)
      , submitted_time_(submitted_time)
      , query_status_(QueryStatus::UNDEFINED) {}
  QuerySessionStatus(const QuerySessionId& query_session,
                     const size_t executor_id,
                     const std::string& query_str,
                     const std::string& submitted_time,
                     const QuerySessionStatus::QueryStatus& query_status)
      : query_session_(query_session)
      , executor_id_(executor_id)
      , query_str_(query_str)
      , submitted_time_(submitted_time)
      , query_status_(query_status) {}

  const QuerySessionId getQuerySession() { return query_session_; }
  const std::string getQueryStr() { return query_str_; }
  const size_t getExecutorId() { return executor_id_; }
  const std::string& getQuerySubmittedTime() { return submitted_time_; }
  const QuerySessionStatus::QueryStatus getQueryStatus() { return query_status_; }
  void setQueryStatus(const QuerySessionStatus::QueryStatus& status) {
    query_status_ = status;
  }
  void setExecutorId(const size_t executor_id) { executor_id_ = executor_id; }

 private:
  friend class Executor;
  std::weak_ptr<std::atomic_bool> unitary_reduction_interrupt_;
  const QuerySessionId query_session_;
  size_t executor_id_;
  const std::string query_str_;
  const std::string submitted_time_;
  // Currently we use three query status:
  // 1) PENDING_IN_QUEUE: a task is submitted to the dispatch_queue but hangs due to no
  // existing worker (= executor) 2) PENDING_IN_EXECUTOR: a task is assigned to the
  // specific executor but waits to get the resource to run 3) RUNNING: a task is assigned
  // to the specific executor and its execution has been successfully started
  // 4) RUNNING_REDUCTION: a task is in the reduction phase
  QuerySessionStatus::QueryStatus query_status_;
};

// The name of a query status as SHOW QUERIES reports it.
inline const char* to_string(const QuerySessionStatus::QueryStatus status) {
  switch (status) {
    case QuerySessionStatus::UNDEFINED:
      return "UNDEFINED";
    case QuerySessionStatus::PENDING_QUEUE:
      return "PENDING_QUEUE";
    case QuerySessionStatus::PENDING_EXECUTOR:
      return "PENDING_EXECUTOR";
    case QuerySessionStatus::RUNNING_QUERY_KERNEL:
      return "RUNNING_QUERY_KERNEL";
    case QuerySessionStatus::RUNNING_REDUCTION:
      return "RUNNING_REDUCTION";
    case QuerySessionStatus::RUNNING_IMPORTER:
      return "RUNNING_IMPORTER";
  }
  UNREACHABLE();
  return "UNDEFINED";
}

using QuerySessionMap =
    std::map<const QuerySessionId, std::map<std::string, QuerySessionStatus>>;

class ColumnFetcher;
class ResultSetColumnCache;

class WatchdogException : public std::runtime_error {
 public:
  WatchdogException(const std::string& cause) : std::runtime_error(cause) {}
};

enum FragmentSkipStatus { SKIPPABLE, NOT_SKIPPABLE, INVALID };

class Executor;
namespace kernel_launch {
struct Policy;
}

inline llvm::Value* get_arg_by_name(llvm::Function* func, const std::string& name) {
  for (auto& arg : func->args()) {
    if (arg.getName() == name) {
      return &arg;
    }
  }
  CHECK(false);
  return nullptr;
}

inline llvm::Value* get_arg_by_index(llvm::Function* func, unsigned const index) {
  return index < func->arg_size() ? func->getArg(index) : nullptr;
}

// Returns func->arg_size() if name is not found.
inline unsigned get_index_by_name(llvm::Function* func, const std::string& name) {
  unsigned index = 0;
  for (auto& arg : func->args()) {
    if (arg.getName() == name) {
      break;
    }
    ++index;
  }
  return index;
}

inline uint32_t log2_bytes(const uint32_t bytes) {
  switch (bytes) {
    case 1:
      return 0;
    case 2:
      return 1;
    case 4:
      return 2;
    case 8:
      return 3;
    default:
      abort();
  }
}

inline const ColumnDescriptor* get_column_descriptor(
    const shared::ColumnKey& column_key) {
  CHECK_GT(column_key.db_id, 0);
  CHECK_GT(column_key.table_id, 0);
  const auto col_desc = Catalog_Namespace::get_metadata_for_column(column_key);
  CHECK(col_desc);
  return col_desc;
}

inline const Analyzer::Expr* extract_cast_arg(const Analyzer::Expr* expr) {
  const auto cast_expr = dynamic_cast<const Analyzer::UOper*>(expr);
  if (!cast_expr || cast_expr->get_optype() != kCAST) {
    return expr;
  }
  return cast_expr->get_operand();
}

inline std::string numeric_type_name(const SQLTypeInfo& ti) {
  CHECK(ti.is_integer() || ti.is_decimal() || ti.is_boolean() || ti.is_time() ||
        ti.is_fp() || (ti.is_string() && ti.get_compression() == kENCODING_DICT) ||
        ti.is_timeinterval());
  if (ti.is_integer() || ti.is_decimal() || ti.is_boolean() || ti.is_time() ||
      ti.is_string() || ti.is_timeinterval()) {
    return "int" + std::to_string(ti.get_logical_size() * 8) + "_t";
  }
  return ti.get_type() == kDOUBLE ? "double" : "float";
}

inline const ColumnDescriptor* get_column_descriptor_maybe(
    const shared::ColumnKey& column_key) {
  return column_key.db_id > 0 && column_key.table_id > 0
             ? get_column_descriptor(column_key)
             : nullptr;
}

inline const ResultSetPtr& get_temporary_table(const TemporaryTables* temporary_tables,
                                               const int table_id) {
  CHECK_LT(table_id, 0);
  const auto it = temporary_tables->find(table_id);
  CHECK(it != temporary_tables->end());
  return it->second;
}

inline const SQLTypeInfo get_column_type(const int col_id,
                                         const int table_id,
                                         const ColumnDescriptor* cd,
                                         const TemporaryTables* temporary_tables) {
  CHECK(cd || temporary_tables);
  if (cd) {
    CHECK_EQ(col_id, cd->columnId);
    CHECK_EQ(table_id, cd->tableId);
    return cd->columnType;
  }
  const auto& temp = get_temporary_table(temporary_tables, table_id);
  return temp->getPhysicalColType(col_id);
}

class CompilationRetryNoLazyFetch : public std::runtime_error {
 public:
  CompilationRetryNoLazyFetch()
      : std::runtime_error("Retry query compilation with no GPU lazy fetch.") {}
};

class CompilationRetryNewScanLimit : public std::runtime_error {
 public:
  CompilationRetryNewScanLimit(const size_t new_scan_limit)
      : std::runtime_error("Retry query compilation with new scan limit.")
      , new_scan_limit_(new_scan_limit) {}

  size_t new_scan_limit_;
};

class TooManyLiterals : public std::runtime_error {
 public:
  TooManyLiterals() : std::runtime_error("Too many literals in the query") {}
  TooManyLiterals(std::string msg) : std::runtime_error(std::move(msg)) {}
};

class CompilationRetryNoCompaction : public std::runtime_error {
 public:
  CompilationRetryNoCompaction()
      : std::runtime_error("Retry query compilation with no compaction.") {}
};

// Throwing QueryMustRunOnCpu allows us retry a query step on CPU if
// g_allow_query_step_cpu_retry is true (on by default) by catching
// the exception at the query step execution level in RelAlgExecutor,
// or if g_allow_query_step_cpu_retry is false but g_allow_cpu_retry is true,
// by retrying the entire query on CPU (if both flags are false, we return an
// error). This flag is thrown for the following broad categories of conditions:
// 1) we have not implemented an operator on GPU and so cannot codegen for GPU
// 2) we catch an unexpected GPU compilation/linking error (perhaps due
//    to an outdated driver/CUDA installation not allowing a modern operator)
// 3) when we detect up front that we will not have enough GPU memory to execute
//    a query.
// There is a fourth scenerio where our pre-flight GPU memory check passed but for
// whatever reason we still run out of memory. In those cases we go down the
// handleOutOfMemoryRetry path, which will first try per-fragment execution on GPU,
// and if that fails, CPU execution.

class QueryMustRunOnCpu : public std::runtime_error {
 public:
  QueryMustRunOnCpu() : std::runtime_error("Query must run in cpu mode.") {}

  QueryMustRunOnCpu(const std::string& err) : std::runtime_error(err) {}
};

class ParseIRError : public std::runtime_error {
 public:
  ParseIRError(const std::string message) : std::runtime_error(message) {}
};

class StringConstInResultSet : public std::runtime_error {
 public:
  StringConstInResultSet()
      : std::runtime_error(
            "NONE ENCODED String types are not supported as input result set.") {}
};

class ExtensionFunction;

using RowDataProvider = Fragmenter_Namespace::RowDataProvider;
using ColumnToFragmentsMap = std::map<const ColumnDescriptor*, std::set<int32_t>>;
using TableToFragmentIds = std::map<int32_t, std::set<int32_t>>;

struct TableUpdateMetadata {
  ColumnToFragmentsMap columns_for_metadata_update;
  TableToFragmentIds fragments_with_deleted_rows;
};

class UpdateLogForFragment : public RowDataProvider {
 public:
  using FragmentInfoType = Fragmenter_Namespace::FragmentInfo;

  UpdateLogForFragment(FragmentInfoType const& fragment_info,
                       size_t const,
                       const std::shared_ptr<ResultSet>& rs);

  std::vector<TargetValue> getEntryAt(const size_t index) const override;
  std::vector<TargetValue> getTranslatedEntryAt(const size_t index) const override;

  size_t const getRowCount() const override;
  StringDictionaryProxy* getLiteralDictionary() const override {
    return rs_->getRowSetMemOwner()->getLiteralStringDictProxy();
  }
  size_t const getEntryCount() const override;
  size_t const getFragmentIndex() const;
  FragmentInfoType const& getFragmentInfo() const;
  decltype(FragmentInfoType::physicalTableId) const getPhysicalTableId() const {
    return fragment_info_.physicalTableId;
  }
  decltype(FragmentInfoType::fragmentId) const getFragmentId() const {
    return fragment_info_.fragmentId;
  }

  SQLTypeInfo getColumnType(const size_t col_idx) const;

  using Callback = std::function<void(const UpdateLogForFragment&, TableUpdateMetadata&)>;

  auto getResultSet() const { return rs_; }

 private:
  FragmentInfoType const& fragment_info_;
  size_t fragment_index_;
  std::shared_ptr<ResultSet> rs_;
};

using LLVMValueVector = std::vector<llvm::Value*>;

class QueryCompilationDescriptor;

std::ostream& operator<<(std::ostream&, FetchResult const&);

namespace ExecutorResourceMgr_Namespace {
class ExecutorResourceMgr;
struct ChunkRequestInfo;
struct ResourcePoolInfo;
};  // namespace ExecutorResourceMgr_Namespace

struct TemporaryTableSourceInfo {
  QueryPlanHash rel_alg_hash{EMPTY_HASHED_PLAN_DAG_KEY};
  QueryPlanHash query_plan_dag_hash{EMPTY_HASHED_PLAN_DAG_KEY};
  std::unordered_set<shared::TableKey> physical_table_keys;
};

using TemporaryTableSourceInfoMap = std::unordered_map<int32_t, TemporaryTableSourceInfo>;

extern bool g_enable_filtered_count_cache;

struct CardinalityCacheKey {
  CardinalityCacheKey(const RelAlgExecutionUnit& ra_exe_unit,
                      const std::string& cache_context = {},
                      const TemporaryTableSourceInfoMap* temporary_source_info = nullptr);

  bool operator==(const CardinalityCacheKey& other) const;

  size_t hash() const;

  bool containsTableKey(const shared::TableKey& table_key) const;

  bool isCacheable() const { return cacheable; }

 private:
  std::string key;
  size_t query_plan_dag_hash;
  std::unordered_set<shared::TableKey> table_keys;
  bool cacheable{true};
};

namespace std {
template <>
struct hash<CardinalityCacheKey> {
  size_t operator()(const CardinalityCacheKey& cache_key) const {
    return cache_key.hash();
  }
};
}  // namespace std

class Executor {
  static_assert(sizeof(float) == 4 && sizeof(double) == 8,
                "Host hardware not supported, unexpected size of float / double.");
  static_assert(sizeof(time_t) == 8,
                "Host hardware not supported, 64-bit time support is required.");

 public:
  using ExecutorId = size_t;
  static constexpr ExecutorId UNITARY_EXECUTOR_ID = 0;
  static constexpr ExecutorId INVALID_EXECUTOR_ID = SIZE_MAX;

  Executor(const ExecutorId id,
           Data_Namespace::DataMgr* data_mgr,
           const size_t block_size_x,
           const size_t grid_size_x,
           const size_t max_gpu_slab_size,
           const size_t max_cpu_slab_size,
           const std::string& debug_dir,
           const std::string& debug_file);

  std::string dumpCache() const;

  static void clearExternalCachesForTable(const bool for_update,
                                          const shared::TableKey& table,
                                          const ChunkKey& prefix) {
    const auto hash = boost::hash_value(prefix);
    ResultSetCacheInvalidator::invalidateCachesByTable(hash);
    if (for_update) {
      UpdateTriggeredCacheInvalidator::invalidateCachesByTable(hash);
    } else {
      DeleteTriggeredCacheInvalidator::invalidateCachesByTable(hash);
    }
    Executor::invalidateCardinalityCacheForTable(table);
  }

  static void clearExternalCaches(bool for_update,
                                  const TableDescriptor* td,
                                  const int current_db_id) {
    bool clearEntireCache = true;
    if (td) {
      const auto& table_chunk_key_prefix = td->getTableChunkKey(current_db_id);
      if (!table_chunk_key_prefix.empty()) {
        clearExternalCachesForTable(
            for_update, {current_db_id, td->tableId}, table_chunk_key_prefix);
        clearEntireCache = false;
      }
    }
    if (clearEntireCache) {
      ResultSetCacheInvalidator::invalidateCaches();
      if (for_update) {
        UpdateTriggeredCacheInvalidator::invalidateCaches();
      } else {
        DeleteTriggeredCacheInvalidator::invalidateCaches();
      }
      Executor::clearCardinalityCache();
    }
  }

  void reset(bool discard_runtime_modules_only = false);

  template <typename F>
  static void registerExtensionFunctions(F register_extension_functions) {
    // Don't want native code to vanish while executing:
    heavyai::unique_lock<heavyai::shared_mutex> flush_lock(execute_mutex_);
    // Blocks Executor::getExecutor:
    heavyai::unique_lock<heavyai::shared_mutex> lock(executors_cache_mutex_);
    // Lock registration to avoid
    // java.util.ConcurrentModificationException from calcite server
    // when client registrations arrive too fast.  Also blocks
    // Executor::get_rt_udf_module for retrieving runtime UDF/UDTF
    // module until this registration has rebuild it via
    // Executor::update_after_registration:
    std::lock_guard<std::mutex> register_lock(
        register_runtime_extension_functions_mutex_);

    // Reset all executors:
    for (auto& executor_item : Executor::executors_) {
      executor_item.second->reset(/*discard_runtime_modules_only=*/true);
    }
    // Call registration worker, see
    // DBHandler::register_runtime_extension_functions for details. In
    // short, updates Executor::extension_module_sources,
    // table_functions::TableFunctionsFactory, and registers runtime
    // extension functions with Calcite:
    register_extension_functions();

    // Update executors with registered LLVM modules:
    update_after_registration(/*update_runtime_modules_only=*/true);
  }

  static std::shared_ptr<Executor> getExecutor(
      const ExecutorId id,
      const std::string& debug_dir = "",
      const std::string& debug_file = "",
      const SystemParameters& system_parameters = SystemParameters());

  static void nukeCacheOfExecutors() {
    heavyai::unique_lock<heavyai::shared_mutex> flush_lock(
        execute_mutex_);  // don't want native code to vanish while executing
    heavyai::unique_lock<heavyai::shared_mutex> lock(executors_cache_mutex_);
    executors_.clear();
  }

  static void clearMemory(const Data_Namespace::MemoryLevel memory_level);

  static size_t getArenaBlockSize();

  static void addUdfIrToModule(const std::string& udf_ir_filename, const bool is_cuda_ir);

  enum class ExtModuleKinds {
    template_module,      // RuntimeFunctions.bc
    udf_cpu_module,       // Load-time UDFs for CPU execution
    udf_gpu_module,       // Load-time UDFs for GPU execution
    rt_udf_cpu_module,    // Run-time UDF/UDTFs for CPU execution
    rt_udf_gpu_module,    // Run-time UDF/UDTFs for GPU execution
    rt_geos_module,       // geos functions
    rt_libdevice_module,  // math library functions for GPU execution,
    rt_h3_module,         // H3 geo functions
    rt_dggs_module        // DGGS (S2/A5) geo constructors
  };
  // Globally available mapping of extension module sources. Not thread-safe.
  static std::map<ExtModuleKinds, std::string> extension_module_sources;
  static void initialize_extension_module_sources();

  // Convenience functions for retrieving executor-local extension modules, thread-safe:
  const std::unique_ptr<llvm::Module>& get_rt_module() const {
    return get_extension_module(ExtModuleKinds::template_module);
  }
  const std::unique_ptr<llvm::Module>& get_udf_module(bool is_gpu = false) const {
    return get_extension_module(
        (is_gpu ? ExtModuleKinds::udf_gpu_module : ExtModuleKinds::udf_cpu_module));
  }
  const std::unique_ptr<llvm::Module>& get_rt_udf_module(bool is_gpu = false) const {
    std::lock_guard<std::mutex> lock(
        Executor::register_runtime_extension_functions_mutex_);
    return get_extension_module(
        (is_gpu ? ExtModuleKinds::rt_udf_gpu_module : ExtModuleKinds::rt_udf_cpu_module));
  }
  const std::unique_ptr<llvm::Module>& get_geos_module() const {
    return get_extension_module(ExtModuleKinds::rt_geos_module);
  }
  const std::unique_ptr<llvm::Module>& get_h3_module() const {
    return get_extension_module(ExtModuleKinds::rt_h3_module);
  }
  const std::unique_ptr<llvm::Module>& get_dggs_module() const {
    return get_extension_module(ExtModuleKinds::rt_dggs_module);
  }
  const std::unique_ptr<llvm::Module>& get_libdevice_module() const {
    return get_extension_module(ExtModuleKinds::rt_libdevice_module);
  }

  bool has_rt_module() const {
    return has_extension_module(ExtModuleKinds::template_module);
  }
  bool has_udf_module(bool is_gpu = false) const {
    return has_extension_module(
        (is_gpu ? ExtModuleKinds::udf_gpu_module : ExtModuleKinds::udf_cpu_module));
  }
  bool has_rt_udf_module(bool is_gpu = false) const {
    return has_extension_module(
        (is_gpu ? ExtModuleKinds::rt_udf_gpu_module : ExtModuleKinds::rt_udf_cpu_module));
  }
  bool has_geos_module() const {
    return has_extension_module(ExtModuleKinds::rt_geos_module);
  }
  bool has_h3_module() const {
    return has_extension_module(ExtModuleKinds::rt_h3_module);
  }
  bool has_dggs_module() const {
    return has_extension_module(ExtModuleKinds::rt_dggs_module);
  }
  bool has_libdevice_module() const {
    return has_extension_module(ExtModuleKinds::rt_libdevice_module);
  }

  /**
   * Returns pointer to the intermediate tables vector currently stored by this executor.
   */
  const TemporaryTables* getTemporaryTables() { return temporary_tables_; }

  /**
   * Returns a string dictionary proxy using the currently active row set memory owner.
   */
  StringDictionaryProxy* getStringDictionaryProxy(const shared::StringDictKey& dict_key,
                                                  const bool with_generation) const {
    CHECK(row_set_mem_owner_);
    return getStringDictionaryProxy(dict_key, row_set_mem_owner_, with_generation);
  }

  StringDictionaryProxy* getStringDictionaryProxy(
      const shared::StringDictKey& dict_key,
      const std::shared_ptr<RowSetMemoryOwner> row_set_mem_owner,
      const bool with_generation) const;

  const StringDictionaryProxy::IdMap* getStringProxyTranslationMap(
      const shared::StringDictKey& source_dict_key,
      const shared::StringDictKey& dest_dict_key,
      const RowSetMemoryOwner::StringTranslationType translation_type,
      const std::vector<StringOps_Namespace::StringOpInfo>& string_op_infos,
      std::shared_ptr<RowSetMemoryOwner> row_set_mem_owner,
      const bool with_generation) const;

  const StringDictionaryProxy::IdMap* getJoinIntersectionStringProxyTranslationMap(
      const StringDictionaryProxy* source_proxy,
      StringDictionaryProxy* dest_proxy,
      const std::vector<StringOps_Namespace::StringOpInfo>& source_string_op_infos,
      const std::vector<StringOps_Namespace::StringOpInfo>& dest_source_string_op_infos,
      std::shared_ptr<RowSetMemoryOwner> row_set_mem_owner) const;

  const StringDictionaryProxy::TranslationMap<Datum>* getStringProxyNumericTranslationMap(
      const shared::StringDictKey& source_dict_key,
      const std::vector<StringOps_Namespace::StringOpInfo>& string_op_infos,
      std::shared_ptr<RowSetMemoryOwner> row_set_mem_owner,
      const bool with_generation) const;

  bool isCPUOnly() const;

  bool containsLeftDeepOuterJoin() const {
    return cgen_state_->contains_left_deep_outer_join_;
  }

  const ColumnDescriptor* getColumnDescriptor(const Analyzer::ColumnVar*) const;
  std::optional<int32_t> getStoredEmptyTextId(const Analyzer::ColumnVar*) const;

  const ColumnDescriptor* getPhysicalColumnDescriptor(const Analyzer::ColumnVar*,
                                                      int) const;

  Data_Namespace::DataMgr* getDataMgr() const {
    CHECK(data_mgr_);
    return data_mgr_;
  }

  const std::shared_ptr<RowSetMemoryOwner> getRowSetMemoryOwner() const;

  const TemporaryTables* getTemporaryTables() const;

  Fragmenter_Namespace::TableInfo getTableInfo(const shared::TableKey& table_key) const;

  const TableGeneration& getTableGeneration(const shared::TableKey& table_key) const;

  ExpressionRange getColRange(const PhysicalInput&) const;

  size_t getNumBytesForFetchedRow(
      const std::set<shared::TableKey>& table_keys_to_fetch) const;

  std::map<shared::ColumnKey, size_t> getColumnByteWidthMap(
      const std::set<shared::TableKey>& table_ids_to_fetch,
      const bool include_lazy_fetched_cols) const;

  /**
   * @brief Determines a unique list of chunks and their associated byte sizes for a given
   * query plan
   *
   * Called by Executor::launchKernelsViaResourceMgr
   *
   * Note that we currently need the kernel's fragment lists generated in
   * Executor::createKernels (which calls
   * QueryFragmentDescriptor::buildFragmentKernelMap), but would be nice to hoist that
   * logic out so that we could call this earlier, i.e. before compilation such that we
   * don't waste compilation cycles in an attempt to run a query on GPU, only to see there
   * are insufficient resources for it and it must be kicked to CPU
   *
   * Note this method currently has two key limitations:
   * 1. Only accounts for chunks in the lhs table if a join is involved.
   * 2. Conservatively estimates that column widths for intermediate results are always
   * 8 bytes, when in some cases they may have a lower byte width.
   *
   * @param device_type - specifies whether the query needs CPU or GPU buffer pool memory
   * @param input_descs - tables needed by the query
   * @param query_infos
   * @param kernel_fragment_lists
   * @return ExecutorResourceMgr_Namespace::ChunkRequestInfo - contains various info used
   * by ExecutorResourceMgr to gate (and soon optimize scheduling of) query step resource
   * requests.
   */
  ExecutorResourceMgr_Namespace::ChunkRequestInfo getChunkRequestInfo(
      const ExecutorDeviceType device_type,
      const std::vector<InputDescriptor>& input_descs,
      const std::vector<InputTableInfo>& query_infos,
      const std::vector<std::pair<int32_t, FragmentsList>>& device_fragment_lists) const;

  bool hasLazyFetchColumns(const std::vector<Analyzer::Expr*>& target_exprs) const;
  std::vector<ColumnLazyFetchInfo> getColLazyFetchInfo(
      const std::vector<Analyzer::Expr*>& target_exprs,
      bool may_use_storage_local_rowid,
      const QueryMemoryDescriptor* output_layout = nullptr) const;

  void unregisterActiveModule(int device_id) const;
  void interrupt(const QuerySessionId& query_session = "",
                 const QuerySessionId& interrupt_session = "");
  void resetInterrupt();
  CpuKernelInterruptScope registerCpuKernelInterrupt(bool runtime, bool watchdog);
  std::shared_ptr<const std::atomic_bool> registerUnitaryReductionInterrupt(
      const QuerySessionId& session,
      const std::string& submitted);
  CpuKernelInterruptScope::Binding reductionWatchdogBinding() const {
    auto binding = CpuKernelInterruptScope::current();
    binding.watchdog = &interrupted_;
    return binding;
  }

#ifdef HAVE_CUDA
  void registerGpuKernelInterrupt(CUmodule module,
                                  int device_id,
                                  CUstream stream,
                                  bool runtime,
                                  unsigned watchdog_time_limit) const;
#endif

  // only for testing usage
  void enableRuntimeQueryInterrupt(const double runtime_query_check_freq,
                                   const unsigned pending_query_check_freq) const;

  int8_t warpSize() const;
  unsigned gridSize() const;
  void setGridSize(unsigned grid_size);
  void resetGridSize();
  unsigned numBlocksPerMP() const;
  unsigned blockSize() const;
  void setBlockSize(unsigned block_size);
  void resetBlockSize();
  size_t maxGpuSlabSize() const;
  size_t maxCpuSlabSize() const;
  ResultSetColumnCache* activeResultSetColumnCache() const {
    return active_result_set_column_cache_;
  }

  ResultSetPtr executeWorkUnit(size_t& max_groups_buffer_entry_guess,
                               const bool is_agg,
                               const std::vector<InputTableInfo>&,
                               const RelAlgExecutionUnit&,
                               const CompilationOptions&,
                               const ExecutionOptions& options,
                               RenderInfo* render_info,
                               const bool has_cardinality_estimation,
                               ColumnCacheMap& column_cache,
                               ResultSetColumnCache* result_set_column_cache = nullptr);

  TableUpdateMetadata executeUpdate(const RelAlgExecutionUnit& ra_exe_unit,
                                    const std::vector<InputTableInfo>& table_infos,
                                    const TableDescriptor* updated_table_desc,
                                    const CompilationOptions& co,
                                    const ExecutionOptions& eo,
                                    const Catalog_Namespace::Catalog& cat,
                                    std::shared_ptr<RowSetMemoryOwner> row_set_mem_owner,
                                    const UpdateLogForFragment::Callback& cb,
                                    const bool is_agg);

  void addTransientStringLiterals(
      const RelAlgExecutionUnit& ra_exe_unit,
      const std::shared_ptr<RowSetMemoryOwner>& row_set_mem_owner);

  bool buildTemporaryStringDictionaryIfNecessary(const Analyzer::Expr* expr);

  void clearDevicesToUse();

  void fixupAvailableDevicesToProcessForCpuQuery();

  bool isDevicesToUseInitialized() const;

  void determineAvailableDevicesToProcessQuery(
      const RelAlgNode* query_step_root_node,
      std::vector<InputTableInfo> const& input_table_info,
      size_t const query_step_idx,
      ExecutorDeviceType device_type);

  std::set<int> const& getAvailableDevicesToProcessQuery() const;

  void mockDeviceIdSelectionLogicToOnlyUseSingleDevice();

  void logSystemCPUMemoryStatus(std::string const& tag, size_t const thread_idx) const;

  void logSystemGPUMemoryStatus(std::string const& tag, size_t const thread_idx) const;

 private:
  void clearMetaInfoCache();

  // Generate code for a window function target.
  llvm::Value* codegenWindowFunction(const size_t target_index,
                                     const CompilationOptions& co);

  llvm::Value* codegenConditionalAggregateCondValSelector(
      llvm::Value* cond_lv,
      SQLAgg const aggKind,
      CompilationOptions const& co) const;

  // Generate code for an aggregate window function target.
  llvm::Value* codegenWindowFunctionAggregate(CodeGenerator* code_generator,
                                              const CompilationOptions& co);

  llvm::Value* codegenPrecomputedWindowOutput(
      const WindowFunctionContext* window_func_context,
      const CompilationOptions& co,
      llvm::Value* pos_arg);

  // The aggregate state requires a state reset when starting a new partition. Generate
  // the new partition check and return the continuation basic block.
  std::pair<llvm::BasicBlock*, llvm::Value*> codegenWindowResetStateControlFlow(
      CodeGenerator* code_generator,
      const CompilationOptions& co);

  // Generate code for initializing the state of a window aggregate.
  void codegenWindowFunctionStateInit(CodeGenerator* code_generator,
                                      const CompilationOptions& co,
                                      llvm::Value* aggregate_state);

  // Generates the required calls for an aggregate window function and returns the final
  // result.
  llvm::Value* codegenWindowFunctionAggregateCalls(llvm::Value* aggregate_state,
                                                   const CompilationOptions& co);

  // Generate code for computing window navigation function on frame
  llvm::Value* codegenWindowNavigationFunctionOnFrame(const CompilationOptions& co);

  // Generate code for computing current partition index from a given row_pos
  llvm::Value* codegenCurrentPartitionIndex(
      const WindowFunctionContext* window_func_context,
      CodeGenerator* code_generator,
      const CompilationOptions& co,
      llvm::Value* current_row_pos_lv);

  // Generate code to analyze user-given window frame bound expr
  llvm::Value* codegenFrameBoundExpr(const Analyzer::WindowFunction* window_func,
                                     const Analyzer::WindowFrame* frame_bound,
                                     CodeGenerator& code_generator,
                                     const CompilationOptions& co);

  // Generate code for a given frame bound
  llvm::Value* codegenFrameBound(
      bool for_start_bound,
      bool for_range_mode,
      bool for_window_frame_naviation,
      const Analyzer::WindowFrame* frame_bound,
      bool is_timestamp_type_frame,
      llvm::Value* order_key_null_val,
      const WindowFunctionCtx::WindowFrameBoundFuncLLVMArgs& args);

  std::pair<std::string, llvm::Value*> codegenLoadOrderKeyBufPtr(
      WindowFunctionContext* window_func_context,
      CodeGenerator* code_generator,
      const CompilationOptions& co) const;

  // Generate code to load null range of the window partition
  std::pair<llvm::Value*, llvm::Value*> codegenFrameNullRange(
      WindowFunctionContext* window_func_context,
      CodeGenerator* code_generator,
      const CompilationOptions& co,
      llvm::Value* partition_index_lv) const;

  // Generate codes for loading various buffers of window partitions
  WindowFunctionCtx::WindowPartitionBufferLLVMArgs codegenLoadPartitionBuffers(
      WindowFunctionContext* window_func_context,
      CodeGenerator* code_generator,
      const CompilationOptions& co,
      llvm::Value* partition_index_lv) const;

  // Generate code for computing a window frame bound
  std::pair<llvm::Value*, llvm::Value*> codegenWindowFrameBounds(
      WindowFunctionContext* window_func_context,
      const Analyzer::WindowFrame* frame_start_bound,
      const Analyzer::WindowFrame* frame_end_bound,
      llvm::Value* order_key_col_null_val_lv,
      WindowFunctionCtx::WindowFrameBoundFuncLLVMArgs& args,
      CodeGenerator& code_generator);

  // Generate codes for computing a pair of window frame bounds
  std::pair<llvm::Value*, llvm::Value*> codegenFrameBoundRange(
      const Analyzer::WindowFunction* window_func,
      CodeGenerator& code_generator,
      const CompilationOptions& co);

  // frequently used utility functions to generate code for window framing
  std::vector<llvm::Value*> prepareRowModeFuncArgs(
      bool for_start_bound,
      SqlWindowFrameBoundType bound_type,
      const WindowFunctionCtx::WindowFrameBoundFuncLLVMArgs& args) const;
  std::vector<llvm::Value*> prepareRangeModeFuncArgs(
      bool for_start_bound,
      const Analyzer::WindowFrame* frame_bound,
      bool is_timestamp_type_frame,
      llvm::Value* order_key_null_val,
      const WindowFunctionCtx::WindowFrameBoundFuncLLVMArgs& frame_args) const;
  const std::string getOrderKeyTypeName(WindowFunctionContext* window_func_context) const;
  llvm::Value* codegenLoadCurrentValueFromColBuf(
      WindowFunctionContext* window_func_context,
      CodeGenerator& code_generator,
      WindowFunctionCtx::WindowFrameBoundFuncLLVMArgs& args) const;
  size_t getOrderKeySize(WindowFunctionContext* window_func_context) const;
  const SQLTypeInfo getFirstOrderColTypeInfo(
      WindowFunctionContext* window_func_context) const;
  std::string getFramingFuncName(const std::string& bound_type,
                                 const std::string& order_col_type,
                                 const std::string& op_type,
                                 bool for_timestamp_type) const;

  // The AVG window function requires some post-processing: the sum is divided by count
  // and the result is stored back for the current row.
  void codegenWindowAvgEpilogue(CodeGenerator* code_generator,
                                const CompilationOptions& co,
                                llvm::Value* crt_val,
                                llvm::Value* window_func_null_val);

  // Generates code which loads the current aggregate value for the window context.
  llvm::Value* codegenAggregateWindowState(CodeGenerator* code_generator,
                                           const CompilationOptions& co,
                                           llvm::Value* aggregate_state);

  llvm::Value* aggregateWindowStatePtr(CodeGenerator* code_generator,
                                       const CompilationOptions& co);

  CudaMgr_Namespace::CudaMgr* cudaMgr() const {
    CHECK(data_mgr_);
    auto cuda_mgr = data_mgr_->getCudaMgr();
    CHECK(cuda_mgr);
    return cuda_mgr;
  }

  bool needFetchAllFragments(const InputColDescriptor& col_desc,
                             const RelAlgExecutionUnit& ra_exe_unit,
                             const FragmentsList& selected_fragments,
                             const std::map<shared::TableKey, const TableFragments*>&
                                 all_tables_fragments) const;

  bool needLinearizeAllFragments(const ColumnDescriptor* cd,
                                 const InputColDescriptor& inner_col_desc,
                                 const RelAlgExecutionUnit& ra_exe_unit,
                                 const FragmentsList& selected_fragments,
                                 const Data_Namespace::MemoryLevel memory_level,
                                 const size_t physical_fragment_count) const;

  using PerFragmentCallBack =
      std::function<void(ResultSetPtr, const Fragmenter_Namespace::FragmentInfo&)>;

  /**
   * @brief Compiles and dispatches a work unit per fragment processing results with the
   * per fragment callback.
   * Currently used for computing metrics over fragments (metadata).
   */
  void executeWorkUnitPerFragment(const RelAlgExecutionUnit& ra_exe_unit,
                                  const InputTableInfo& table_info,
                                  const CompilationOptions& co,
                                  const ExecutionOptions& eo,
                                  const Catalog_Namespace::Catalog& cat,
                                  PerFragmentCallBack& cb,
                                  const std::set<size_t>& fragment_indexes_param);

  ResultSetPtr executeExplain(const QueryCompilationDescriptor&);

  /**
   * @brief Compiles and dispatches a table function; that is, a function that takes as
   * input one or more columns and returns a ResultSet, which can be parsed by subsequent
   * execution steps
   */
  ResultSetPtr executeTableFunction(const TableFunctionExecutionUnit exe_unit,
                                    const std::vector<InputTableInfo>& table_infos,
                                    const CompilationOptions& co,
                                    const ExecutionOptions& eo,
                                    gfx::GfxContext* gfx_context);

  ExecutorDeviceType getDeviceTypeForTargets(
      const RelAlgExecutionUnit& ra_exe_unit,
      const ExecutorDeviceType requested_device_type);

  ResultSetPtr collectAllDeviceResults(
      SharedKernelContext& shared_context,
      const RelAlgExecutionUnit& ra_exe_unit,
      const QueryMemoryDescriptor& query_mem_desc,
      const ExecutorDeviceType device_type,
      std::shared_ptr<RowSetMemoryOwner> row_set_mem_owner);

  ResultSetPtr collectAllDeviceShardedTopResults(
      SharedKernelContext& shared_context,
      const RelAlgExecutionUnit& ra_exe_unit,
      const ExecutorDeviceType device_type) const;

  std::unordered_map<shared::TableKey, const Analyzer::BinOper*> getInnerTabIdToJoinCond()
      const;

  /**
   * Determines execution dispatch mode and required fragments for a given query step,
   * then creates kernels to execute the query and returns them for launch.
   */
  std::vector<std::unique_ptr<ExecutionKernel>> createKernels(
      SharedKernelContext& shared_context,
      const RelAlgExecutionUnit& ra_exe_unit,
      ColumnFetcher& column_fetcher,
      const std::vector<InputTableInfo>& table_infos,
      const ExecutionOptions& eo,
      const bool is_agg,
      const bool allow_single_frag_table_opt,
      const QueryCompilationDescriptor& query_comp_desc,
      const QueryMemoryDescriptor& query_mem_desc,
      RenderInfo* render_info);

  /**
   * Launches execution kernels created by `createKernels` asynchronously using a thread
   * pool.
   */
  void launchKernelsImpl(SharedKernelContext& shared_context,
                         std::vector<std::unique_ptr<ExecutionKernel>>&& kernels,
                         const ExecutorDeviceType device_type,
                         const size_t requested_num_threads);

  void launchKernelsLocked(SharedKernelContext& shared_context,
                           std::vector<std::unique_ptr<ExecutionKernel>>&& kernels,
                           const ExecutorDeviceType device_type,
                           const size_t batch_limit);

  /**
   * @brief Launches a vector of kernels for a given query step,
   * gated/scheduled by ExecutorResourceMgr.
   *
   * This function first calculates the neccessary CPU, GPU, result set
   * memory and buffer pool memory neccessary for the query, which it then requests
   * from ExecutorResourceMgr. The query thread will be conditionally put into
   * a wait state until there are enough resources to execute the query,
   * which might or might not be concurrently with other query steps,
   * depending on the resource grant policies in place and the resources
   * needed by this thread's query step and all other in-flight queries
   * requesting resources. After the thread is given the green light by
   * ExecutorResourceMgr, it then calls launchKernelsImpl which does the actual
   * work of launching the kernels.
   *
   * @param shared_context - used to obtain InputTableInfo vector (query_infos) used for
   * input chunk calculation
   * @param kernels - vector of kernels that will be launched, one per fragment for CPU
   * execution, but can be multi-fragment (one per device) for GPU execution
   * @param device_type - specifies whether the query step should run on CPU or GPU
   * @param input_descs - neccessary to get the input table and column ids for a query for
   * input chunk calculation
   * @param query_mem_desc - neccessary to get result set size per kernel
   */
  void launchKernelsViaResourceMgr(
      SharedKernelContext& shared_context,
      std::vector<std::unique_ptr<ExecutionKernel>>&& kernels,
      const ExecutorDeviceType device_type,
      const std::vector<InputDescriptor>& input_descs,
      const QueryMemoryDescriptor& query_mem_desc,
      const kernel_launch::Policy& policy,
      const bool can_stream_kernel_results,
      const size_t available_cpus);

  std::vector<size_t> getTableFragmentIndices(
      const RelAlgExecutionUnit& ra_exe_unit,
      const ExecutorDeviceType device_type,
      const size_t table_idx,
      const size_t outer_frag_idx,
      std::map<shared::TableKey, const TableFragments*>& selected_tables_fragments,
      const std::unordered_map<shared::TableKey, const Analyzer::BinOper*>&
          inner_table_id_to_join_condition);

  bool skipFragmentPair(
      const Fragmenter_Namespace::FragmentInfo& outer_fragment_info,
      const Fragmenter_Namespace::FragmentInfo& inner_fragment_info,
      const int inner_table_id,
      const std::unordered_map<shared::TableKey, const Analyzer::BinOper*>&
          inner_table_id_to_join_condition,
      const RelAlgExecutionUnit& ra_exe_unit,
      const ExecutorDeviceType device_type);

  FetchResult fetchChunks(const ColumnFetcher&,
                          const RelAlgExecutionUnit& ra_exe_unit,
                          const int device_id,
                          const Data_Namespace::MemoryLevel,
                          const std::map<shared::TableKey, const TableFragments*>&,
                          const FragmentsList& selected_fragments,
                          std::list<ChunkIter>&,
                          std::list<std::shared_ptr<Chunk_NS::Chunk>>&,
                          DeviceAllocator* device_allocator,
                          const size_t thread_idx,
                          const bool allow_runtime_interrupt);

  FetchResult fetchUnionChunks(const ColumnFetcher&,
                               const RelAlgExecutionUnit& ra_exe_unit,
                               const int device_id,
                               const Data_Namespace::MemoryLevel,
                               const std::map<shared::TableKey, const TableFragments*>&,
                               const FragmentsList& selected_fragments,
                               std::list<ChunkIter>&,
                               std::list<std::shared_ptr<Chunk_NS::Chunk>>&,
                               DeviceAllocator* device_allocator,
                               const size_t thread_idx,
                               const bool allow_runtime_interrupt);

  FetchResultFragmentInfo getAllFragmentInfo(
      const RelAlgExecutionUnit& ra_exe_unit,
      const CartesianProduct<std::vector<std::vector<size_t>>>& frag_ids_crossjoin,
      const std::vector<InputDescriptor>& input_descs,
      const FragmentsList& selected_fragments,
      const std::map<shared::TableKey, const TableFragments*>& all_tables_fragments);

  void buildSelectedFragsMapping(
      std::vector<std::vector<size_t>>& selected_fragments_crossjoin,
      std::vector<size_t>& local_col_to_frag_pos,
      const std::list<std::shared_ptr<const InputColDescriptor>>& col_global_ids,
      const FragmentsList& selected_fragments,
      const RelAlgExecutionUnit& ra_exe_unit,
      const std::map<shared::TableKey, const TableFragments*>& all_tables_fragments);

  void buildSelectedFragsMappingForUnion(
      std::vector<std::vector<size_t>>& selected_fragments_crossjoin,
      const FragmentsList& selected_fragments,
      const RelAlgExecutionUnit& ra_exe_unit);

  std::vector<size_t> getFragmentCount(
      const FragmentsList& selected_fragments,
      const size_t scan_idx,
      const RelAlgExecutionUnit& ra_exe_unit,
      const std::map<shared::TableKey, const TableFragments*>& all_tables_fragments);

  // pass nullptr to results if it shouldn't be extracted from the execution context
  int32_t executePlanWithGroupBy(const RelAlgExecutionUnit& ra_exe_unit,
                                 const CompilationResult&,
                                 const bool hoist_literals,
                                 ResultSetPtr* results,
                                 const ExecutorDeviceType device_type,
                                 std::vector<std::vector<const int8_t*>>& col_buffers,
                                 const std::vector<size_t> outer_tab_frag_ids,
                                 QueryExecutionContext*,
                                 const FetchResultFragmentInfo& fragment_info,
                                 Data_Namespace::DataMgr*,
                                 const int device_id,
                                 const shared::TableKey& outer_table_key,
                                 const int64_t limit,
                                 const uint32_t start_rowid,
                                 const uint32_t num_tables,
                                 const bool with_dynamic_watchdog,
                                 const unsigned dynamic_watchdog_time_limit,
                                 const bool allow_runtime_interrupt,
                                 RenderInfo* render_info,
                                 const bool optimize_cuda_block_and_grid_sizes,
                                 const int64_t rows_to_process = -1);
  // pass nullptr to results if it shouldn't be extracted from the execution context
  int32_t executePlanWithoutGroupBy(const RelAlgExecutionUnit& ra_exe_unit,
                                    const CompilationResult&,
                                    const bool hoist_literals,
                                    ResultSetPtr* results,
                                    const std::vector<Analyzer::Expr*>& target_exprs,
                                    const ExecutorDeviceType device_type,
                                    std::vector<std::vector<const int8_t*>>& col_buffers,
                                    QueryExecutionContext* query_exe_context,
                                    const FetchResultFragmentInfo& fragment_info,
                                    Data_Namespace::DataMgr* data_mgr,
                                    const int device_id,
                                    const uint32_t start_rowid,
                                    const uint32_t num_tables,
                                    const bool with_dynamic_watchdog,
                                    const unsigned dynamic_watchdog_time_limit,
                                    const bool allow_runtime_interrupt,
                                    RenderInfo* render_info,
                                    const bool optimize_cuda_block_and_grid_sizes,
                                    const int64_t rows_to_process = -1);

 public:  // Temporary, ask saman about this
  static std::pair<int64_t, int32_t> reduceResults(const SQLAgg agg,
                                                   const SQLTypeInfo& ti,
                                                   const int64_t agg_init_val,
                                                   const int8_t out_byte_width,
                                                   const int64_t* out_vec,
                                                   const size_t out_vec_sz,
                                                   const bool is_group_by,
                                                   const bool float_argument_input);

 private:
  ResultSetPtr resultsUnion(SharedKernelContext& shared_context,
                            const RelAlgExecutionUnit& ra_exe_unit);
  std::vector<int8_t*> getJoinHashTablePtrs(const ExecutorDeviceType device_type,
                                            const int device_id);
  ResultSetPtr reduceMultiDeviceResults(
      const RelAlgExecutionUnit&,
      std::vector<std::pair<ResultSetPtr, std::vector<size_t>>>& all_fragment_results,
      std::shared_ptr<RowSetMemoryOwner>,
      const QueryMemoryDescriptor&,
      const std::vector<InputTableInfo>&) const;
  std::vector<std::pair<ResultSetPtr, std::vector<size_t>>>
  getUniqueThreadSharedResultSets(
      const std::vector<std::pair<ResultSetPtr, std::vector<size_t>>>& results_per_device)
      const;
  ResultSetPtr reduceMultiDeviceResultSets(
      std::vector<std::pair<ResultSetPtr, std::vector<size_t>>>& all_fragment_results,
      std::shared_ptr<RowSetMemoryOwner>,
      const QueryMemoryDescriptor&,
      const RelAlgExecutionUnit&,
      const std::vector<InputTableInfo>&) const;
  ResultSetPtr reduceSpeculativeTopN(
      const RelAlgExecutionUnit&,
      std::vector<std::pair<ResultSetPtr, std::vector<size_t>>>& all_fragment_results,
      std::shared_ptr<RowSetMemoryOwner>,
      const QueryMemoryDescriptor&) const;

  ResultSetPtr executeWorkUnitImpl(size_t& max_groups_buffer_entry_guess,
                                   const bool is_agg,
                                   const bool allow_single_frag_table_opt,
                                   const std::vector<InputTableInfo>&,
                                   const RelAlgExecutionUnit&,
                                   const CompilationOptions&,
                                   const ExecutionOptions& options,
                                   std::shared_ptr<RowSetMemoryOwner>,
                                   RenderInfo* render_info,
                                   const bool has_cardinality_estimation,
                                   ColumnCacheMap& column_cache,
                                   ResultSetColumnCache* result_set_column_cache);

  std::vector<llvm::Value*> inlineHoistedLiterals();

  void AutoTrackBuffersInRuntimeIR();

  std::tuple<CompilationResult, std::unique_ptr<QueryMemoryDescriptor>> compileWorkUnit(
      const std::vector<InputTableInfo>& query_infos,
      const PlanState::DeletedColumnsMap& deleted_cols_map,
      const RelAlgExecutionUnit& ra_exe_unit,
      const CompilationOptions& co,
      const ExecutionOptions& eo,
      const CudaMgr_Namespace::CudaMgr* cuda_mgr,
      const bool allow_lazy_fetch,
      std::shared_ptr<RowSetMemoryOwner>,
      const size_t max_groups_buffer_entry_count,
      const int8_t crt_min_byte_width,
      const bool has_cardinality_estimation,
      ColumnCacheMap& column_cache,
      RenderInfo* render_info = nullptr);
  // Generate code to skip the deleted rows in the outermost table.
  llvm::BasicBlock* codegenSkipDeletedOuterTableRow(
      const RelAlgExecutionUnit& ra_exe_unit,
      const CompilationOptions& co);
  std::vector<JoinLoop> buildJoinLoops(RelAlgExecutionUnit& ra_exe_unit,
                                       const CompilationOptions& co,
                                       const ExecutionOptions& eo,
                                       const std::vector<InputTableInfo>& query_infos,
                                       ColumnCacheMap& column_cache);
  // Create a callback which hoists left hand side filters above the join for left joins,
  // eliminating extra computation of the probe and matches if the row does not pass the
  // filters
  JoinLoop::HoistedFiltersCallback buildHoistLeftHandSideFiltersCb(
      const RelAlgExecutionUnit& ra_exe_unit,
      const size_t level_idx,
      const shared::TableKey& inner_table_key,
      const CompilationOptions& co);
  // Create a callback which generates code which returns true iff the row on the given
  // level is deleted.
  std::function<llvm::Value*(const std::vector<llvm::Value*>&, llvm::Value*)>
  buildIsDeletedCb(const RelAlgExecutionUnit& ra_exe_unit,
                   const size_t level_idx,
                   const CompilationOptions& co);
  // Builds a join hash table for the provided conditions on the current level.
  // Returns null iff on failure and provides the reasons in `fail_reasons`.
  std::shared_ptr<HashJoin> buildCurrentLevelHashTable(
      const JoinCondition& current_level_join_conditions,
      size_t level_idx,
      RelAlgExecutionUnit& ra_exe_unit,
      const CompilationOptions& co,
      const std::vector<InputTableInfo>& query_infos,
      ColumnCacheMap& column_cache,
      std::vector<std::string>& fail_reasons);
  void redeclareFilterFunction();
  llvm::Value* addJoinLoopIterator(const std::vector<llvm::Value*>& prev_iters,
                                   const size_t level_idx);
  void codegenJoinLoops(const std::vector<JoinLoop>& join_loops,
                        const RelAlgExecutionUnit& ra_exe_unit,
                        GroupByAndAggregate& group_by_and_aggregate,
                        llvm::Function* query_func,
                        llvm::BasicBlock* entry_bb,
                        QueryMemoryDescriptor& query_mem_desc,
                        const CompilationOptions& co,
                        const ExecutionOptions& eo);
  bool compileBody(const RelAlgExecutionUnit& ra_exe_unit,
                   GroupByAndAggregate& group_by_and_aggregate,
                   QueryMemoryDescriptor& query_mem_desc,
                   const CompilationOptions& co,
                   const GpuSharedMemoryContext& gpu_smem_context = {});

  void createErrorCheckControlFlow(llvm::Function* query_func,
                                   bool run_with_dynamic_watchdog,
                                   bool run_with_allowing_runtime_interrupt,
                                   const std::vector<JoinLoop>& join_loops,
                                   ExecutorDeviceType device_type,
                                   const std::vector<InputTableInfo>& input_table_infos);

  void insertErrorCodeChecker(llvm::Function* query_func,
                              unsigned const error_code_idx,
                              bool hoist_literals,
                              bool allow_runtime_query_interrupt);

  void preloadFragOffsets(const std::vector<InputDescriptor>& input_descs,
                          const std::vector<InputTableInfo>& query_infos);

  struct JoinHashTableOrError {
    std::shared_ptr<HashJoin> hash_table;
    std::string fail_reason;
  };

  JoinHashTableOrError buildHashTableForQualifier(
      const std::shared_ptr<Analyzer::BinOper>& qual_bin_oper,
      const std::vector<InputTableInfo>& query_infos,
      const MemoryLevel memory_level,
      const JoinType join_type,
      const HashType preferred_hash_type,
      ColumnCacheMap& column_cache,
      const HashTableBuildDagMap& hashtable_build_dag_map,
      const RegisteredQueryHint& query_hint,
      const TableIdToNodeMap& table_id_to_node_map,
      const std::list<std::shared_ptr<Analyzer::Expr>>& build_side_quals = {},
      bool payload_free_unique_probe = false);
  void nukeOldState(const bool allow_lazy_fetch,
                    const std::vector<InputTableInfo>& query_infos,
                    const PlanState::DeletedColumnsMap& deleted_cols_map,
                    const RelAlgExecutionUnit* ra_exe_unit);

  std::shared_ptr<CompilationContext> optimizeAndCodegenCPU(
      llvm::Function*,
      llvm::Function*,
      const std::unordered_set<llvm::Function*>&,
      const CompilationOptions&);
  std::shared_ptr<CompilationContext> optimizeAndCodegenGPU(
      llvm::Function*,
      llvm::Function*,
      std::unordered_set<llvm::Function*>&,
      const bool no_inline,
      const CudaMgr_Namespace::CudaMgr* cuda_mgr,
      const bool is_gpu_smem_used,
      std::string grouped_smem_callee_ir,
      const CompilationOptions&);
  std::string generatePTX(const std::string&) const;
  void initializeNVPTXBackend() const;

  uint64_t deviceCycles(int device_id, unsigned milliseconds) const;

  struct GroupColLLVMValue {
    llvm::Value* translated_value;
    llvm::Value* original_value;
  };

  GroupColLLVMValue groupByColumnCodegen(Analyzer::Expr* group_by_col,
                                         const size_t col_width,
                                         const CompilationOptions&,
                                         const bool translate_null_val,
                                         const int64_t translated_null_val,
                                         DiamondCodegen&,
                                         std::stack<llvm::BasicBlock*>&,
                                         const bool thread_mem_shared);

  llvm::Value* castToFP(llvm::Value*,
                        SQLTypeInfo const& from_ti,
                        SQLTypeInfo const& to_ti);
  llvm::Value* castToIntPtrTyIn(llvm::Value* val, const size_t bit_width);

  std::tuple<RelAlgExecutionUnit, PlanState::DeletedColumnsMap> addDeletedColumn(
      const RelAlgExecutionUnit& ra_exe_unit,
      const CompilationOptions& co);

  bool isFragmentFullyDeleted(const InputDescriptor& table_desc,
                              const Fragmenter_Namespace::FragmentInfo& fragment);

  FragmentSkipStatus canSkipFragmentForFpQual(
      const Analyzer::BinOper* comp_expr,
      const Analyzer::ColumnVar* lhs_col,
      const Fragmenter_Namespace::FragmentInfo& fragment,
      const Analyzer::Constant* rhs_const) const;

  std::pair<bool, int64_t> skipFragment(
      const InputDescriptor& table_desc,
      const Fragmenter_Namespace::FragmentInfo& frag_info,
      const std::list<std::shared_ptr<Analyzer::Expr>>& simple_quals,
      const std::vector<uint64_t>& frag_offsets,
      const size_t frag_idx);

  std::pair<bool, int64_t> skipFragmentInnerJoins(
      const InputDescriptor& table_desc,
      const RelAlgExecutionUnit& ra_exe_unit,
      const Fragmenter_Namespace::FragmentInfo& fragment,
      const std::vector<uint64_t>& frag_offsets,
      const size_t frag_idx);

  AggregatedColRange computeColRangesCache(
      const std::unordered_set<PhysicalInput>& phys_inputs);
  StringDictionaryGenerations computeStringDictionaryGenerations(
      const std::unordered_set<PhysicalInput>& phys_inputs);
  TableGenerations computeTableGenerations(
      const std::unordered_set<shared::TableKey>& phys_table_keys);

 public:
  void setupCaching(const std::unordered_set<PhysicalInput>& phys_inputs,
                    const std::unordered_set<shared::TableKey>& phys_table_keys);
  void setColRangeCache(const AggregatedColRange& aggregated_col_range) {
    agg_col_range_cache_ = aggregated_col_range;
  }
  ExecutorId getExecutorId() const {
    return executor_id_;
  };
  QuerySessionId& getCurrentQuerySession(
      heavyai::shared_lock<heavyai::shared_mutex>& read_lock);
  QuerySessionStatus::QueryStatus getQuerySessionStatus(
      const QuerySessionId& candidate_query_session,
      heavyai::shared_lock<heavyai::shared_mutex>& read_lock);
  bool checkCurrentQuerySession(const std::string& candidate_query_session,
                                heavyai::shared_lock<heavyai::shared_mutex>& read_lock);
  void invalidateRunningQuerySession(
      heavyai::unique_lock<heavyai::shared_mutex>& write_lock);
  bool addToQuerySessionList(const QuerySessionId& query_session,
                             const std::string& query_str,
                             const std::string& submitted,
                             const size_t executor_id,
                             const QuerySessionStatus::QueryStatus query_status,
                             heavyai::unique_lock<heavyai::shared_mutex>& write_lock);
  bool removeFromQuerySessionList(
      const QuerySessionId& query_session,
      const std::string& submitted_time_str,
      heavyai::unique_lock<heavyai::shared_mutex>& write_lock);
  void setQuerySessionAsInterrupted(
      const QuerySessionId& query_session,
      heavyai::unique_lock<heavyai::shared_mutex>& write_lock);
  bool checkIsQuerySessionInterrupted(
      const std::string& query_session,
      heavyai::shared_lock<heavyai::shared_mutex>& read_lock);
  bool checkIsQuerySessionEnrolled(
      const QuerySessionId& query_session,
      heavyai::shared_lock<heavyai::shared_mutex>& read_lock);
  bool updateQuerySessionStatusWithLock(
      const QuerySessionId& query_session,
      const std::string& submitted_time_str,
      const QuerySessionStatus::QueryStatus updated_query_status,
      heavyai::unique_lock<heavyai::shared_mutex>& write_lock);
  bool updateQuerySessionExecutorAssignment(
      const QuerySessionId& query_session,
      const std::string& submitted_time_str,
      const size_t executor_id,
      heavyai::unique_lock<heavyai::shared_mutex>& write_lock);
  std::vector<QuerySessionStatus> getQuerySessionInfo(
      const QuerySessionId& query_session,
      heavyai::shared_lock<heavyai::shared_mutex>& read_lock);

  heavyai::shared_mutex& getSessionLock();
  CurrentQueryStatus attachExecutorToQuerySession(
      const QuerySessionId& query_session_id,
      const std::string& query_str,
      const std::string& query_submitted_time);
  void checkPendingQueryStatus(const QuerySessionId& query_session);
  void clearQuerySessionStatus(const QuerySessionId& query_session,
                               const std::string& submitted_time_str);
  void updateQuerySessionStatus(const QuerySessionId& query_session,
                                const std::string& submitted_time_str,
                                const QuerySessionStatus::QueryStatus new_query_status);
  // Moves the session this executor is currently running (if it is enrolled) to the
  // given status. No-op unless runtime query interrupt is enabled for the query.
  void updateCurrentQuerySessionStatus(
      const ExecutionOptions& eo,
      const std::shared_ptr<const query_state::QueryState>& query_state,
      const QuerySessionStatus::QueryStatus new_query_status);
  void enrollQuerySession(const QuerySessionId& query_session,
                          const std::string& query_str,
                          const std::string& submitted_time_str,
                          const size_t executor_id,
                          const QuerySessionStatus::QueryStatus query_session_status);
  size_t getNumCurentSessionsEnrolled() const;
  // get a set of executor ids that a given session has fired regardless of
  // each executor's status: pending or running
  const std::vector<size_t> getExecutorIdsRunningQuery(
      const QuerySessionId& interrupt_session) const;
  // check whether the current session that this executor manages is interrupted
  // while performing non-kernel time task
  bool checkNonKernelTimeInterrupted() const;
  void registerExtractedQueryPlanDag(const QueryPlanDAG& query_plan_dag);
  const QueryPlanDAG getLatestQueryPlanDagExtracted() const;

  // true when we have matched cardinality, and false otherwise
  using CachedCardinality = std::pair<bool, size_t>;
  using PerDeviceCardinality = std::vector<std::pair<std::vector<size_t>, size_t>>;
  struct FilteredCountCacheValue {
    FilteredCountCacheValue() = default;

    FilteredCountCacheValue(size_t count, PerDeviceCardinality per_device_cardinality)
        : count(count), per_device_cardinality(std::move(per_device_cardinality)) {
      for (auto& [fragment_ids, cardinality] : this->per_device_cardinality) {
        (void)cardinality;
        std::sort(fragment_ids.begin(), fragment_ids.end());
      }
      std::sort(this->per_device_cardinality.begin(), this->per_device_cardinality.end());
    }

    size_t count{0};
    PerDeviceCardinality per_device_cardinality;

    bool operator==(const FilteredCountCacheValue& that) const {
      return count == that.count && per_device_cardinality == that.per_device_cardinality;
    }
  };
  using CachedFilteredCount = std::pair<bool, FilteredCountCacheValue>;
  void addToCardinalityCache(const CardinalityCacheKey& cache_key,
                             const size_t cache_value);
  CachedCardinality getCachedCardinality(const CardinalityCacheKey& cache_key);
  void addToFilteredCountCache(const CardinalityCacheKey& cache_key,
                               const FilteredCountCacheValue& cache_value);
  CachedFilteredCount getCachedFilteredCount(const CardinalityCacheKey& cache_key);
  static void clearCardinalityCache();
  static void invalidateCardinalityCacheForTable(const shared::TableKey& table_key);
  size_t getNumCachedCardinality() const;
  size_t getNumCachedFilteredCounts() const;

  heavyai::shared_mutex& getDataRecyclerLock();
  QueryPlanDagCache& getQueryPlanDagCache();
  ResultSetRecyclerHolder& getResultSetRecyclerHolder();

  CgenState* getCgenStatePtr() const {
    return cgen_state_.get();
  }
  PlanState* getPlanStatePtr() const {
    return plan_state_.get();
  }

  llvm::LLVMContext& getContext() {
    return *context_.get();
  }
  void update_extension_modules(bool update_runtime_modules_only = false);

  static void update_after_registration(bool update_runtime_modules_only = false) {
    for (auto executor_item : Executor::executors_) {
      executor_item.second->update_extension_modules(update_runtime_modules_only);
    }
  }
  static void init_resource_mgr(const size_t num_cpu_slots,
                                const size_t num_gpu_slots,
                                const size_t cpu_result_mem,
                                const bool use_cpu_mem_pool_for_output_buffers,
                                const size_t cpu_buffer_pool_mem,
                                const size_t gpu_buffer_pool_mem,
                                const double per_query_max_cpu_slots_ratio,
                                const double per_query_max_cpu_result_mem_ratio,
                                const bool allow_cpu_kernel_concurrency,
                                const bool allow_cpu_gpu_kernel_concurrency,
                                const bool allow_cpu_slot_oversubscription_concurrency,
                                const bool allow_cpu_result_mem_oversubscription,
                                const double max_available_resource_use_ratio);

  static void pause_executor_queue();
  static void resume_executor_queue();
  static size_t get_executor_resource_pool_total_resource_quantity(
      const ExecutorResourceMgr_Namespace::ResourceType resource_type);
  static ExecutorResourceMgr_Namespace::ResourcePoolInfo
  get_executor_resource_pool_info();
  static void set_executor_resource_pool_resource(
      const ExecutorResourceMgr_Namespace::ResourceType resource_type,
      const size_t resource_quantity);

  static const ExecutorResourceMgr_Namespace::ConcurrentResourceGrantPolicy
  get_concurrent_resource_grant_policy(
      const ExecutorResourceMgr_Namespace::ResourceType resource_type);

  static void set_concurrent_resource_grant_policy(
      const ExecutorResourceMgr_Namespace::ConcurrentResourceGrantPolicy&
          concurrent_resource_grant_policy);
  void initializeCudaAllocator();
  CudaAllocator* getCudaAllocator(int device_id) const;
  std::shared_ptr<CudaAllocator> getCudaAllocatorShared(int device_id) const;
  CUstream getCudaStream(int device_id) const;
  void clearCudaAllocator();
  size_t getCudaAllocatorCount() const;

 private:
  std::vector<int8_t> serializeLiterals(
      const std::unordered_map<int, CgenState::LiteralValues>& literals,
      const int device_id);

  static size_t align(const size_t off_in, const size_t alignment) {
    size_t off = off_in;
    if (off % alignment != 0) {
      off += (alignment - off % alignment);
    }
    return off;
  }

  const ExecutorId executor_id_;
  std::unique_ptr<llvm::LLVMContext> context_;

 public:
  // CgenStateManager uses RAII pattern to ensure that recursive code
  // generation (e.g. as in multi-step multi-subqueries) uses a new
  // CgenState instance for each recursion depth while restoring the
  // old CgenState instances when returning from recursion.
  class CgenStateManager {
   public:
    CgenStateManager(Executor& executor);
    CgenStateManager(Executor& executor,
                     const bool allow_lazy_fetch,
                     const std::vector<InputTableInfo>& query_infos,
                     const PlanState::DeletedColumnsMap& deleted_cols_map,
                     const RelAlgExecutionUnit* ra_exe_unit);
    ~CgenStateManager();

   private:
    Executor& executor_;
    std::chrono::steady_clock::time_point lock_queue_clock_;
    std::lock_guard<std::mutex> lock_;
    std::unique_ptr<CgenState> cgen_state_;
  };

 private:
  std::unique_ptr<CgenState> cgen_state_;

  const std::unique_ptr<llvm::Module>& get_extension_module(ExtModuleKinds kind) const {
    auto it = extension_modules_.find(kind);
    if (it != extension_modules_.end()) {
      return it->second;
    }
    static const std::unique_ptr<llvm::Module> empty;
    return empty;
  }

  bool has_extension_module(ExtModuleKinds kind) const {
    return extension_modules_.find(kind) != extension_modules_.end();
  }

  std::map<ExtModuleKinds, std::unique_ptr<llvm::Module>> extension_modules_;

  class FetchCacheAnchor {
   public:
    FetchCacheAnchor(CgenState* cgen_state)
        : cgen_state_(cgen_state), saved_fetch_cache(cgen_state_->fetch_cache_) {}
    ~FetchCacheAnchor() { cgen_state_->fetch_cache_.swap(saved_fetch_cache); }

   private:
    CgenState* cgen_state_;
    std::unordered_map<size_t, std::vector<llvm::Value*>> saved_fetch_cache;
  };

  std::unique_ptr<PlanState> plan_state_;
  std::shared_ptr<RowSetMemoryOwner> row_set_mem_owner_;

  static const int max_gpu_count{16};
  static const size_t auto_num_threads{size_t(0)};

  std::mutex gpu_exec_mutex_[max_gpu_count];
  mutable std::mutex active_kernels_mutex_;
#ifdef HAVE_CUDA
  struct ActiveGpuKernel {
    CUmodule module;
    bool runtime;
    bool watchdog;
  };
  mutable std::unordered_map<int, ActiveGpuKernel> gpu_active_kernel_module_;
#endif

  // indicates whether this executor has been interrupted
  std::atomic<bool> interrupted_{false};

  mutable std::mutex str_dict_mutex_;

  mutable std::unique_ptr<llvm::TargetMachine> nvptx_target_machine_;

  unsigned block_size_x_;
  unsigned grid_size_x_;
  const size_t max_cpu_slab_size_;
  const size_t max_gpu_slab_size_;
  const std::string debug_dir_;
  const std::string debug_file_;

  Data_Namespace::DataMgr* data_mgr_;
  mutable std::unordered_map<int, std::shared_ptr<CudaAllocator>> cuda_allocators_;
  mutable std::unordered_map<int, CUstream> cuda_streams_;
  std::set<int> device_ids_to_use_;
  // keep the visited node while traversing a query plan
  // throughout the entire (multi-step) query lifetime
  // when trying to detect a sharded join
  std::unordered_set<size_t> visited_rel_nodes_;
  static int last_selected_device_id_;
  static std::mutex last_selected_device_id_mutex_;
  const TemporaryTables* temporary_tables_;
  TableIdToNodeMap table_id_to_node_map_;
  ResultSetColumnCache* active_result_set_column_cache_{nullptr};

  int64_t kernel_queue_time_ms_ = 0;
  int64_t compilation_queue_time_ms_ = 0;

  // Singleton instance used for an execution unit which is a project with window
  // functions.
  std::unique_ptr<WindowProjectNodeContext> window_project_node_context_owned_;
  // The active window function.
  WindowFunctionContext* active_window_function_{nullptr};

  mutable InputTableInfoCache input_table_info_cache_;
  AggregatedColRange agg_col_range_cache_;
  TableGenerations table_generations_;
  static heavyai::shared_mutex executor_session_mutex_;
  // a query session that this executor manages
  QuerySessionId current_query_session_;
  // a pair of <QuerySessionId, interrupted_flag>
  static InterruptFlagMap queries_interrupt_flag_;
  // a pair of <QuerySessionId, query_session_status>
  static QuerySessionMap queries_session_map_;
  static std::map<int, std::shared_ptr<Executor>> executors_;

  // SQL queries take a shared lock, exclusive options (cache clear, memory clear) take a
  // write lock
  static heavyai::shared_mutex execute_mutex_;

  struct ExecutorMutexHolder {
    heavyai::shared_lock<heavyai::shared_mutex> shared_lock;
    heavyai::unique_lock<heavyai::shared_mutex> unique_lock;
  };
  inline ExecutorMutexHolder acquireExecuteMutex() {
    ExecutorMutexHolder ret;
    if (executor_id_ == Executor::UNITARY_EXECUTOR_ID) {
      // Only one unitary executor can run at a time
      ret.unique_lock = heavyai::unique_lock<heavyai::shared_mutex>(execute_mutex_);
    } else {
      ret.shared_lock = heavyai::shared_lock<heavyai::shared_mutex>(execute_mutex_);
    }
    return ret;
  }

  static heavyai::shared_mutex executors_cache_mutex_;

  static QueryPlanDagCache query_plan_dag_cache_;
  static heavyai::shared_mutex recycler_mutex_;

  static std::unordered_map<CardinalityCacheKey, size_t> cardinality_cache_;
  static std::unordered_map<CardinalityCacheKey, std::optional<FilteredCountCacheValue>>
      filtered_count_cache_;
  static ResultSetRecyclerHolder resultset_recycler_holder_;

  // a variable used for testing query plan DAG extractor when a query has a table
  // function
  static QueryPlanDAG latest_query_plan_extracted_;

 public:
  // Although compilation is Executor-local, an executor may trigger
  // threaded compilations (see executeWorkUnitPerFragment) that share
  // executor cgen_state and LLVM context, for instance.
  std::mutex compilation_mutex_;

  // Runtime extension function registration updates
  // extension_modules_ that needs to be kept blocked from codegen
  // until the update is complete.
  static std::mutex register_runtime_extension_functions_mutex_;
  static std::mutex kernel_mutex_;  // TODO: should this be executor-local mutex?

  static const size_t auto_cpu_mem_bytes{size_t(0)};
  static std::shared_ptr<ExecutorResourceMgr_Namespace::ExecutorResourceMgr>
      executor_resource_mgr_;

  friend class BaselineJoinHashTable;
  friend class CodeGenerator;
  friend class ColumnFetcher;
  friend struct DiamondCodegen;  // cgen_state_
  friend class ExecutionKernel;
  friend class KernelSubtask;
  friend class HashJoin;  // cgen_state_
  friend class BoundingBoxIntersectJoinHashTable;
  friend class RangeJoinHashTable;
  friend class GroupByAndAggregate;
  friend class QueryCompilationDescriptor;
  friend class QueryMemoryDescriptor;
  friend class QueryMemoryInitializer;
  friend class QueryFragmentDescriptor;
  friend class FragmentSkippingTest;
  friend class CardinalityCacheSource;
  friend class QueryExecutionContext;
  friend class ResultSet;
  friend class InValuesBitmap;
  friend class StringDictionaryTranslationMgr;
  friend class PerfectJoinHashTable;
  friend class QueryRewriter;
  friend class RelAlgExecutor;
  friend class TableOptimizer;
  friend class TableFunctionCompilationContext;
  friend class TableFunctionExecutionContext;
  friend struct TargetExprCodegenBuilder;
  friend struct TargetExprCodegen;
  friend class WindowProjectNodeContext;
};

inline std::string get_null_check_suffix(const SQLTypeInfo& lhs_ti,
                                         const SQLTypeInfo& rhs_ti) {
  if (lhs_ti.get_notnull() && rhs_ti.get_notnull()) {
    return "";
  }
  std::string null_check_suffix{"_nullable"};
  if (lhs_ti.get_notnull()) {
    CHECK(!rhs_ti.get_notnull());
    null_check_suffix += "_rhs";
  } else if (rhs_ti.get_notnull()) {
    CHECK(!lhs_ti.get_notnull());
    null_check_suffix += "_lhs";
  }
  return null_check_suffix;
}

inline bool is_unnest(const Analyzer::Expr* expr) {
  return dynamic_cast<const Analyzer::UOper*>(expr) &&
         static_cast<const Analyzer::UOper*>(expr)->get_optype() == kUNNEST;
}

inline bool is_constructed_point(const Analyzer::Expr* expr) {
  auto uoper = dynamic_cast<const Analyzer::UOper*>(expr);
  auto oper = (uoper && uoper->get_optype() == kCAST) ? uoper->get_operand() : expr;
  auto arr = dynamic_cast<const Analyzer::ArrayExpr*>(oper);
  return (arr && arr->isLocalAlloc() && arr->get_type_info().is_fixlen_array());
}

size_t get_loop_join_size(const std::vector<InputTableInfo>& query_infos,
                          const RelAlgExecutionUnit& ra_exe_unit);

bool may_use_storage_local_lazy_fetch_rowid(const RelAlgExecutionUnit& ra_exe_unit);

extern "C" RUNTIME_EXPORT void register_buffer_with_executor_rsm(int64_t exec,
                                                                 int8_t* buffer);

const Analyzer::Expr* remove_cast_to_int(const Analyzer::Expr* expr);

inline std::string toString(const Executor::ExtModuleKinds& kind) {
  switch (kind) {
    case Executor::ExtModuleKinds::template_module:
      return "template_module";
    case Executor::ExtModuleKinds::rt_geos_module:
      return "rt_geos_module";
    case Executor::ExtModuleKinds::rt_h3_module:
      return "rt_h3_module";
    case Executor::ExtModuleKinds::rt_dggs_module:
      return "rt_dggs_module";
    case Executor::ExtModuleKinds::rt_libdevice_module:
      return "rt_libdevice_module";
    case Executor::ExtModuleKinds::udf_cpu_module:
      return "udf_cpu_module";
    case Executor::ExtModuleKinds::udf_gpu_module:
      return "udf_gpu_module";
    case Executor::ExtModuleKinds::rt_udf_cpu_module:
      return "rt_udf_cpu_module";
    case Executor::ExtModuleKinds::rt_udf_gpu_module:
      return "rt_udf_gpu_module";
  }
  LOG(FATAL) << "Invalid LLVM module kind.";
  return "";
}

namespace foreign_storage {
void populate_string_dictionary(int32_t table_id, int32_t col_id, int32_t db_id);
}

#endif  // QUERYENGINE_EXECUTE_H
