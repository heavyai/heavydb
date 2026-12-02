/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "QueryEngine/ExecutionKernel.h"

#include <algorithm>
#include <mutex>
#include <numeric>
#include <vector>

#include "QueryEngine/Descriptors/RowSetMemoryOwner.h"
#include "QueryEngine/DynamicWatchdog.h"
#include "QueryEngine/ErrorHandling.h"
#include "QueryEngine/Execute.h"
#include "QueryEngine/ExternalExecutor.h"
#include "QueryEngine/FragmentDispatchPolicy.h"
#include "QueryEngine/GpuOomRetryPolicy.h"
#include "QueryEngine/QueryEngine.h"
#include "QueryEngine/SerializeToSql.h"

#ifdef HAVE_TBB
#include <tbb/task_arena.h>
#endif

namespace {

bool needs_skip_result(const ResultSetPtr& res) {
  return !res || res->definitelyHasNoRows();
}

inline bool query_has_inner_join(const RelAlgExecutionUnit& ra_exe_unit) {
  return (std::count_if(ra_exe_unit.join_quals.begin(),
                        ra_exe_unit.join_quals.end(),
                        [](const auto& join_condition) {
                          return join_condition.type == JoinType::INNER;
                        }) > 0);
}

inline bool projection_output_bounded_by_outer_table(
    const RelAlgExecutionUnit& ra_exe_unit) {
  if (ra_exe_unit.join_quals.empty() ||
      ra_exe_unit.input_descs.size() != ra_exe_unit.join_quals.size() + 1) {
    return false;
  }
  // An UNNEST in the projection can emit more than one row per outer row.
  for (const auto* target : ra_exe_unit.target_exprs) {
    std::list<const Analyzer::Expr*> unnests;
    target->find_expr(is_unnest, unnests);
    if (!unnests.empty()) {
      return false;
    }
  }
  return std::all_of(ra_exe_unit.join_quals.begin(),
                     ra_exe_unit.join_quals.end(),
                     [](const auto& join_condition) {
                       return join_condition.type == JoinType::SEMI ||
                              join_condition.type == JoinType::ANTI;
                     });
}

inline int64_t outer_table_rows(
    const std::vector<std::vector<int64_t>>& fragment_num_rows) {
  return std::accumulate(
      fragment_num_rows.begin(),
      fragment_num_rows.end(),
      int64_t(0),
      [](const int64_t total_rows, const std::vector<int64_t>& fragment_rows) {
        return total_rows + (fragment_rows.empty() ? int64_t(0) : fragment_rows.front());
      });
}

inline int64_t all_input_rows(
    const std::vector<std::vector<int64_t>>& fragment_num_rows) {
  return std::accumulate(
      fragment_num_rows.begin(),
      fragment_num_rows.end(),
      int64_t(0),
      [](const int64_t total_rows, const std::vector<int64_t>& fragment_rows) {
        return std::accumulate(fragment_rows.begin(), fragment_rows.end(), total_rows);
      });
}

// column is part of the target expressions, result set iteration needs it alive.
bool need_to_hold_chunk(const Chunk_NS::Chunk* chunk,
                        const RelAlgExecutionUnit& ra_exe_unit,
                        const std::vector<ColumnLazyFetchInfo>& lazy_fetch_info,
                        const ExecutorDeviceType device_type) {
  CHECK(chunk->getColumnDesc());
  const auto& chunk_ti = chunk->getColumnDesc()->columnType;
  if (device_type == ExecutorDeviceType::CPU &&
      (chunk_ti.is_array() ||
       (chunk_ti.is_string() && chunk_ti.get_compression() == kENCODING_NONE))) {
    for (const auto target_expr : ra_exe_unit.target_exprs) {
      const auto col_var = dynamic_cast<const Analyzer::ColumnVar*>(target_expr);
      if (col_var) {
        const auto& column_key = col_var->getColumnKey();
        return column_key.column_id == chunk->getColumnDesc()->columnId &&
               column_key.table_id == chunk->getColumnDesc()->tableId &&
               column_key.db_id == chunk->getColumnDesc()->db_id;
      }
    }
  }
  if (lazy_fetch_info.empty()) {
    return false;
  }
  CHECK_EQ(lazy_fetch_info.size(), ra_exe_unit.target_exprs.size());
  for (size_t i = 0; i < ra_exe_unit.target_exprs.size(); i++) {
    const auto target_expr = ra_exe_unit.target_exprs[i];
    const auto& col_lazy_fetch = lazy_fetch_info[i];
    const auto col_var = dynamic_cast<const Analyzer::ColumnVar*>(target_expr);
    if (col_var) {
      const auto& column_key = col_var->getColumnKey();
      if (column_key.column_id == chunk->getColumnDesc()->columnId &&
          column_key.table_id == chunk->getColumnDesc()->tableId &&
          column_key.db_id == chunk->getColumnDesc()->db_id) {
        if (col_lazy_fetch.is_lazily_fetched) {
          // hold lazy fetched inputs for later iteration
          return true;
        }
      }
    }
  }
  return false;
}

bool need_to_hold_chunk(const std::list<std::shared_ptr<Chunk_NS::Chunk>>& chunks,
                        const RelAlgExecutionUnit& ra_exe_unit,
                        const std::vector<ColumnLazyFetchInfo>& lazy_fetch_info,
                        const ExecutorDeviceType device_type) {
  for (const auto& chunk : chunks) {
    if (need_to_hold_chunk(chunk.get(), ra_exe_unit, lazy_fetch_info, device_type)) {
      return true;
    }
  }

  return false;
}

const RelAlgExecutionUnit& execution_unit_for_launch(
    const ExecutionKernel& kernel,
    std::optional<RelAlgExecutionUnit>& modified) {
  if (!kernel.applyDeferredSparseBaselineFilterBeforeCopy()) {
    return kernel.ra_exe_unit_;
  }
  auto& unit = modified.emplace(kernel.ra_exe_unit_);
  unit.apply_deferred_sparse_baseline_filter_before_copy = true;
  unit.deferred_sparse_baseline_preserved_keys =
      kernel.deferredSparseBaselinePreservedKeys();
  return unit;
}

[[noreturn]] void throw_query_execution_error(
    const int32_t err,
    const heavyai::QueryDescriptionType query_type,
    const bool was_multifrag_kernel_launch) {
  if (!g_enable_gpu_oom_retry_policy) {
    throw QueryExecutionError(err);
  }
  if (err == static_cast<int32_t>(ErrorCode::OUT_OF_GPU_MEM)) {
    throw QueryExecutionError(
        ErrorCode::OUT_OF_GPU_MEM,
        QueryExecutionProperties{query_type, was_multifrag_kernel_launch});
  }
  if (err == static_cast<int32_t>(ErrorCode::OUT_OF_CPU_MEM)) {
    throw QueryExecutionError(
        ErrorCode::OUT_OF_CPU_MEM,
        QueryExecutionProperties{query_type, was_multifrag_kernel_launch});
  }
  throw QueryExecutionError(err);
}

}  // namespace

int64_t fragment_dispatch::kernel_per_fragment_projection_input_rows(
    const RelAlgExecutionUnit& unit,
    const ExecutorDeviceType device,
    const std::vector<std::vector<int64_t>>& fragment_rows) {
  if (g_enable_gpu_oom_retry_policy && device == ExecutorDeviceType::GPU &&
      unit.use_bump_allocator && projection_output_bounded_by_outer_table(unit)) {
    const auto rows = outer_table_rows(fragment_rows);
    VLOG(2) << "Sizing SEMI/ANTI fragment bump projection for " << rows << " outer rows";
    return rows;
  }
  const auto rows = all_input_rows(fragment_rows);
  return query_has_inner_join(unit) ? rows * static_cast<int64_t>(unit.input_descs.size())
                                    : rows;
}

const std::vector<uint64_t>& SharedKernelContext::getFragOffsets() {
  std::lock_guard<std::mutex> lock(all_frag_row_offsets_mutex_);
  if (all_frag_row_offsets_.empty()) {
    all_frag_row_offsets_.resize(query_infos_.front().info.fragments.size() + 1);
    for (size_t i = 1; i <= query_infos_.front().info.fragments.size(); ++i) {
      all_frag_row_offsets_[i] =
          all_frag_row_offsets_[i - 1] +
          query_infos_.front().info.fragments[i - 1].getNumTuples();
    }
  }
  return all_frag_row_offsets_;
}

void SharedKernelContext::addDeviceResults(ResultSetPtr&& device_results,
                                           std::vector<size_t> outer_table_fragment_ids) {
  std::lock_guard<std::mutex> lock(reduce_mutex_);
  if (!needs_skip_result(device_results)) {
    if (result_consumer_) {
      result_consumer_(std::move(device_results), std::move(outer_table_fragment_ids));
    } else {
      all_fragment_results_.emplace_back(std::move(device_results),
                                         std::move(outer_table_fragment_ids));
    }
  }
}

std::vector<std::pair<ResultSetPtr, std::vector<size_t>>>&
SharedKernelContext::getFragmentResults() {
  return all_fragment_results_;
}

void SharedKernelContext::setResultConsumer(ResultConsumer result_consumer) {
  std::lock_guard<std::mutex> lock(reduce_mutex_);
  CHECK(!result_consumer_);
  CHECK(all_fragment_results_.empty());
  result_consumer_ = std::move(result_consumer);
}

void SharedKernelContext::clearResultConsumer() {
  std::lock_guard<std::mutex> lock(reduce_mutex_);
  result_consumer_ = nullptr;
}

bool SharedKernelContext::hasResultConsumer() {
  std::lock_guard<std::mutex> lock(reduce_mutex_);
  return static_cast<bool>(result_consumer_);
}

void ExecutionKernel::setDeferredSparseBaselineFilterBeforeCopy(
    std::vector<int64_t> preserved_keys) {
  apply_deferred_sparse_baseline_filter_before_copy_ = true;
  deferred_sparse_baseline_preserved_keys_ = std::move(preserved_keys);
}

void ExecutionKernel::run(Executor* executor,
                          const size_t thread_idx,
                          SharedKernelContext& shared_context) {
  DEBUG_TIMER("ExecutionKernel::run");
  INJECT_TIMER(kernel_run);
  try {
    runImpl(executor, thread_idx, shared_context);
  } catch (const OutOfHostMemory& e) {
    throw QueryExecutionError(ErrorCode::OUT_OF_CPU_MEM, e.what());
  } catch (const std::bad_alloc& e) {
    throw QueryExecutionError(ErrorCode::OUT_OF_CPU_MEM, e.what());
  } catch (const OutOfRenderMemory& e) {
    throw QueryExecutionError(ErrorCode::OUT_OF_RENDER_MEM, e.what());
  } catch (const OutOfMemory& e) {
    ErrorCode const ec = chosen_device_type == ExecutorDeviceType::GPU
                             ? ErrorCode::OUT_OF_GPU_MEM
                             : ErrorCode::OUT_OF_CPU_MEM;
    LOG_IF(WARNING, g_enable_gpu_oom_retry_policy)
        << "Kernel execution memory failure: device="
        << (chosen_device_type == ExecutorDeviceType::GPU ? "GPU" : "CPU") << ":"
        << chosen_device_id << " dispatch="
        << (kernel_dispatch_mode == ExecutorDispatchMode::MultifragmentKernel
                ? "multifragment"
                : "kernel-per-fragment")
        << " qmd_type=" << query_mem_desc.queryDescTypeToString()
        << " entry_count=" << query_mem_desc.getEntryCount() << " row_size="
        << (query_mem_desc.didOutputColumnar() ? size_t(0) : query_mem_desc.getRowSize())
        << " error=" << e.what();
    throw QueryExecutionError(
        ec,
        e.what(),
        QueryExecutionProperties{
            query_mem_desc.getQueryDescriptionType(),
            kernel_dispatch_mode == ExecutorDispatchMode::MultifragmentKernel});
  } catch (const ColumnarConversionNotSupported& e) {
    throw QueryExecutionError(ErrorCode::COLUMNAR_CONVERSION_NOT_SUPPORTED, e.what());
  } catch (const TooManyLiterals& e) {
    throw QueryExecutionError(ErrorCode::TOO_MANY_LITERALS, e.what());
  } catch (const StringConstInResultSet& e) {
    throw QueryExecutionError(ErrorCode::STRING_CONST_IN_RESULTSET, e.what());
  } catch (const QueryExecutionError& e) {
    throw e;
  }
}

namespace {
size_t get_available_cpu_threads_per_task(Executor* executor,
                                          SharedKernelContext& shared_context) {
  // total # allocated slots (i.e., threads) for compiled kernels of the input query
  auto const num_kernels = shared_context.getNumAllocatedThreads();
  CHECK_GE(num_kernels, 1u);
  size_t available_slots_per_task;
  if (executor->executor_resource_mgr_) {
    auto const resources_status = executor->executor_resource_mgr_->get_resource_info();
    // # available slots (i.e., threads) in the resource pool; idle threads
    auto const idle_cpu_slots =
        resources_status.total_cpu_slots - resources_status.allocated_cpu_slots;
    // we want to evenly use idle slots for each kernel task to avoid oversubscription
    available_slots_per_task = 1u + (idle_cpu_slots + num_kernels - 1u) / num_kernels;
  } else {
    available_slots_per_task = std::max(static_cast<size_t>(cpu_threads()) / num_kernels,
                                        static_cast<size_t>(1));
  }
  CHECK_GE(available_slots_per_task, 1u);
  return available_slots_per_task;
}
}  // namespace

void ExecutionKernel::prepareForLaunch(Executor* executor,
                                       SharedKernelContext& shared_context) {
  query_mem_desc.setAvailableCpuThreads(
      get_available_cpu_threads_per_task(executor, shared_context));
}

void ExecutionKernel::runImpl(Executor* executor,
                              const size_t thread_idx,
                              SharedKernelContext& shared_context) {
  CHECK(executor);
  std::optional<RelAlgExecutionUnit> modified_unit;
  const auto& ra_exe_unit_for_launch = execution_unit_for_launch(*this, modified_unit);
  const auto memory_level = chosen_device_type == ExecutorDeviceType::GPU
                                ? Data_Namespace::GPU_LEVEL
                                : Data_Namespace::CPU_LEVEL;
  CHECK_GE(frag_list.size(), size_t(1));
  // frag_list[0].table_id is how we tell which query we are running for UNION ALL.
  const auto& outer_table_key = ra_exe_unit_.union_all
                                    ? frag_list[0].table_key
                                    : ra_exe_unit_.input_descs[0].getTableKey();
  CHECK_EQ(frag_list[0].table_key, outer_table_key);
  const auto& outer_tab_frag_ids = frag_list[0].fragment_ids;

  CHECK_GE(chosen_device_id, 0);
  CHECK_LT(chosen_device_id, Executor::max_gpu_count);

  auto data_mgr = executor->getDataMgr();
  executor->logSystemCPUMemoryStatus("Before Query Execution", thread_idx);
  if (chosen_device_type == ExecutorDeviceType::GPU) {
    executor->logSystemGPUMemoryStatus("Before Query Execution", thread_idx);
  }

  // need to own them while query executes
  auto chunk_iterators_ptr = std::make_shared<std::list<ChunkIter>>();
  std::list<std::shared_ptr<Chunk_NS::Chunk>> chunks;
  std::unique_ptr<std::lock_guard<std::mutex>> gpu_lock;
  CudaAllocator* device_allocator{nullptr};
  if (chosen_device_type == ExecutorDeviceType::GPU) {
    gpu_lock.reset(
        new std::lock_guard<std::mutex>(executor->gpu_exec_mutex_[chosen_device_id]));
    device_allocator = executor->getCudaAllocator(chosen_device_id);
  }
  std::shared_ptr<FetchResult> fetch_result(new FetchResult);
  try {
    std::map<shared::TableKey, const TableFragments*> all_tables_fragments;
    QueryFragmentDescriptor::computeAllTablesFragments(
        all_tables_fragments, ra_exe_unit_for_launch, shared_context.getQueryInfos());

    *fetch_result = ra_exe_unit_.union_all
                        ? executor->fetchUnionChunks(column_fetcher,
                                                     ra_exe_unit_for_launch,
                                                     chosen_device_id,
                                                     memory_level,
                                                     all_tables_fragments,
                                                     frag_list,
                                                     *chunk_iterators_ptr,
                                                     chunks,
                                                     device_allocator,
                                                     thread_idx,
                                                     eo.allow_runtime_query_interrupt)
                        : executor->fetchChunks(column_fetcher,
                                                ra_exe_unit_for_launch,
                                                chosen_device_id,
                                                memory_level,
                                                all_tables_fragments,
                                                frag_list,
                                                *chunk_iterators_ptr,
                                                chunks,
                                                device_allocator,
                                                thread_idx,
                                                eo.allow_runtime_query_interrupt,
                                                eo.materializes_for_later_step);
    if (fetch_result->fragment_info.num_rows.empty()) {
      return;
    }
    // A per-query GPU time limit uses the module timer. Host reduction checks
    // the CPU deadline only with the global dynamic watchdog enabled.
    if (eo.with_dynamic_watchdog &&
        (chosen_device_type == ExecutorDeviceType::CPU || g_enable_dynamic_watchdog) &&
        !shared_context.dynamic_watchdog_set.test_and_set(std::memory_order_acquire)) {
      CHECK_GT(eo.dynamic_watchdog_time_limit, 0u);
      auto cycle_budget = dynamic_watchdog_init(eo.dynamic_watchdog_time_limit);
      LOG(INFO) << "Dynamic Watchdog budget: CPU: "
                << std::to_string(eo.dynamic_watchdog_time_limit) << "ms, "
                << std::to_string(cycle_budget) << " cycles";
    }
  } catch (const OutOfMemory& e) {
    const auto ec = memory_level == Data_Namespace::GPU_LEVEL ? ErrorCode::OUT_OF_GPU_MEM
                                                              : ErrorCode::OUT_OF_CPU_MEM;
    const QueryExecutionProperties properties{
        query_mem_desc.getQueryDescriptionType(),
        kernel_dispatch_mode == ExecutorDispatchMode::MultifragmentKernel};
    if (!g_enable_gpu_oom_retry_policy) {
      throw QueryExecutionError(ec, properties);
    }
    LOG(WARNING) << "Kernel fetch memory failure: device="
                 << (memory_level == Data_Namespace::GPU_LEVEL ? "GPU" : "CPU") << ":"
                 << chosen_device_id << " dispatch="
                 << (kernel_dispatch_mode == ExecutorDispatchMode::MultifragmentKernel
                         ? "multifragment"
                         : "kernel-per-fragment")
                 << " qmd_type=" << query_mem_desc.queryDescTypeToString()
                 << " entry_count=" << query_mem_desc.getEntryCount() << " row_size="
                 << (query_mem_desc.didOutputColumnar() ? size_t(0)
                                                        : query_mem_desc.getRowSize())
                 << " error=" << e.what();
    throw QueryExecutionError(ec, e.what(), properties);
  }

  if (eo.executor_type == ExecutorType::Extern) {
    if (ra_exe_unit_.input_descs.size() > 1) {
      throw std::runtime_error("Joins not supported through external execution");
    }
    const auto query = serialize_to_sql(&ra_exe_unit_);
    GroupByAndAggregate group_by_and_aggregate(executor,
                                               ExecutorDeviceType::CPU,
                                               ra_exe_unit_,
                                               shared_context.getQueryInfos(),
                                               executor->row_set_mem_owner_,
                                               std::nullopt,
                                               eo.with_watchdog);
    const auto query_mem_desc =
        group_by_and_aggregate.initQueryMemoryDescriptor(false, 0, 8, nullptr, false);
    device_results_ = run_query_external(
        query,
        *fetch_result,
        executor->plan_state_.get(),
        ExternalQueryOutputSpec{
            *query_mem_desc,
            target_exprs_to_infos(ra_exe_unit_.target_exprs, *query_mem_desc),
            executor});
    shared_context.addDeviceResults(std::move(device_results_), outer_tab_frag_ids);
    return;
  }
  const CompilationResult& compilation_result = query_comp_desc.getCompilationResult();
  std::unique_ptr<QueryExecutionContext> query_exe_context_owned;
  const bool do_render = render_info_ && render_info_->isInSitu();

  int64_t total_num_input_rows{-1};
  if (kernel_dispatch_mode == ExecutorDispatchMode::KernelPerFragment &&
      query_mem_desc.getQueryDescriptionType() == QueryDescriptionType::Projection) {
    total_num_input_rows = fragment_dispatch::kernel_per_fragment_projection_input_rows(
        ra_exe_unit_, chosen_device_type, fetch_result->fragment_info.num_rows);
    VLOG(2) << "total_num_input_rows=" << total_num_input_rows;
    // TODO(adb): we may want to take this early out for all queries, but we are most
    // likely to see this query pattern on the kernel per fragment path (e.g. with HAVING
    // 0=1)
    if (total_num_input_rows == 0) {
      return;
    }
  }

  uint32_t start_rowid{0};
  if (rowid_lookup_key >= 0) {
    if (!frag_list.empty()) {
      const auto& all_frag_row_offsets = shared_context.getFragOffsets();
      start_rowid = rowid_lookup_key -
                    all_frag_row_offsets[frag_list.begin()->fragment_ids.front()];
    }
  }

#ifdef HAVE_TBB
  bool can_run_subkernels = shared_context.getThreadPool() != nullptr;

  // Sub-tasks are supported for groupby queries and estimators only for now.
  bool is_groupby =
      (ra_exe_unit_.groupby_exprs.size() > 1) ||
      (ra_exe_unit_.groupby_exprs.size() == 1 && ra_exe_unit_.groupby_exprs.front());
  can_run_subkernels = can_run_subkernels && (is_groupby || ra_exe_unit_.estimator);

  // In case some column is lazily fetched, we cannot mix different fragments in a single
  // ResultSet.
  can_run_subkernels =
      can_run_subkernels && !executor->hasLazyFetchColumns(ra_exe_unit_.target_exprs);

  // TODO: Use another structure to hold chunks. Currently, ResultSet holds them, but with
  // sub-tasks chunk can be referenced by many ResultSets. So, some outer structure to
  // hold all ResultSets and all chunks is required.
  can_run_subkernels =
      can_run_subkernels &&
      !need_to_hold_chunk(
          chunks, ra_exe_unit_, std::vector<ColumnLazyFetchInfo>(), chosen_device_type);

  // TODO: check for literals? We serialize literals before execution and hold them in
  // result sets. Can we simply do it once and holdin an outer structure?
  if (can_run_subkernels) {
    size_t total_rows = fetch_result->fragment_info.num_rows[0][0];
    size_t sub_size = g_cpu_sub_task_size;

    for (size_t sub_start = start_rowid; sub_start < total_rows; sub_start += sub_size) {
      sub_size = (sub_start + sub_size > total_rows) ? total_rows - sub_start : sub_size;
      auto subtask = std::make_shared<KernelSubtask>(*this,
                                                     shared_context,
                                                     fetch_result,
                                                     chunk_iterators_ptr,
                                                     total_num_input_rows,
                                                     sub_start,
                                                     sub_size,
                                                     thread_idx);
      shared_context.getThreadPool()->run(
          [subtask, executor] { subtask->run(executor); });
    }

    return;
  }
#endif  // HAVE_TBB

  if (eo.executor_type == ExecutorType::Native) {
    try {
      // std::unique_ptr<QueryExecutionContext> query_exe_context_owned
      // has std::unique_ptr<QueryMemoryInitializer> query_buffers_
      // has std::vector<std::unique_ptr<ResultSet>> result_sets_
      // has std::unique_ptr<ResultSetStorage> storage_
      // which are initialized and possibly allocated here.
      query_exe_context_owned = query_mem_desc.getQueryExecutionContext(
          ra_exe_unit_for_launch,
          executor,
          chosen_device_type,
          kernel_dispatch_mode,
          chosen_device_id,
          outer_table_key,
          total_num_input_rows,
          fetch_result->col_buffers,
          fetch_result->col_buffer_layouts,
          fetch_result->selected_rowids,
          fetch_result->fragment_info.frag_offsets,
          executor->getRowSetMemoryOwner(),
          compilation_result.output_columnar,
          query_mem_desc.sortOnGpu(),
          thread_idx,
          do_render ? render_info_ : nullptr,
          eo.allow_runtime_query_interrupt,
          eo.defer_gpu_result_cpu_materialization);
    } catch (const OutOfHostMemory& e) {
      throw QueryExecutionError(ErrorCode::OUT_OF_CPU_MEM);
    }
  }
  QueryExecutionContext* query_exe_context{query_exe_context_owned.get()};
  CHECK(query_exe_context);
  query_exe_context->setDeferredLazyFetchChunks(fetch_result->deferred_lazy_fetch_chunks);
  query_exe_context->setLazyFetchSourceMetadata(fetch_result->lazy_fetch_source_metadata);
  int32_t err{0};
  bool optimize_cuda_block_and_grid_sizes =
      chosen_device_type == ExecutorDeviceType::GPU &&
      eo.optimize_cuda_block_and_grid_sizes;

  executor->logSystemCPUMemoryStatus("After Query Memory Initialization", thread_idx);

  if (ra_exe_unit_for_launch.groupby_exprs.empty()) {
    err = executor->executePlanWithoutGroupBy(ra_exe_unit_for_launch,
                                              compilation_result,
                                              query_comp_desc.hoistLiterals(),
                                              &device_results_,
                                              ra_exe_unit_for_launch.target_exprs,
                                              chosen_device_type,
                                              fetch_result->col_buffers,
                                              query_exe_context,
                                              fetch_result->fragment_info,
                                              data_mgr,
                                              chosen_device_id,
                                              start_rowid,
                                              ra_exe_unit_for_launch.input_descs.size(),
                                              eo.with_dynamic_watchdog,
                                              eo.dynamic_watchdog_time_limit,
                                              eo.allow_runtime_query_interrupt,
                                              do_render ? render_info_ : nullptr,
                                              optimize_cuda_block_and_grid_sizes);
  } else {
    if (ra_exe_unit_.union_all) {
      VLOG(1) << "outer_table_key=" << outer_table_key
              << " ra_exe_unit_.scan_limit=" << ra_exe_unit_.scan_limit;
    }
    err = executor->executePlanWithGroupBy(ra_exe_unit_for_launch,
                                           compilation_result,
                                           query_comp_desc.hoistLiterals(),
                                           &device_results_,
                                           chosen_device_type,
                                           fetch_result->col_buffers,
                                           outer_tab_frag_ids,
                                           query_exe_context,
                                           fetch_result->fragment_info,
                                           data_mgr,
                                           chosen_device_id,
                                           outer_table_key,
                                           ra_exe_unit_for_launch.scan_limit,
                                           start_rowid,
                                           ra_exe_unit_for_launch.input_descs.size(),
                                           eo.with_dynamic_watchdog,
                                           eo.dynamic_watchdog_time_limit,
                                           eo.allow_runtime_query_interrupt,
                                           do_render ? render_info_ : nullptr,
                                           optimize_cuda_block_and_grid_sizes);
  }
  if (device_results_) {
    std::list<std::shared_ptr<Chunk_NS::Chunk>> chunks_to_hold;
    for (const auto& chunk : chunks) {
      if (need_to_hold_chunk(chunk.get(),
                             ra_exe_unit_,
                             device_results_->getLazyFetchInfo(),
                             chosen_device_type)) {
        chunks_to_hold.push_back(chunk);
      }
    }
    device_results_->holdChunks(chunks_to_hold);
    device_results_->holdChunkIterators(chunk_iterators_ptr);
  } else {
    VLOG(1) << "null device_results.";
  }
  if (err) {
    throw_query_execution_error(
        err,
        query_mem_desc.getQueryDescriptionType(),
        kernel_dispatch_mode == ExecutorDispatchMode::MultifragmentKernel);
  }
  shared_context.addDeviceResults(std::move(device_results_), outer_tab_frag_ids);
  executor->logSystemCPUMemoryStatus("After Query Execution", thread_idx);
  if (chosen_device_type == ExecutorDeviceType::GPU) {
    executor->logSystemGPUMemoryStatus("After Query Execution", thread_idx);
  }
}

#ifdef HAVE_TBB

void KernelSubtask::run(Executor* executor) {
  try {
    runImpl(executor);
  } catch (const OutOfHostMemory& e) {
    throw QueryExecutionError(ErrorCode::OUT_OF_CPU_MEM, e.what());
  } catch (const std::bad_alloc& e) {
    throw QueryExecutionError(ErrorCode::OUT_OF_CPU_MEM, e.what());
  } catch (const OutOfRenderMemory& e) {
    throw QueryExecutionError(ErrorCode::OUT_OF_RENDER_MEM, e.what());
  } catch (const OutOfMemory& e) {
    ErrorCode const ec = kernel_.chosen_device_type == ExecutorDeviceType::GPU
                             ? ErrorCode::OUT_OF_GPU_MEM
                             : ErrorCode::OUT_OF_CPU_MEM;
    LOG_IF(WARNING, g_enable_gpu_oom_retry_policy)
        << "Kernel subtask memory failure: device="
        << (kernel_.chosen_device_type == ExecutorDeviceType::GPU ? "GPU" : "CPU") << ":"
        << kernel_.chosen_device_id << " dispatch="
        << (kernel_.kernel_dispatch_mode == ExecutorDispatchMode::MultifragmentKernel
                ? "multifragment"
                : "kernel-per-fragment")
        << " qmd_type=" << kernel_.query_mem_desc.queryDescTypeToString()
        << " entry_count=" << kernel_.query_mem_desc.getEntryCount() << " row_size="
        << (kernel_.query_mem_desc.didOutputColumnar()
                ? size_t(0)
                : kernel_.query_mem_desc.getRowSize())
        << " error=" << e.what();
    throw QueryExecutionError(
        ec,
        e.what(),
        QueryExecutionProperties{
            kernel_.query_mem_desc.getQueryDescriptionType(),
            kernel_.kernel_dispatch_mode == ExecutorDispatchMode::MultifragmentKernel});
  } catch (const ColumnarConversionNotSupported& e) {
    throw QueryExecutionError(ErrorCode::COLUMNAR_CONVERSION_NOT_SUPPORTED, e.what());
  } catch (const TooManyLiterals& e) {
    throw QueryExecutionError(ErrorCode::TOO_MANY_LITERALS, e.what());
  } catch (const StringConstInResultSet& e) {
    throw QueryExecutionError(ErrorCode::STRING_CONST_IN_RESULTSET, e.what());
  } catch (const QueryExecutionError& e) {
    throw e;
  }
}

void KernelSubtask::runImpl(Executor* executor) {
  std::optional<RelAlgExecutionUnit> modified_unit;
  const auto& ra_exe_unit_for_launch = execution_unit_for_launch(kernel_, modified_unit);
  const auto arena_thread_idx = tbb::this_task_arena::current_thread_index();
  const size_t query_thread_idx =
      arena_thread_idx >= 0 ? static_cast<size_t>(arena_thread_idx) : thread_idx_;
  const bool collect_results_per_subtask =
      kernel_.query_mem_desc.getQueryDescriptionType() ==
          QueryDescriptionType::Projection &&
      !ra_exe_unit_for_launch.estimator;
  auto subtask_query_mem_desc = kernel_.query_mem_desc;
  if (collect_results_per_subtask) {
    size_t subtask_entry_count = num_rows_to_process_;
    if (query_has_inner_join(ra_exe_unit_for_launch)) {
      subtask_entry_count *= ra_exe_unit_for_launch.input_descs.size();
    }
    if (ra_exe_unit_for_launch.scan_limit != 0) {
      subtask_entry_count =
          std::max(subtask_query_mem_desc.getEntryCount(), subtask_entry_count);
    }
    subtask_query_mem_desc.setEntryCount(std::max(size_t(1), subtask_entry_count));
  }
  const auto& query_mem_desc =
      collect_results_per_subtask ? subtask_query_mem_desc : kernel_.query_mem_desc;
  std::unique_ptr<QueryExecutionContext> subtask_query_exe_context_owned;
  auto& thread_query_exe_context_owned =
      shared_context_.getExecutionContextForThread(query_thread_idx);
  auto& query_exe_context_owned = collect_results_per_subtask
                                      ? subtask_query_exe_context_owned
                                      : thread_query_exe_context_owned;
  const bool do_render = kernel_.render_info_ && kernel_.render_info_->isInSitu();
  const CompilationResult& compilation_result =
      kernel_.query_comp_desc.getCompilationResult();
  const shared::TableKey& outer_table_key =
      ra_exe_unit_for_launch.union_all
          ? kernel_.frag_list[0].table_key
          : ra_exe_unit_for_launch.input_descs[0].getTableKey();

  if (!query_exe_context_owned) {
    try {
      // We pass fake col_buffers and frag_offsets. These are not actually used
      // for subtasks but shouldn't pass empty structures to avoid empty results.
      std::vector<std::vector<const int8_t*>> col_buffers(
          fetch_result_->col_buffers.size(),
          std::vector<const int8_t*>(fetch_result_->col_buffers[0].size()));
      ColumnBufferLayouts col_buffer_layouts(
          col_buffers.size(),
          std::vector<ColumnBufferLayout>(col_buffers[0].size(),
                                          ColumnBufferLayout::Fragment));
      std::vector<std::vector<uint64_t>> frag_offsets(
          fetch_result_->fragment_info.frag_offsets.size(),
          std::vector<uint64_t>(fetch_result_->fragment_info.frag_offsets[0].size()));
      query_exe_context_owned = query_mem_desc.getQueryExecutionContext(
          ra_exe_unit_for_launch,
          executor,
          kernel_.chosen_device_type,
          kernel_.kernel_dispatch_mode,
          kernel_.chosen_device_id,
          outer_table_key,
          total_num_input_rows_,
          col_buffers,
          col_buffer_layouts,
          std::vector<std::vector<const int64_t*>>{},
          frag_offsets,
          executor->getRowSetMemoryOwner(),
          compilation_result.output_columnar,
          query_mem_desc.sortOnGpu(),
          query_thread_idx,
          do_render ? kernel_.render_info_ : nullptr,
          kernel_.eo.allow_runtime_query_interrupt,
          kernel_.eo.defer_gpu_result_cpu_materialization);
    } catch (const OutOfHostMemory& e) {
      throw QueryExecutionError(ErrorCode::OUT_OF_CPU_MEM);
    }
  }

  const auto& outer_tab_frag_ids = kernel_.frag_list[0].fragment_ids;
  QueryExecutionContext* query_exe_context{query_exe_context_owned.get()};
  CHECK(query_exe_context);
  int32_t err{0};
  ResultSetPtr subtask_results;
  auto subtask_results_ptr = collect_results_per_subtask ? &subtask_results : nullptr;
  bool optimize_cuda_block_and_grid_sizes =
      kernel_.chosen_device_type == ExecutorDeviceType::GPU &&
      kernel_.eo.optimize_cuda_block_and_grid_sizes;
  if (ra_exe_unit_for_launch.groupby_exprs.empty()) {
    err = executor->executePlanWithoutGroupBy(ra_exe_unit_for_launch,
                                              compilation_result,
                                              kernel_.query_comp_desc.hoistLiterals(),
                                              subtask_results_ptr,
                                              ra_exe_unit_for_launch.target_exprs,
                                              kernel_.chosen_device_type,
                                              fetch_result_->col_buffers,
                                              query_exe_context,
                                              fetch_result_->fragment_info,
                                              executor->getDataMgr(),
                                              kernel_.chosen_device_id,
                                              start_rowid_,
                                              ra_exe_unit_for_launch.input_descs.size(),
                                              kernel_.eo.with_dynamic_watchdog,
                                              kernel_.eo.dynamic_watchdog_time_limit,
                                              kernel_.eo.allow_runtime_query_interrupt,
                                              do_render ? kernel_.render_info_ : nullptr,
                                              optimize_cuda_block_and_grid_sizes,
                                              start_rowid_ + num_rows_to_process_);
  } else {
    const auto scan_limit =
        collect_results_per_subtask ? int64_t(0) : ra_exe_unit_for_launch.scan_limit;
    err = executor->executePlanWithGroupBy(ra_exe_unit_for_launch,
                                           compilation_result,
                                           kernel_.query_comp_desc.hoistLiterals(),
                                           subtask_results_ptr,
                                           kernel_.chosen_device_type,
                                           fetch_result_->col_buffers,
                                           outer_tab_frag_ids,
                                           query_exe_context,
                                           fetch_result_->fragment_info,
                                           executor->getDataMgr(),
                                           kernel_.chosen_device_id,
                                           outer_table_key,
                                           scan_limit,
                                           start_rowid_,
                                           ra_exe_unit_for_launch.input_descs.size(),
                                           kernel_.eo.with_dynamic_watchdog,
                                           kernel_.eo.dynamic_watchdog_time_limit,
                                           kernel_.eo.allow_runtime_query_interrupt,
                                           do_render ? kernel_.render_info_ : nullptr,
                                           optimize_cuda_block_and_grid_sizes,
                                           start_rowid_ + num_rows_to_process_);
  }

  if (err) {
    throw_query_execution_error(
        err,
        kernel_.query_mem_desc.getQueryDescriptionType(),
        kernel_.kernel_dispatch_mode == ExecutorDispatchMode::MultifragmentKernel);
  }
  if (subtask_results) {
    shared_context_.addDeviceResults(std::move(subtask_results), outer_tab_frag_ids);
  }
}

#endif  // HAVE_TBB
