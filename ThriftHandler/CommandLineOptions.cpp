/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>

#include <algorithm>
#include <cctype>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>

using namespace std::string_literals;

#include <filesystem>
#include "Analyzer/Analyzer.h"
#include "CommandLineOptions.h"
#include "CudaMgr/CudaMgr.h"
#include "DataMgr/FileMgr/FileBuffer.h"
#include "DataMgr/FileMgr/FileInfo.h"
#include "ImportExport/ForeignDataImporter.h"
#include "MapDRelease.h"
#include "MigrationMgr/MigrationMgr.h"
#include "QueryEngine/EquiJoinCondition.h"
#include "QueryEngine/GpuOomRetryPolicy.h"
#include "QueryEngine/GroupByAndAggregate.h"
#include "QueryEngine/JoinHashTable/BaselineJoinHashTable.h"
#include "QueryEngine/JoinHashTable/BitmapJoinHashTable.h"
#include "QueryEngine/JoinHashTable/BoundingBoxIntersectJoinHashTable.h"
#include "QueryEngine/JoinHashTable/JoinColumnFetchPolicy.h"
#include "QueryEngine/JoinHashTable/PerfectJoinHashTable.h"
#include "QueryEngine/JoinHashTable/RankedBitmapJoinHashTable.h"
#include "QueryEngine/LoopControlFlow/JoinLoop.h"
#include "Shared/Compressor.h"
#include "Shared/Encryption.h"
#include "Shared/MathUtils.h"
#include "Shared/ScalableDecimalOps.h"
#include "Shared/SysDefinitions.h"
#include "StringDictionary/StringDictionary.h"
#include "Utils/DdlUtils.h"

bool g_enable_thrift_logs{false};

extern bool g_use_table_device_offset;
extern float g_fraction_code_cache_to_evict;
extern bool g_cache_string_hash;
extern bool g_enable_query_like_cache;
extern bool g_enable_idp_temporary_users;
extern bool g_enable_left_join_filter_hoisting;
extern int64_t g_large_ndv_threshold;
extern size_t g_large_ndv_multiplier;
extern int64_t g_bitmap_memory_limit;
extern bool g_enable_seconds_refresh;
extern bool g_enable_foreign_table_scheduled_refresh;
extern size_t g_approx_quantile_buffer;
extern size_t g_approx_quantile_centroids;
extern size_t g_parallel_top_min;
extern size_t g_parallel_top_max;
extern size_t g_watchdog_baseline_sort_max;
extern size_t g_streaming_topn_max;
extern size_t g_estimator_failure_max_groupby_size;
extern double g_ndv_groups_estimator_multiplier;
extern bool g_columnar_large_projections;
extern size_t g_columnar_large_projections_threshold;
extern bool g_enable_system_tables;
extern bool g_allow_system_dashboard_update;
extern bool g_allow_memory_status_log;
extern bool g_enable_logs_system_tables;
extern bool g_enable_logs_system_tables_auto_refresh;
extern std::string g_logs_system_tables_refresh_interval;
extern size_t g_logs_system_tables_max_files_count;
extern bool g_uniform_request_ids_per_thrift_call;
extern size_t g_gpu_code_cache_max_size_in_bytes;
extern std::string g_gpu_cubin_cache_path;
extern size_t g_gpu_cubin_cache_max_size_in_bytes;
extern unsigned int g_cuda_jit_max_parallel_threads;
extern bool g_enable_parallel_dictionary_uploads;
extern bool g_enable_packed_dictionary_uploads;
extern bool g_use_cpu_mem_pool_for_output_buffers;
extern bool g_use_cpu_mem_pool_size_for_max_cpu_slab_size;
extern bool g_verbose_lock_logging;
extern bool g_enable_data_mgr_global_lock;
extern bool g_enable_gpu_input_cpu_buffer_bypass;
extern bool g_enable_gpu_input_prefetch;
extern bool g_enable_gpu_input_batched_prefetch;
extern size_t g_gpu_input_prefetch_workers;
extern bool g_enable_gpu_aggregate_payload_host_mapping;
extern bool g_enable_gpu_selected_dense_aggregate_payload_fetch;
extern size_t g_gpu_input_cpu_buffer_bypass_staging_buffer_bytes;
extern size_t g_gpu_input_cpu_buffer_bypass_reader_threads;
extern size_t g_gpu_input_compressed_batch_max_bytes;
extern bool g_enable_gpu_input_compressed_pipeline;
extern bool g_enable_gpu_input_compressed_peer_exchange;
extern std::string g_gpu_input_cpu_buffer_bypass_mode;
extern size_t g_jump_buffer_slots_per_device;
extern bool g_enable_numa_local_jump_buffers;
extern bool g_enable_lazy_jump_buffer_allocation;
extern bool g_enable_background_jump_buffer_allocation;
extern std::string g_peer_copy_mode_name;
extern int g_peer_copy_mode;
extern bool g_enable_temporary_resultset_peer_access;
extern bool g_enable_temporary_resultset_payload_peer_access;
extern bool g_enable_partitioned_baseline_gpu_reduction;

extern std::string g_heavyiq_url;
extern size_t g_max_concurrent_llm_transform_call;
extern int32_t g_llm_transform_call_timeout_ms;
extern int64_t g_llm_transform_max_num_unique_value;

extern bool g_enable_gpu_dynamic_smem;
extern bool g_enable_smem_keyed_group_by;
extern bool g_enable_bitmap_hashjoin;
extern bool g_enable_ranked_bitmap_hashjoin;

extern bool g_force_exact_count_for_approx_count_distinct;

namespace File_Namespace {
extern bool g_enable_file_mgr_manifests;
extern bool g_enable_native_storage_compression;
extern bool g_enable_file_buffer_metadata_sidecar_only;
extern std::string g_native_storage_compression_codec;
extern size_t g_native_storage_compression_frame_size;
extern int g_native_storage_compression_gdeflate_level;
}  // namespace File_Namespace

namespace Catalog_Namespace {
extern bool g_log_user_id;
}
namespace Geospatial {
extern std::string g_importer_additional_proj_data_path;
}

bool g_enable_http_binary_server{true};

void CommandLineOptions::init_logging() {
  if (verbose_logging && logger::Severity::DEBUG1 < log_options_.severity_) {
    log_options_.severity_ = logger::Severity::DEBUG1;
  }
  validate_base_path();
  log_options_.set_base_path(base_path);
  logger::init(log_options_);
}
void CommandLineOptions::fillOptions() {
  po::options_description& desc = help_desc_;

  desc.add_options()("help,h", "Show available options.");
  desc.add_options()(
      "allow-cpu-retry",
      po::value<bool>(&g_allow_cpu_retry)
          ->default_value(g_allow_cpu_retry)
          ->implicit_value(true),
      R"(Allow the queries which failed on GPU to retry on CPU, even when watchdog is enabled.)");
  desc.add_options()("allow-loop-joins",
                     po::value<bool>(&allow_loop_joins)
                         ->default_value(allow_loop_joins)
                         ->implicit_value(true),
                     "Enable loop joins.");
  desc.add_options()(
      "enable-scalable-decimal-ops",
      po::value<bool>(&g_enable_scalable_decimal_ops)
          ->default_value(false)
          ->implicit_value(true),
      "Use wide exact arithmetic for supported native DECIMAL products and their "
      "aggregates (SUM, MIN, MAX, AVG). AVG returns DOUBLE after division.");
  desc.add_options()("bigint-count",
                     po::value<bool>(&g_bigint_count)
                         ->default_value(g_bigint_count)
                         ->implicit_value(true),
                     "Use 64-bit count.");
  desc.add_options()("llm-transform-max-num-unique-value",
                     po::value<int64_t>(&g_llm_transform_max_num_unique_value)
                         ->default_value(g_llm_transform_max_num_unique_value),
                     "The maximum number of unique values of the input expression of the "
                     "LLM_TRANSFORM operator.");

  desc.add_options()(
      "enable-executor-resource-mgr",
      po::value<bool>(&g_enable_executor_resource_mgr)
          ->default_value(g_enable_executor_resource_mgr)
          ->implicit_value(true),
      "Enable executor resource manager to track execution resources and selectively "
      "gate concurrency based on resource availability.");

  // Note we allow executor-cpu-result-mem-ratio to have values > 0 to allow
  // oversubscription of memory when warranted, but user should be careful with this as
  // too high a value can cause OOM errors.
  desc.add_options()(
      "executor-cpu-result-mem-ratio",
      po::value<double>(&g_executor_resource_mgr_cpu_result_mem_ratio)
          ->default_value(g_executor_resource_mgr_cpu_result_mem_ratio),
      "Set executor resource manager reserved memory for query result sets as a ratio "
      "greater than 0, representing the fraction of the system memory not allocated for "
      "the CPU buffer pool. Values of 1.0 are permitted to allow oversubscription when "
      "warranted, but too high a value can cause out-of-memory errors. Requires "
      "--executor-resource-mgr to be set. If \'use-cpu-mem-pool-for-output-buffers\' is "
      "enabled, we ignore this ratio when managing memory for query resultset.");

  desc.add_options()(
      "executor-cpu-result-mem-bytes",
      po::value<size_t>(&g_executor_resource_mgr_cpu_result_mem_bytes)
          ->default_value(g_executor_resource_mgr_cpu_result_mem_bytes),
      "Set executor resource manager reserved memory for query result sets in bytes, "
      "this overrides the default reservation of 80% the size of the system memory that "
      "is not allocated for the CPU buffer pool. Use 0 for auto. Requires "
      "--enable-executor-resource-mgr to be set. If "
      "\'use-cpu-mem-pool-for-output-buffers\' is enabled, we ignore this ratio when "
      "managing memory for query resultset.");

  // Note we allow executor-per-query-max-cpu-threads-ratio to have values > 1 to allow
  // oversubscription of threads when warranted, given we may be overly pessimistic about
  // kernel core occupation for some classes of queries. Care should be taken however with
  // setting this value too high as thrashing and thread starvation can result.
  desc.add_options()(
      "executor-per-query-max-cpu-threads-ratio",
      po::value<double>(&g_executor_resource_mgr_per_query_max_cpu_slots_ratio)
          ->default_value(g_executor_resource_mgr_per_query_max_cpu_slots_ratio),
      "Set max fraction of executor resource manager total CPU slots/threads that can be "
      "allocated for a single query. Requires --enable-executor-resource-mgr to be set.");

  // Note we allow executor-per-query-max-cpu-result-mem-ratio to have values > 0 to allow
  // oversubscription of memory when warranted, but user should be careful with this as
  // too high a value can cause OOM errors.
  desc.add_options()(
      "executor-per-query-max-cpu-result-mem-ratio",
      po::value<double>(&g_executor_resource_mgr_per_query_max_cpu_result_mem_ratio)
          ->default_value(g_executor_resource_mgr_per_query_max_cpu_result_mem_ratio),
      "Set max fraction of executor resource manager total CPU result memory reservation "
      "that can be "
      "allocated for a single query. Requires --enable-executor-resource-mgr to be set.");

  desc.add_options()(
      "allow-cpu-kernel-concurrency",
      po::value<bool>(&g_executor_resource_mgr_allow_cpu_kernel_concurrency)
          ->default_value(g_executor_resource_mgr_allow_cpu_kernel_concurrency)
          ->implicit_value(true),
      "Allow for multiple queries to run execution kernels concurrently on CPU. Requires "
      "--enable-executor-resource-mgr to be set.");

  desc.add_options()(
      "allow-cpu-gpu-kernel-concurrency",
      po::value<bool>(&g_executor_resource_mgr_allow_cpu_gpu_kernel_concurrency)
          ->default_value(g_executor_resource_mgr_allow_cpu_gpu_kernel_concurrency)
          ->implicit_value(true),
      "Allow multiple queries to run execution kernels concurrently on CPU while a "
      "GPU query is executing. Requires --enable-executor-resource-mgr to be set.");

  // Below controls whether multiple concurrent queries in conjunction can oversubscribe
  // CPU slots/threads Single query CPU slot oversubscription should be controlled with
  // --executor-per-query-max-cpu-threads-ratio (i.e. by setting it to > 1.0)

  desc.add_options()(
      "allow-cpu-thread-oversubscription-concurrency",
      po::value<bool>(
          &g_executor_resource_mgr_allow_cpu_slot_oversubscription_concurrency)
          ->default_value(
              g_executor_resource_mgr_allow_cpu_slot_oversubscription_concurrency)
          ->implicit_value(true),
      "Allow for concurrent query kernel execution even if it results in "
      "oversubscription of CPU threads. Caution should be used when turning this on as "
      "it can lead to thread exhaustion. Requires --enable-executor-resource-mgr to be "
      "set.");

  // Below controls whether multiple concurrent queries in conjunction can oversubscribe
  // CPU result memory. Single query CPU result memory oversubscription should be
  // controlled with
  // --executor-per-query-cpu-result-mem-ratio (i.e. by setting it to > 1.0)

  desc.add_options()(
      "allow-cpu-result-mem-oversubscription-concurrency",
      po::value<bool>(
          &g_executor_resource_mgr_allow_cpu_result_mem_oversubscription_concurrency)
          ->default_value(
              g_executor_resource_mgr_allow_cpu_result_mem_oversubscription_concurrency)
          ->implicit_value(true),
      "Allow for concurrent query kernel execution even if it results in "
      "oversubscription of CPU memory. Caution should be used when turning this on as it "
      "can lead to out-of-memory errors. Requires --enable-executor-resource-mgr to be "
      "set.");

  desc.add_options()(
      "executor-max-available-resource-use-ratio",
      po::value<double>(&g_executor_resource_mgr_max_available_resource_use_ratio)
          ->default_value(g_executor_resource_mgr_max_available_resource_use_ratio),
      "Set max proportion (0 < ratio <= 1.0) of available resources that should be "
      "granted to a query. Requires --executor-resource-mgr to be set");

  desc.add_options()(
      "allow-auto-shrink-num-cpu-slot-for-groupby-query",
      po::value<bool>(
          &g_executor_resource_mgr_allow_auto_shrink_num_cpu_slot_for_groupby_query)
          ->default_value(
              g_executor_resource_mgr_allow_auto_shrink_num_cpu_slot_for_groupby_query),
      "Allow for shrinking the number of CPU slots to execute groupby query if the query "
      "requires too much memory for query resultset. Requires "
      "--enable-executor-resource-mgr.");

  desc.add_options()(
      "max-num-gpu-per-query",
      po::value<int>(&g_max_num_gpu_per_query)->default_value(g_max_num_gpu_per_query),
      "Sets the maximum number of GPUs that each query can utilize. If this value "
      "exceeds the total number of GPUs available in the system, it will automatically "
      "be adjusted to the system's limit. The default value is 0, which indicates that "
      "the query engine will attempt to use all available GPUs. And the value should be "
      "larger or equal to zero.");

  desc.add_options()("calcite-max-mem",
                     po::value<size_t>(&system_parameters.calcite_max_mem)
                         ->default_value(system_parameters.calcite_max_mem),
                     "Max memory available to calcite JVM.");
  desc.add_options()("calcite-port",
                     po::value<int>(&system_parameters.calcite_port)
                         ->default_value(system_parameters.calcite_port),
                     "Calcite port number.");
  desc.add_options()("config",
                     po::value<std::string>(&system_parameters.config_file),
                     "Path to server configuration file.");
  desc.add_options()("cpu-buffer-mem-bytes",
                     po::value<size_t>(&system_parameters.cpu_buffer_mem_bytes)
                         ->default_value(system_parameters.cpu_buffer_mem_bytes),
                     "Size of memory reserved for CPU buffers, in bytes.");

  desc.add_options()("cpu-only",
                     po::value<bool>(&system_parameters.cpu_only)
                         ->default_value(system_parameters.cpu_only)
                         ->implicit_value(true),
                     "Run on CPU only, even if GPUs are available.");
  desc.add_options()("cuda-block-size",
                     po::value<size_t>(&system_parameters.cuda_block_size)
                         ->default_value(system_parameters.cuda_block_size),
                     "Size of block to use on NVIDIA GPU.");
  desc.add_options()("cuda-grid-size",
                     po::value<size_t>(&system_parameters.cuda_grid_size)
                         ->default_value(system_parameters.cuda_grid_size),
                     "Size of grid to use on NVIDIA GPU.");
  desc.add_options()("optimize-cuda-block-and-grid-sizes",
                     po::value<bool>(&optimize_cuda_block_and_grid_sizes)
                         ->default_value(false)
                         ->implicit_value(true));

  desc.add_options()(
      "data",
      po::value<std::string>(&base_path)->required()->default_value("storage"),
      "Directory path to HeavyDB data storage (catalogs, raw data, log files, etc).");
  positional_options.add("data", 1);
  desc.add_options()("db-query-list",
                     po::value<std::string>(&db_query_file),
                     "Path to file containing HeavyDB warmup queries.");
  desc.add_options()(
      "exit-after-warmup",
      po::value<bool>(&exit_after_warmup)->default_value(false)->implicit_value(true),
      "Exit after HeavyDB warmup queries.");
  desc.add_options()("dynamic-watchdog-time-limit",
                     po::value<unsigned>(&dynamic_watchdog_time_limit)
                         ->default_value(dynamic_watchdog_time_limit)
                         ->implicit_value(10000),
                     "Dynamic watchdog time limit, in milliseconds.");
  desc.add_options()("enable-data-recycler",
                     po::value<bool>(&enable_data_recycler)
                         ->default_value(enable_data_recycler)
                         ->implicit_value(true),
                     "Use data recycler.");
  desc.add_options()("use-hashtable-cache",
                     po::value<bool>(&use_hashtable_cache)
                         ->default_value(use_hashtable_cache)
                         ->implicit_value(true),
                     "Use hashtable cache.");
  desc.add_options()("use-query-resultset-cache",
                     po::value<bool>(&g_use_query_resultset_cache)
                         ->default_value(g_use_query_resultset_cache)
                         ->implicit_value(true),
                     "Use query resultset cache.");
  desc.add_options()("use-chunk-metadata-cache",
                     po::value<bool>(&g_use_chunk_metadata_cache)
                         ->default_value(g_use_chunk_metadata_cache)
                         ->implicit_value(true),
                     "Use chunk metadata cache.");
  desc.add_options()(
      "hashtable-cache-total-bytes",
      po::value<size_t>(&hashtable_cache_total_bytes)
          ->default_value(hashtable_cache_total_bytes)
          ->implicit_value(4294967296),
      "Size of total memory space for hashtable cache, in bytes (default: 4GB).");
  desc.add_options()("max-cacheable-hashtable-size-bytes",
                     po::value<size_t>(&max_cacheable_hashtable_size_bytes)
                         ->default_value(max_cacheable_hashtable_size_bytes)
                         ->implicit_value(2147483648),
                     "The maximum size of hashtable that is available to cache, in "
                     "bytes (default: 2GB).");
  desc.add_options()(
      "query-resultset-cache-total-bytes",
      po::value<size_t>(&g_query_resultset_cache_total_bytes)
          ->default_value(g_query_resultset_cache_total_bytes),
      "Size of total memory space for query resultset cache, in bytes (default: 4GB).");
  desc.add_options()("max-query-resultset-size-bytes",
                     po::value<size_t>(&g_max_cacheable_query_resultset_size_bytes)
                         ->default_value(g_max_cacheable_query_resultset_size_bytes),
                     "The maximum size of query resultset that is available to cache, in "
                     "bytes (default: 2GB).");
  desc.add_options()("allow-auto-query-resultset-caching",
                     po::value<bool>(&g_allow_auto_resultset_caching)
                         ->default_value(g_allow_auto_resultset_caching)
                         ->implicit_value(true),
                     "Allow automatic query resultset caching when the size of "
                     "query resultset is smaller or equal to the threshold defined "
                     "by `auto-resultset-caching-threshold-bytes`, in bytes (to "
                     "enable this, query resultset recycler "
                     "should be enabled, default: 1048576 bytes (or 1MB)).");
  desc.add_options()("allow-approx-quantile-query-resultset-caching",
                     po::value<bool>(&g_allow_approx_quantile_resultset_caching)
                         ->default_value(g_allow_approx_quantile_resultset_caching)
                         ->implicit_value(true),
                     "Allow query resultset caching when approximate quantile-like "
                     "query functions are used (such as approx_median, or "
                     "approx_quantile) and query resultset caching is enabled. ");
  desc.add_options()(
      "auto-resultset-caching-threshold-bytes",
      po::value<size_t>(&g_auto_resultset_caching_threshold)
          ->default_value(g_auto_resultset_caching_threshold),
      "A threshold that allows caching query resultset automatically if the size of "
      "resultset is less than it, in bytes (default: 1MB).");
  desc.add_options()("allow-query-step-skipping",
                     po::value<bool>(&g_allow_query_step_skipping)
                         ->default_value(g_allow_query_step_skipping)
                         ->implicit_value(true),
                     "Allow query step skipping when multi-step query has at least "
                     "one cached query resultset.");
  desc.add_options()("enable-debug-timer",
                     po::value<bool>(&g_enable_debug_timer)
                         ->default_value(g_enable_debug_timer)
                         ->implicit_value(true),
                     "Enable debug timer logging.");
  desc.add_options()("enable-dynamic-watchdog",
                     po::value<bool>(&enable_dynamic_watchdog)
                         ->default_value(enable_dynamic_watchdog)
                         ->implicit_value(true),
                     "Enable dynamic watchdog.");
  desc.add_options()("enable-filter-push-down",
                     po::value<bool>(&g_enable_filter_push_down)
                         ->default_value(g_enable_filter_push_down)
                         ->implicit_value(true),
                     "Enable filter push down through joins.");
  desc.add_options()(
      "enable-bbox-intersect-hashjoin",
      po::value<bool>(&g_enable_bbox_intersect_hashjoin)
          ->default_value(g_enable_bbox_intersect_hashjoin)
          ->implicit_value(true),
      "Enable the bounding box intersect hash join framework to enable post-filtering of "
      "pairs of geometries before actually comptuing geometry function.");
  desc.add_options()(
      "enable-bitmap-hashjoin",
      po::value<bool>(&g_enable_bitmap_hashjoin)
          ->default_value(g_enable_bitmap_hashjoin)
          ->implicit_value(true),
      "Enable exact bitmap membership hash tables for SEMI and ANTI joins.");
  desc.add_options()("enable-ranked-bitmap-hashjoin",
                     po::value<bool>(&g_enable_ranked_bitmap_hashjoin)
                         ->default_value(g_enable_ranked_bitmap_hashjoin)
                         ->implicit_value(true),
                     "Enable ranked bitmap hash tables for eligible GPU inner joins.");
  desc.add_options()("enable-hash-join-layout-fallback",
                     po::value<bool>(&g_enable_hash_join_layout_fallback)
                         ->default_value(g_enable_hash_join_layout_fallback)
                         ->implicit_value(true),
                     "Allow additional hash join layouts and eligible loop fallbacks.");
  desc.add_options()(
      "enable-inner-loop-join-condition",
      po::value<bool>(&g_enable_inner_loop_join_condition)
          ->default_value(false)
          ->implicit_value(true),
      "Test INNER nested-loop join conditions in the loop instead of the row filter.");
  desc.add_options()("enable-parallel-join-column-fetch",
                     po::value<bool>(&g_enable_parallel_join_column_fetch)
                         ->default_value(false)
                         ->implicit_value(true),
                     "Allow concurrent fetches of physical GPU hash-join columns.");
  desc.add_options()(
      "enable-gpu-oom-retry-policy",
      po::value<bool>(&g_enable_gpu_oom_retry_policy)
          ->default_value(false)
          ->implicit_value(true),
      "Allow a GPU query to recover from memory pressure by retrying "
      "one fragment at a time. Does not grant permission to retry on CPU.");
  desc.add_options()("enable-hashjoin-many-to-many",
                     po::value<bool>(&g_enable_hashjoin_many_to_many)
                         ->default_value(g_enable_hashjoin_many_to_many)
                         ->implicit_value(true),
                     "Enable the bounding box intersect hash join framework to more "
                     "spatial join operators for pairs of geometry types corresponding "
                     "to many-to-many relationship.");
  desc.add_options()("enable-distance-rangejoin",
                     po::value<bool>(&g_enable_distance_rangejoin)
                         ->default_value(g_enable_distance_rangejoin)
                         ->implicit_value(true),
                     "Enable accelerating point distance joins with a hash table. "
                     "This rewrites ST_Distance when using an upperbound (<= X).");
  desc.add_options()("enable-runtime-query-interrupt",
                     po::value<bool>(&enable_runtime_query_interrupt)
                         ->default_value(enable_runtime_query_interrupt)
                         ->implicit_value(true),
                     "Enable runtime query interrupt.");
  desc.add_options()("enable-non-kernel-time-query-interrupt",
                     po::value<bool>(&enable_non_kernel_time_query_interrupt)
                         ->default_value(enable_non_kernel_time_query_interrupt)
                         ->implicit_value(true),
                     "Enable non-kernel time query interrupt.");
  desc.add_options()("pending-query-interrupt-freq",
                     po::value<unsigned>(&pending_query_interrupt_freq)
                         ->default_value(pending_query_interrupt_freq)
                         ->implicit_value(1000),
                     "A frequency of checking the request of pending query "
                     "interrupt from user (in millisecond).");
  desc.add_options()("running-query-interrupt-freq",
                     po::value<double>(&running_query_interrupt_freq)
                         ->default_value(running_query_interrupt_freq)
                         ->implicit_value(0.5),
                     "A frequency of checking the request of running query "
                     "interrupt from user (0.0 (less frequent) ~ (more frequent) 1.0).");
  desc.add_options()("multi-instance",
                     po::value<bool>(&g_multi_instance)
                         ->default_value(g_multi_instance)
                         ->implicit_value(true),
                     "Enable multiple servers running in the same --data directory.");
  desc.add_options()("lockfile-lock-extension-milliseconds",
                     po::value<size_t>(&g_lockfile_lock_extension_milliseconds)
                         ->default_value(g_lockfile_lock_extension_milliseconds),
                     "Length of time that --multi-instance will extend a read lock. "
                     "(Zero to disable extending.)");
  desc.add_options()("use-estimator-result-cache",
                     po::value<bool>(&use_estimator_result_cache)
                         ->default_value(use_estimator_result_cache)
                         ->implicit_value(true),
                     "Use estimator result cache.");
  desc.add_options()("enable-filtered-count-cache",
                     po::value<bool>(&g_enable_filtered_count_cache)
                         ->default_value(false)
                         ->implicit_value(true),
                     "Reuse exact pre-flight counts for eligible filtered projections.");
  desc.add_options()("enable-string-dict-hash-cache",
                     po::value<bool>(&g_cache_string_hash)
                         ->default_value(g_cache_string_hash)
                         ->implicit_value(true),
                     "Cache string hash values in string dictionaries during import.");
  desc.add_options()("enable-thrift-logs",
                     po::value<bool>(&g_enable_thrift_logs)
                         ->default_value(g_enable_thrift_logs)
                         ->implicit_value(true),
                     "Enable writing messages directly from thrift to stdout/stderr.");
  desc.add_options()("enable-watchdog",
                     po::value<bool>(&enable_watchdog)
                         ->default_value(enable_watchdog)
                         ->implicit_value(true),
                     "Enable watchdog.");
  desc.add_options()("watchdog-max-projected-rows-per-device",
                     po::value<size_t>(&watchdog_max_projected_rows_per_device)
                         ->default_value(watchdog_max_projected_rows_per_device),
                     "Max number of rows allowed to be projected when running a query "
                     "with watchdog enabled.");
  desc.add_options()(
      "preflight-count-query-threshold",
      po::value<size_t>(&preflight_count_query_threshold)
          ->default_value(preflight_count_query_threshold),
      "Threshold to run pre-flight count query which computes # output rows accurately.");
  desc.add_options()(
      "watchdog-none-encoded-string-translation-limit",
      po::value<size_t>(&g_watchdog_none_encoded_string_translation_limit)
          ->default_value(g_watchdog_none_encoded_string_translation_limit),
      "Max number of none-encoded strings allowed to be translated "
      "to dictionary-encoded with watchdog enabled");
  desc.add_options()("filter-push-down-selectivity-threshold",
                     po::value<float>(&g_filter_push_down_max_selectivity)
                         ->default_value(g_filter_push_down_max_selectivity)
                         ->implicit_value(g_filter_push_down_max_selectivity),
                     "A threshold of a selectivity of filters that are pushed "
                     "down to determine whether enabling the filter-predicate pushdown "
                     "(valid range: 0.0 ~ 1.0).");
  desc.add_options()(
      "filter-push-down-selectivity-override-max-passing-num-rows",
      po::value<size_t>(&g_filter_push_down_selectivity_override_max_passing_num_rows)
          ->default_value(g_filter_push_down_selectivity_override_max_passing_num_rows)
          ->implicit_value(g_filter_push_down_selectivity_override_max_passing_num_rows),
      "A threshold of the number of rows passing filter predicates to determine whether "
      "enabling the filter-predicate pushdown, which overrides the "
      "\'filter-push-down-selectivity-threshold\' threshold");

  desc.add_options()("from-table-reordering",
                     po::value<bool>(&g_from_table_reordering)
                         ->default_value(g_from_table_reordering)
                         ->implicit_value(true),
                     "Enable automatic table reordering in FROM clause.");
  desc.add_options()("gpu-buffer-mem-bytes",
                     po::value<size_t>(&system_parameters.gpu_buffer_mem_bytes)
                         ->default_value(system_parameters.gpu_buffer_mem_bytes),
                     "Size of memory reserved for GPU buffers, in bytes, per GPU.");
  desc.add_options()("gpu-input-mem-limit",
                     po::value<double>(&system_parameters.gpu_input_mem_limit)
                         ->default_value(system_parameters.gpu_input_mem_limit),
                     "Force query to CPU when input data memory usage exceeds this "
                     "percentage of available GPU memory.");
  desc.add_options()("watchdog-in-clause-max-num-elem-non-bitmap",
                     po::value<size_t>(&g_watchdog_in_clause_max_num_elem_non_bitmap)
                         ->default_value(g_watchdog_in_clause_max_num_elem_non_bitmap),
                     "Max number of unique values allowed to process IN-clause without "
                     "using a bitmap when watchdog is enabled.");
  desc.add_options()("watchdog-in-clause-max-num-elem-bitmap",
                     po::value<size_t>(&g_watchdog_in_clause_max_num_elem_bitmap)
                         ->default_value(g_watchdog_in_clause_max_num_elem_bitmap),
                     "Max number of unique values allowed to "
                     "process IN-clause using a bitmap when watchdog is enabled.");
  desc.add_options()(
      "watchdog-in-clause-max-num-input-rows",
      po::value<size_t>(&g_watchdog_in_clause_max_num_input_rows)
          ->default_value(g_watchdog_in_clause_max_num_input_rows),
      "Max number of input rows allowed to process IN-clause when watchdog is enabled");
  desc.add_options()("in-clause-num-elem-skip-bitmap",
                     po::value<size_t>(&g_in_clause_num_elem_skip_bitmap)
                         ->default_value(g_in_clause_num_elem_skip_bitmap),
                     "# values to skip constructing a bitmap to process IN-clause");

  desc.add_options()(
      "hll-precision-bits",
      po::value<int>(&g_hll_precision_bits)
          ->default_value(g_hll_precision_bits)
          ->implicit_value(g_hll_precision_bits),
      "Number of bits used from the hash value used to specify the bucket number.");

  desc.add_options()(
      "force-exact-count-for-approx-count-distinct",
      po::value<bool>(&g_force_exact_count_for_approx_count_distinct)
          ->default_value(g_force_exact_count_for_approx_count_distinct)
          ->implicit_value(true),
      "Always return an exact distinct count for APPROX_COUNT_DISTINCT function calls. "
      "Note that this may result in higher memory utilization and more latency for "
      "queries with APPROX_COUNT_DISTINCT function calls.");

  desc.add_options()("http-port",
                     po::value<int>(&http_port)->default_value(http_port),
                     "HTTP port number.");
  desc.add_options()("http-binary-port",
                     po::value<int>(&http_binary_port)->default_value(http_binary_port),
                     "HTTP binary port number.");
  desc.add_options()(
      "idle-session-duration",
      po::value<int>(&idle_session_duration)->default_value(idle_session_duration),
      "Maximum duration of idle session.");
  desc.add_options()("enable-extended-fragment-skipping",
                     po::value<bool>(&g_enable_extended_fragment_skipping)
                         ->default_value(false)
                         ->implicit_value(true),
                     "Use DECIMAL bounds for fragment skipping and bypass fragment "
                     "skipping on intermediate results.");
  desc.add_options()("enable-join-key-normalization",
                     po::value<bool>(&g_enable_join_key_normalization)
                         ->default_value(false)
                         ->implicit_value(true),
                     "Orient equijoin keys to combine equalities written in opposite "
                     "operand orders into a composite hash key.");
  desc.add_options()("inner-join-fragment-skipping",
                     po::value<bool>(&g_inner_join_fragment_skipping)
                         ->default_value(g_inner_join_fragment_skipping)
                         ->implicit_value(true),
                     "Enable/disable inner join fragment skipping. This feature is "
                     "considered stable and is enabled by default. This "
                     "parameter will be removed in a future release.");
  desc.add_options()(
      "max-session-duration",
      po::value<int>(&max_session_duration)->default_value(max_session_duration),
      "Maximum duration of active session.");
  desc.add_options()("num-sessions",
                     po::value<int>(&system_parameters.num_sessions)
                         ->default_value(system_parameters.num_sessions),
                     "Maximum number of active session.");
  desc.add_options()(
      "max-num-users",
      po::value<int>(&system_parameters.max_num_users)
          ->default_value(system_parameters.max_num_users),
      "Maximum number of database users that can be created (-1 = unlimited).");
  desc.add_options()(
      "max-total-rows",
      po::value<int64_t>(&system_parameters.max_total_rows)
          ->default_value(system_parameters.max_total_rows),
      "Maximum total number of rows across all user tables (-1 = unlimited).");
  desc.add_options()("null-div-by-zero",
                     po::value<bool>(&g_null_div_by_zero)
                         ->default_value(g_null_div_by_zero)
                         ->implicit_value(true),
                     "Return null on division by zero instead of throwing an exception.");
  desc.add_options()(
      "num-reader-threads",
      po::value<size_t>(&num_reader_threads)->default_value(num_reader_threads),
      "Number of reader threads to use.");
  desc.add_options()(
      "max-import-threads",
      po::value<size_t>(&g_max_import_threads)->default_value(g_max_import_threads),
      "Max number of default import threads to use (num hardware threads will be used "
      "instead if lower). Can be overriden with copy statement threads option).");
  desc.add_options()(
      "bbox-intersect-max-table-size-bytes",
      po::value<size_t>(&g_bbox_intersect_max_table_size_bytes)
          ->default_value(g_bbox_intersect_max_table_size_bytes),
      "The maximum size in bytes of the hash table for bounding box intersect.");
  desc.add_options()("bbox-intersect-target-entries-per-bin",
                     po::value<double>(&g_bbox_intersect_target_entries_per_bin)
                         ->default_value(g_bbox_intersect_target_entries_per_bin),
                     "The target number of entries per bin for bounding box intersect");
  desc.add_options()("port,p",
                     po::value<int>(&system_parameters.omnisci_server_port)
                         ->default_value(system_parameters.omnisci_server_port),
                     "TCP Port number.");
  desc.add_options()("num-gpus",
                     po::value<int>(&system_parameters.num_gpus)
                         ->default_value(system_parameters.num_gpus),
                     "Number of gpus to use.");
  desc.add_options()(
      "read-only",
      po::value<bool>(&read_only)->default_value(read_only)->implicit_value(true),
      "Enable read-only mode.");

  desc.add_options()(
      "res-gpu-mem",
      po::value<size_t>(&reserved_gpu_mem)->default_value(reserved_gpu_mem),
      "Reduces GPU memory available to the HeavyDB allocator by this amount. Used for "
      "compiled code cache and ancillary GPU functions and other processes that may also "
      "be using the GPU concurrent with HeavyDB.");

  desc.add_options()("start-gpu",
                     po::value<int>(&system_parameters.start_gpu)
                         ->default_value(system_parameters.start_gpu),
                     "First gpu to use.");
  desc.add_options()("trivial-loop-join-threshold",
                     po::value<unsigned>(&g_trivial_loop_join_threshold)
                         ->default_value(g_trivial_loop_join_threshold)
                         ->implicit_value(1000),
                     "The maximum number of rows in the inner table of a loop join "
                     "considered to be trivially small.");
  desc.add_options()(
      "uniform-request-ids-per-thrift-call",
      po::value<bool>(&g_uniform_request_ids_per_thrift_call)
          ->default_value(g_uniform_request_ids_per_thrift_call)
          ->implicit_value(true),
      "If true (default) then assign the same request_id to thrift calls that were "
      "initiated by the same external thrift call.  If false then assign different "
      "request_ids and log the parent/child relationships.");
  desc.add_options()("verbose",
                     po::value<bool>(&verbose_logging)
                         ->default_value(verbose_logging)
                         ->implicit_value(true),
                     "Write additional debug log messages to server logs.");
  desc.add_options()("verbose-lock-logging",
                     po::value<bool>(&g_verbose_lock_logging)
                         ->default_value(g_verbose_lock_logging)
                         ->implicit_value(true),
                     "Verbose logs for lock acquisition.");
  desc.add_options()(
      "enable-runtime-udf",
      po::value<bool>(&enable_runtime_udf)
          ->default_value(enable_runtime_udf)
          ->implicit_value(true),
      "DEPRECATED. Please use `enable-runtime-udfs` instead as this flag will be removed "
      "in the near future.");
  desc.add_options()(
      "enable-runtime-udfs",
      po::value<bool>(&enable_runtime_udfs)
          ->default_value(enable_runtime_udfs)
          ->implicit_value(true),
      "Enable runtime UDF registration by passing signatures and corresponding LLVM IR "
      "to the `register_runtime_udf` endpoint. For use with the Python Remote Backend "
      "Compiler server, packaged separately.");
  desc.add_options()("enable-udf-registration-for-all-users",
                     po::value<bool>(&enable_udf_registration_for_all_users)
                         ->default_value(enable_udf_registration_for_all_users)
                         ->implicit_value(true),
                     "Allow all users, not just superusers, to register runtime "
                     "UDFs/UDTFs. Option only valid if  "
                     "`--enable-runtime-udfs` is set to true.");
  desc.add_options()("version,v", "Print Version Number.");
  desc.add_options()("enable-string-functions",
                     po::value<bool>(&g_enable_string_functions)
                         ->default_value(g_enable_string_functions)
                         ->implicit_value(true),
                     "Enable experimental string functions.");
  desc.add_options()("enable-experimental-string-functions",
                     po::value<bool>(&g_enable_string_functions)
                         ->default_value(g_enable_string_functions)
                         ->implicit_value(true),
                     "DEPRECATED. String functions are now enabled by default, "
                     "but can still be controlled with --enable-string-functions.");
  desc.add_options()(
      "enable-fsi",
      po::value<bool>(&g_enable_fsi)->default_value(g_enable_fsi)->implicit_value(true),
      "Enable foreign storage interface.");

  desc.add_options()("enable-legacy-delimited-import",
                     po::value<bool>(&g_enable_legacy_delimited_import)
                         ->default_value(g_enable_legacy_delimited_import)
                         ->implicit_value(true),
                     "Use legacy importer for delimited sources.");
#ifdef ENABLE_IMPORT_PARQUET
  desc.add_options()(
      "enable-parquet-import-scheduling",
      po::value<bool>(&g_enable_parquet_import_scheduling)
          ->default_value(false)
          ->implicit_value(true),
      "Schedule explicit Parquet COPY threads across fragments and columns.");
  desc.add_options()("enable-legacy-parquet-import",
                     po::value<bool>(&g_enable_legacy_parquet_import)
                         ->default_value(g_enable_legacy_parquet_import)
                         ->implicit_value(true),
                     "Use legacy importer for parquet sources.");
#endif
  desc.add_options()("enable-legacy-raster-import",
                     po::value<bool>(&g_enable_legacy_raster_import)
                         ->default_value(g_enable_legacy_raster_import)
                         ->implicit_value(true),
                     "Use legacy importer for raster sources (on by default).");
#ifdef EE_FSI_ODBC
  desc.add_options()("enable-fsi-odbc-import",
                     po::value<bool>(&g_enable_fsi_odbc_import)
                         ->default_value(g_enable_fsi_odbc_import)
                         ->implicit_value(true),
                     "Use FSI importer for ODBC sources.");
#endif
  desc.add_options()("enable-fsi-regex-import",
                     po::value<bool>(&g_enable_fsi_regex_import)
                         ->default_value(g_enable_fsi_regex_import)
                         ->implicit_value(true),
                     "Use FSI importer for regex parsed sources.");

  desc.add_options()("enable-add-metadata-columns",
                     po::value<bool>(&g_enable_add_metadata_columns)
                         ->default_value(g_enable_add_metadata_columns)
                         ->implicit_value(true),
                     "Enable add_metadata_columns COPY FROM WITH option (Beta).");

  desc.add_options()("disk-cache-path",
                     po::value<std::string>(&disk_cache_config.path),
                     "Specify the path for the disk cache.");

  desc.add_options()(
      "disk-cache-level",
      po::value<std::string>(&(disk_cache_level))->default_value("foreign_tables"),
      "Specify level of disk cache. Valid options are 'foreign_tables', "
      "'local_tables', 'none', and 'all'.");

  desc.add_options()("disk-cache-size",
                     po::value<size_t>(&(disk_cache_config.size_limit)),
                     "Specify a maximum size for the disk cache in bytes.");

#ifdef HAVE_AWS_S3

  desc.add_options()("encryption-key-store",
                     po::value<std::string>(&encryption_key_store_path),
                     "Path to directory where encryption related keys will reside.");
  desc.add_options()(
      "allow-s3-server-privileges",
      po::value<bool>(&g_allow_s3_server_privileges)
          ->default_value(g_allow_s3_server_privileges)
          ->implicit_value(true),
      "Allow S3 server privileges, if IAM user credentials are not provided. Credentials "
      "may be specified with "
      "environment variables (such as AWS_ACCESS_KEY_ID,  AWS_SECRET_ACCESS_KEY, etc), "
      "an AWS credentials file, or when running on an EC2 instance, with an IAM role "
      "that is attached to the instance.");
  desc.add_options()("allow-s3-imds-check",
                     po::value<bool>(&g_allow_s3_imds_check)
                         ->default_value(g_allow_s3_imds_check)
                         ->implicit_value(true),
                     "S3 IMDS checking is disabled by default, unless either "
                     "allow-s3-server-privileges or allow-s3-imds-check"
                     "are set. This option allows it to be re-enabled independently of "
                     "server privilege.");
#endif  // defined(HAVE_AWS_S3)
  desc.add_options()(
      "enable-interoperability",
      po::value<bool>(&g_enable_interop)
          ->default_value(g_enable_interop)
          ->implicit_value(true),
      "Enable offloading of query portions to an external execution engine.");
  desc.add_options()("enable-union",
                     po::value<bool>(&g_enable_union)
                         ->default_value(g_enable_union)
                         ->implicit_value(true),
                     "DEPRECATED. UNION ALL is enabled by default. Please remove "
                     "use of this option, as it may be disabled in the future.");
  desc.add_options()(
      "calcite-service-timeout",
      po::value<size_t>(&system_parameters.calcite_timeout)
          ->default_value(system_parameters.calcite_timeout),
      "Calcite server timeout (milliseconds). Increase this on systems with frequent "
      "schema changes or when running large numbers of parallel queries.");

  desc.add_options()("calcite-service-keepalive",
                     po::value<size_t>(&system_parameters.calcite_keepalive)
                         ->default_value(system_parameters.calcite_keepalive)
                         ->implicit_value(true),
                     "Enable keepalive on Calcite connections.");
#ifdef HAVE_RENDERING
  desc.add_options()("rendering",
                     po::value<bool>(&enable_rendering)
                         ->default_value(enable_rendering)
                         ->implicit_value(true),
                     "Enable backend rendering.");
  desc.add_options()(
      "render-mem-bytes",
      po::value<size_t>(&render_mem_bytes)->default_value(render_mem_bytes),
      "Size of memory reserved for rendering, in bytes.");
  desc.add_options()("max-concurrent-render-sessions",
                     po::value<size_t>(&max_concurrent_render_sessions)
                         ->default_value(max_concurrent_render_sessions),
                     "Max number of concurrent render sessions (SessionId:WidgetId)");
  desc.add_options()("enable-auto-clear-render-mem",
                     po::value<bool>(&enable_auto_clear_render_mem)
                         ->default_value(enable_auto_clear_render_mem)
                         ->implicit_value(true),
                     "Enable auto clearing of render memory on OutOfGpuMemory errors.");
  desc.add_options()(
      "render-oom-retry-threshold",
      po::value<int>(&render_oom_retry_threshold)
          ->default_value(render_oom_retry_threshold),
      "If enable-auto-clear-render-mem is true, a retry of the render command can be "
      "performed after an OutOfGpuMemoryError exception. A retry will only occur if the "
      "first run took less than the threshold set here (in milliseconds). A value of 0 "
      "will disable retries on render OOM.");
#endif  // HAVE_RENDERING
  desc.add_options()(
      "ldap-uri",
      po::value<std::string>(&authMetadata.uri)->default_value(std::string("")),
      "ldap server uri. Enterprise only.");
  desc.add_options()(
      "ldap-dn",
      po::value<std::string>(&authMetadata.distinguishedName)
          ->default_value(std::string("uid=%s,cn=users,cn=accounts,dc=mapd,dc=com")),
      "ldap DN Distinguished Name. Enterprise only.");
  desc.add_options()(
      "ldap-role-query-url",
      po::value<std::string>(&authMetadata.ldapQueryUrl)->default_value(std::string("")),
      "ldap query role URL. Enterprise only.");
  desc.add_options()(
      "ldap-role-query-regex",
      po::value<std::string>(&authMetadata.ldapRoleRegex)->default_value(std::string("")),
      "RegEx to use to extract role from role query result. Enterprise only.");
  desc.add_options()("ldap-superuser-role",
                     po::value<std::string>(&authMetadata.ldapSuperUserRole)
                         ->default_value(std::string("")),
                     "The role name to identify a superuser. Enterprise only.");
#ifdef HAVE_SAML
  desc.add_options()("saml-metadata-file",
                     po::value<std::string>(&authMetadata.samlIdpMetadataFile)
                         ->default_value(std::string("")),
                     "Path to Identity provider metadata file. Enterprise only.");
  desc.add_options()("saml-sp-target-url",
                     po::value<std::string>(&authMetadata.samlSpTargetUrl)
                         ->default_value(std::string("")),
                     "URL of the service provider for which SAML assertions should be "
                     "generated. Enterprise only.");
  desc.add_options()("saml-sync-roles",
                     po::value<bool>(&authMetadata.samlSyncRoles)->default_value(false),
                     "Enable mapping of SAML groups to HeavyDB roles. Enterprise only.");
  desc.add_options()(
      "saml-signed-response",
      po::value<bool>(&authMetadata.samlSignedResponse)->default_value(true),
      "Are SAML responses signed by IdP? Enterprise only.");
  desc.add_options()(
      "saml-signed-assertion",
      po::value<bool>(&authMetadata.samlSignedAssertion)->default_value(true),
      "Are SAML assertions signed by IdP? Enterprise only.");
#endif  // HAVE_SAML
  desc.add_options()(
      "allow-local-auth-fallback",
      po::value<bool>(&authMetadata.allowLocalAuthFallback)
          ->default_value(false)
          ->implicit_value(true),
      "Enables fallback to internally-stored login credentials if SAML logins and/or "
      "LDAP logins are enabled, but those fail.");
  desc.add_options()("master-address",
                     po::value<std::string>(&system_parameters.master_address),
                     "Network address of the master node when running read-only HA");
  desc.add_options()("master-port",
                     po::value<int>(&system_parameters.master_port),
                     "Port number master node is listening on when running read-only HA");
  desc.add_options()(
      "enable-parallel-dictionary-uploads",
      po::value<bool>(&g_enable_parallel_dictionary_uploads)
          ->default_value(false)
          ->implicit_value(true),
      "Upload query-local dictionary translation maps to multiple GPUs concurrently "
      "at or above jump-buffer-min-h2d-transfer-threshold. Requires the result "
      "reduction pipeline.");
  desc.add_options()(
      "enable-packed-dictionary-uploads",
      po::value<bool>(&g_enable_packed_dictionary_uploads)
          ->default_value(g_enable_packed_dictionary_uploads)
          ->implicit_value(true),
      "Pack eligible cached GPU dictionary translations into signed bytes.");
  desc.add_options()(
      "enable-fast-string-op-translation",
      po::value<bool>(&g_enable_fast_string_op_translation)
          ->default_value(false)
          ->implicit_value(true),
      "Use deduplicated string-operation translation and tight output ID ranges.");
  desc.add_options()(
      "self-translation-cache-bytes",
      po::value<int64_t>()
          ->default_value(g_self_translation_cache_bytes)
          ->notifier([](int64_t bytes) {
            if (bytes < 0) {
              throw po::error("self-translation-cache-bytes must be nonnegative");
            }
            g_self_translation_cache_bytes = static_cast<size_t>(bytes);
          }),
      "Maximum retained host bytes outside the buffer pool for one dictionary "
      "self-translation with fast string-op translation and the result reduction "
      "pipeline. Evicted on dictionary growth, replacement or full cache clear. "
      "Zero disables cross-query reuse.");
  desc.add_options()(
      "enable-query-like-cache",
      po::value<bool>(&g_enable_query_like_cache)
          ->default_value(false)
          ->implicit_value(true),
      "Reuse dictionary LIKE and ILIKE match lists within a query result owner.");
#ifdef __linux__
  desc.add_options()("enable-stringdict-mremap-growth",
                     po::value<bool>(&g_enable_stringdict_mremap_growth)
                         ->default_value(false)
                         ->implicit_value(true),
                     "Grow persistent string dictionary mappings with mremap.");
#endif
  desc.add_options()(
      "stringdict-parallelizm",
      po::value<bool>(&g_enable_stringdict_parallel)
          ->default_value(g_enable_stringdict_parallel)
          ->implicit_value(true),
      "Allow StringDictionary to parallelize loads using multiple threads");
  desc.add_options()("stringdict-parallel-sort",
                     po::value<bool>(&g_enable_stringdict_parallel_sort)
                         ->default_value(g_enable_stringdict_parallel_sort)
                         ->implicit_value(true),
                     "Allow StringDictionary to parallelize sorted-cache construction");
  desc.add_options()(
      "enable-lazy-string-dictionary-hash-recovery",
      po::value<bool>(&g_enable_lazy_string_dictionary_hash_recovery)
          ->default_value(g_enable_lazy_string_dictionary_hash_recovery)
          ->implicit_value(true),
      "Map recovered string dictionaries immediately and defer rebuilding their ID "
      "lookup hashes until an operation requires them. Also enable associated "
      "storage-backed dictionary scan and string-view transformation fast paths.");
  desc.add_options()("log-user-id",
                     po::value<bool>(&Catalog_Namespace::g_log_user_id)
                         ->default_value(Catalog_Namespace::g_log_user_id)
                         ->implicit_value(true),
                     "Log userId integer in place of the userName (when available).");
  desc.add_options()("log-user-origin",
                     po::value<bool>(&log_user_origin)
                         ->default_value(log_user_origin)
                         ->implicit_value(true),
                     "Lookup the origin of inbound connections by IP address/DNS "
                     "name, and print this information as part of stdlog.");
  desc.add_options()("allowed-import-paths",
                     po::value<std::string>(&allowed_import_paths),
                     "List of allowed root paths that can be used in import operations.");
  desc.add_options()("allowed-export-paths",
                     po::value<std::string>(&allowed_export_paths),
                     "List of allowed root paths that can be used in export operations.");
  desc.add_options()("enable-system-tables",
                     po::value<bool>(&g_enable_system_tables)
                         ->default_value(g_enable_system_tables)
                         ->implicit_value(true),
                     "Enable use of system tables.");
  desc.add_options()("enable-table-functions",
                     po::value<bool>(&g_enable_table_functions)
                         ->default_value(g_enable_table_functions)
                         ->implicit_value(true),
                     "Enable system table functions support.");
  desc.add_options()("enable-ml-functions",
                     po::value<bool>(&g_enable_ml_functions)
                         ->default_value(g_enable_ml_functions)
                         ->implicit_value(true),
                     "Enable ML support.");
  desc.add_options()("restrict-ml-model-metadata-to-superusers",
                     po::value<bool>(&g_restrict_ml_model_metadata_to_superusers)
                         ->default_value(g_restrict_ml_model_metadata_to_superusers)
                         ->implicit_value(true),
                     "RESTRICT SHOW MODEL and SHOW MODEL DETAILS to superusers only.");
  desc.add_options()("enable-logs-system-tables",
                     po::value<bool>(&g_enable_logs_system_tables)
                         ->default_value(g_enable_logs_system_tables)
                         ->implicit_value(true),
                     "Enable use of logs system tables.");
  desc.add_options()("enable-logs-system-tables-auto-refresh",
                     po::value<bool>(&g_enable_logs_system_tables_auto_refresh)
                         ->default_value(g_enable_logs_system_tables_auto_refresh)
                         ->implicit_value(true),
                     "Enable automatic refreshes of logs system tables.");
  desc.add_options()("logs-system-tables-refresh-interval",
                     po::value<std::string>(&g_logs_system_tables_refresh_interval)
                         ->default_value(g_logs_system_tables_refresh_interval),
                     "Refresh interval for logs system tables. Interval should have the "
                     "following format: nS, nH, or nD");
  desc.add_options()(
      "logs-system-tables-max-files-count",
      po::value<size_t>(&g_logs_system_tables_max_files_count)
          ->default_value(g_logs_system_tables_max_files_count),
      "Maximum number of log files that will be processed by each logs system table.");
  desc.add_options()(
      "importer-additional-proj-data-path",
      po::value<std::string>(&Geospatial::g_importer_additional_proj_data_path)
          ->default_value(Geospatial::g_importer_additional_proj_data_path),
      "Additional path for helper files for PROJ geospatial transformations. If "
      "provided, must point to a directory containing the contents of a proj-data bundle "
      "downloaded from http://proj.org. See documentation for more details.");
  desc.add_options()(
      "disable-cpu-mem-pool-for-import-buffers",
      po::value<bool>(&g_disable_cpu_mem_pool_import_buffers)
          ->default_value(g_disable_cpu_mem_pool_import_buffers)
          ->implicit_value(true),
      "Use the CPU memory buffer pool (whose capacity is determined by the "
      "cpu-buffer-mem-bytes configuration parameter) for import buffer allocations. "
      "When this configuration parameter is set to true, import "
      "buffer allocations will use heap memory outside the cpu-buffer-mem-bytes based "
      "memory buffer pool.");
  desc.add_options()("enable-column-level-security",
                     po::value<bool>(&g_enable_column_level_security)
                         ->default_value(g_enable_column_level_security)
                         ->implicit_value(true),
                     "Enable column-level security, column-level privileges granted and "
                     "revoked will be respected. Use of views in a query automatically "
                     "disables column-level security for that query.");
  desc.add_options()(
      "export-timestamps-in-iso-format",
      po::value<bool>(&g_export_timestamps_in_iso_format)
          ->default_value(g_export_timestamps_in_iso_format)
          ->implicit_value(true),
      "Export timestamp query (COPY TO) projections in the ISO 8601 format.");
  desc.add(log_options_.get_options());
}

void CommandLineOptions::fillDeveloperOptions() {
  po::options_description& desc = developer_desc_;

  desc.add_options()("dev-options", "Print internal developer options.");
#ifdef HAVE_RENDERING
  desc.add_options()(
      "render-compositor-use-last-gpu",
      po::value<bool>(&render_compositor_use_last_gpu)
          ->default_value(render_compositor_use_last_gpu)
          ->implicit_value(true),
      "Enables/disables using the highest deviceID for render compositing. This can "
      "reduce memory pressure on device 0.");
  desc.add_options()(
      "renderer-prefer-igpu",
      po::value<bool>(&renderer_prefer_igpu)->default_value(false)->implicit_value(true),
      "Renderer use Intel integrated gpu, if available");
  desc.add_options()("renderer-vulkan-timeout",
                     po::value<unsigned>(&renderer_vulkan_timeout_ms)
                         ->default_value(renderer_vulkan_timeout_ms)
                         ->implicit_value(renderer_vulkan_timeout_ms),
                     "Vulkan command timeout, in milliseconds");
  desc.add_options()(
      "renderer-use-parallel-executors",
      po::value<bool>(&renderer_use_parallel_executors)
          ->default_value(renderer_use_parallel_executors)
          ->implicit_value(renderer_use_parallel_executors),
      "Use non-blocking / parallel executors when executing render queries");
  desc.add_options()("renderer-enable-slab-allocation",
                     po::value<bool>(&renderer_enable_slab_allocation)
                         ->default_value(renderer_enable_slab_allocation)
                         ->implicit_value(renderer_enable_slab_allocation),
                     "Allocate large renderer buffers from slabs (default on)");
#endif  //  HAVE_RENDERING
  desc.add_options()(
      "enable-calcite-view-optimize",
      po::value<bool>(&system_parameters.enable_calcite_view_optimize)
          ->default_value(system_parameters.enable_calcite_view_optimize)
          ->implicit_value(true),
      "Enable additional calcite (query plan) optimizations when a view is part of the "
      "query.");
  desc.add_options()(
      "enable-experimental-query-rewrites",
      po::value<bool>(&system_parameters.enable_experimental_query_rewrites)
          ->default_value(system_parameters.enable_experimental_query_rewrites)
          ->implicit_value(true),
      "Enable experimental Calcite join and aggregate rewrites.");
  desc.add_options()(
      "trust-unenforced-table-constraints",
      po::value<bool>(&system_parameters.trust_unenforced_table_constraints)
          ->default_value(system_parameters.trust_unenforced_table_constraints)
          ->implicit_value(true),
      "Allow the Calcite and native optimizers to use unenforced PRIMARY KEY, UNIQUE, "
      "and "
      "FOREIGN KEY constraints as optimizer proofs. Requires "
      "--enable-experimental-query-rewrites. Only enable this when existing "
      "and future table data satisfies every declared constraint.");
  desc.add_options()("enable-columnar-output",
                     po::value<bool>(&g_enable_columnar_output)
                         ->default_value(g_enable_columnar_output)
                         ->implicit_value(true),
                     "Enable columnar output for intermediate/final query steps.");
  desc.add_options()("enable-left-join-filter-hoisting",
                     po::value<bool>(&g_enable_left_join_filter_hoisting)
                         ->default_value(g_enable_left_join_filter_hoisting)
                         ->implicit_value(true),
                     "Enable hoisting left hand side filters through left joins.");
  desc.add_options()("optimize-row-init",
                     po::value<bool>(&g_optimize_row_initialization)
                         ->default_value(g_optimize_row_initialization)
                         ->implicit_value(true),
                     "Optimize row initialization.");
  desc.add_options()("enable-legacy-syntax",
                     po::value<bool>(&enable_legacy_syntax)
                         ->default_value(enable_legacy_syntax)
                         ->implicit_value(true),
                     "Enable legacy syntax.");
  desc.add_options()(
      "enable-multifrag",
      po::value<bool>(&allow_multifrag)
          ->default_value(allow_multifrag)
          ->implicit_value(true),
      "Enable execution over multiple fragments in a single round-trip to GPU.");
  desc.add_options()("enable-lazy-fetch",
                     po::value<bool>(&g_enable_lazy_fetch)
                         ->default_value(g_enable_lazy_fetch)
                         ->implicit_value(true),
                     "Enable lazy fetch columns in query results.");
  desc.add_options()(
      "enable-deferred-lazy-fetch",
      po::value<bool>(&g_enable_deferred_lazy_fetch)
          ->default_value(g_enable_deferred_lazy_fetch)
          ->implicit_value(true),
      "Load fixed-width lazy table columns only when a ResultSet consumer requests "
      "them.");
  desc.add_options()("enable-gpu-input-cpu-prefetch",
                     po::value<bool>(&g_enable_gpu_input_cpu_prefetch)
                         ->default_value(g_enable_gpu_input_cpu_prefetch)
                         ->implicit_value(true),
                     "Prefetch CPU input chunks before GPU query input materialization.");
  desc.add_options()(
      "enable-gpu-input-prefetch",
      po::value<bool>(&g_enable_gpu_input_prefetch)
          ->default_value(g_enable_gpu_input_prefetch)
          ->implicit_value(true),
      "Prefetch table input chunks directly into the target GPU before query input "
      "materialization.");
  desc.add_options()(
      "enable-gpu-input-batched-prefetch",
      po::value<bool>(&g_enable_gpu_input_batched_prefetch)
          ->default_value(g_enable_gpu_input_batched_prefetch)
          ->implicit_value(true),
      "Fetch GPU input prefetch chunks as one compressed native-storage batch per "
      "query fetch task.");
  desc.add_options()(
      "gpu-input-prefetch-workers",
      po::value<size_t>(&g_gpu_input_prefetch_workers)
          ->default_value(g_gpu_input_prefetch_workers),
      "Maximum number of GPU input prefetch workers per query fetch task.");
  desc.add_options()("enable-shared-mem-group-by",
                     po::value<bool>(&g_enable_smem_group_by)
                         ->default_value(g_enable_smem_group_by)
                         ->implicit_value(true),
                     "Enable using GPU shared memory for some GROUP BY queries.");
  desc.add_options()(
      "enable-keyed-shared-mem-group-by",
      po::value<bool>(&g_enable_smem_keyed_group_by)
          ->default_value(g_enable_smem_keyed_group_by)
          ->implicit_value(true),
      "Allow explicit keys in eligible GPU shared-memory perfect hash GROUP BY queries.");
  desc.add_options()(
      "use-cpu-mem-pool-for-output-buffers",
      po::value<bool>(&g_use_cpu_mem_pool_for_output_buffers)
          ->default_value(g_use_cpu_mem_pool_for_output_buffers)
          ->implicit_value(true),
      "Use the CPU memory buffer pool (whose capacity is determined by the "
      "cpu-buffer-mem-bytes configuration parameter) for output buffer allocations. "
      "When this configuration parameter is set to false, output (e.g. result set) "
      "buffer allocations will use heap memory outside the cpu-buffer-mem-bytes based "
      "memory buffer pool.");
  desc.add_options()("enable-data-mgr-global-lock",
                     po::value<bool>(&g_enable_data_mgr_global_lock)
                         ->default_value(g_enable_data_mgr_global_lock)
                         ->implicit_value(true),
                     "Enable use of a global lock when accessing or updating table data");
  desc.add_options()(
      "enable-native-storage-compression",
      po::value<bool>(&File_Namespace::g_enable_native_storage_compression)
          ->default_value(File_Namespace::g_enable_native_storage_compression)
          ->implicit_value(true),
      "Allow STORAGE_COMPRESSION opt-in on persistent unsharded native tables and "
      "explicit payload rewrites (including NONE/CURRENT). Tables default to NONE. "
      "When off, existing compressed chunks remain readable, but ordinary writes to "
      "tables with a non-NONE policy are rejected.");
  desc.add_options()(
      "native-storage-compression-codec",
      po::value<std::string>(&File_Namespace::g_native_storage_compression_codec)
          ->default_value(File_Namespace::g_native_storage_compression_codec),
      "Codec selected by STORAGE_COMPRESSION='TRUE' at CREATE or ALTER time; "
      "not a default for tables without an opt-in. Choices: none, snappy, lz4, "
      "bitcomp-sparse (bitcomp), bitcomp-default, adaptive (auto), gdeflate. "
      "Optional codecs require matching build support. GDeflate writes require "
      "SIDECAR_ONLY metadata and zero rollback epochs. Convert GDeflate chunks "
      "before enabling rollback retention.");
  desc.add_options()(
      "native-storage-compression-frame-size",
      po::value<size_t>(&File_Namespace::g_native_storage_compression_frame_size)
          ->default_value(File_Namespace::g_native_storage_compression_frame_size),
      "Requested uncompressed frame size in bytes for native compression writes "
      "(default 64 KiB). Does not select a table policy.");
  desc.add_options()(
      "native-storage-compression-gdeflate-level",
      po::value<int>(&File_Namespace::g_native_storage_compression_gdeflate_level)
          ->default_value(File_Namespace::g_native_storage_compression_gdeflate_level),
      "CPU compression level for newly written native GDeflate frames, from 0 through "
      "12. Level 1 favors write throughput while retaining most of the measured ratio "
      "benefit.");
  desc.add_options()(
      "enable-file-mgr-manifests",
      po::value<bool>(&File_Namespace::g_enable_file_mgr_manifests)
          ->default_value(File_Namespace::g_enable_file_mgr_manifests)
          ->implicit_value(true),
      "Allow advisory manifests for SIDECAR_CACHE tables and the optional page-header "
      "index for converted SIDECAR_ONLY tables. "
      "Disabling the cache does not disable reads of required sidecar metadata.");
  desc.add_options()(
      "enable-file-buffer-metadata-sidecar-only",
      po::value<bool>(&File_Namespace::g_enable_file_buffer_metadata_sidecar_only)
          ->default_value(File_Namespace::g_enable_file_buffer_metadata_sidecar_only)
          ->implicit_value(true),
      "Allow STORAGE_METADATA='SIDECAR_ONLY' on opted-in zero-retention tables. "
      "Use OPTIMIZE with STORAGE_METADATA='CURRENT' to convert existing chunks. "
      "Disabling the switch does not make existing sidecar-only chunks unreadable.");
  desc.add_options()(
      "enable-gpu-input-cpu-buffer-bypass",
      po::value<bool>(&g_enable_gpu_input_cpu_buffer_bypass)
          ->default_value(g_enable_gpu_input_cpu_buffer_bypass)
          ->implicit_value(true),
      "For native table GPU input fetches, bypass permanent CPU buffer pool residency "
      "on CPU cache misses and stream through bounded host staging buffers.");
  desc.add_options()(
      "enable-gpu-aggregate-payload-host-mapping",
      po::value<bool>(&g_enable_gpu_aggregate_payload_host_mapping)
          ->default_value(g_enable_gpu_aggregate_payload_host_mapping)
          ->implicit_value(true),
      "Experimentally keep fixed-width aggregate-only table payload columns in CPU "
      "memory and map them for GPU reads in selective single-table aggregates.");
  desc.add_options()(
      "enable-gpu-selected-dense-aggregate-payload-fetch",
      po::value<bool>(&g_enable_gpu_selected_dense_aggregate_payload_fetch)
          ->default_value(g_enable_gpu_selected_dense_aggregate_payload_fetch)
          ->implicit_value(true),
      "Experimentally fetch fixed-width aggregate-only table payload columns as dense "
      "selected vectors for selective single-table aggregates.");
  desc.add_options()(
      "gpu-input-cpu-buffer-bypass-staging-buffer-bytes",
      po::value<size_t>(&g_gpu_input_cpu_buffer_bypass_staging_buffer_bytes)
          ->default_value(g_gpu_input_cpu_buffer_bypass_staging_buffer_bytes),
      "Host staging buffer size per chunk fetch for "
      "enable-gpu-input-cpu-buffer-bypass. 0 disables the bypass.");
  desc.add_options()(
      "gpu-input-cpu-buffer-bypass-reader-threads",
      po::value<size_t>(&g_gpu_input_cpu_buffer_bypass_reader_threads)
          ->default_value(g_gpu_input_cpu_buffer_bypass_reader_threads),
      "Maximum native file reader threads per staged GPU input fetch when "
      "enable-gpu-input-cpu-buffer-bypass is active. The default avoids nested "
      "reader fanout because GPU input materialization is already parallel across "
      "devices and columns.");
  desc.add_options()(
      "gpu-input-compressed-batch-max-bytes",
      po::value<size_t>(&g_gpu_input_compressed_batch_max_bytes)
          ->default_value(g_gpu_input_compressed_batch_max_bytes),
      "Maximum compressed payload bytes submitted in one nvCOMP GPU input batch. "
      "Larger requests are split at chunk boundaries, and allocation failures are "
      "retried with smaller batches. 0 disables the configured payload limit.");
  desc.add_options()(
      "enable-gpu-input-compressed-pipeline",
      po::value<bool>(&g_enable_gpu_input_compressed_pipeline)
          ->default_value(g_enable_gpu_input_compressed_pipeline)
          ->implicit_value(true),
      "Overlap one compressed native-table H2D payload transfer with nvCOMP decoding "
      "of the preceding payload. The configured compressed batch byte limit is split "
      "across two bounded GPU workspaces.");
  desc.add_options()(
      "enable-gpu-input-compressed-peer-exchange",
      po::value<bool>(&g_enable_gpu_input_compressed_peer_exchange)
          ->default_value(g_enable_gpu_input_compressed_peer_exchange)
          ->implicit_value(true),
      "Allow concurrent GPU consumers of the same compressed native-table chunk to "
      "share one storage read. The compressed payload is copied directly between "
      "peer-accessible GPUs and decoded into each GPU's normal input buffer.");
  desc.add_options()(
      "gpu-input-cpu-buffer-bypass-mode",
      po::value<std::string>(&g_gpu_input_cpu_buffer_bypass_mode)
          ->default_value(g_gpu_input_cpu_buffer_bypass_mode),
      "Native GPU input CPU-buffer bypass mode. 'staged' streams file reads through "
      "bounded pinned host staging buffers. 'mmap' experimentally maps native table "
      "files and copies page-cache-backed page payloads directly into GPU input "
      "buffers.");
  desc.add_options()(
      "jump-buffer-size",
      po::value<size_t>(&g_jump_buffer_size)->default_value(g_jump_buffer_size),
      "Size of pinned jump buffer per GPU (used to accelerate data transfers to and "
      "from GPU) in bytes. 0 means no jump buffer.");
  desc.add_options()(
      "jump-buffer-parallel-copy-threads",
      po::value<size_t>(&g_jump_buffer_parallel_copy_threads)
          ->default_value(g_jump_buffer_parallel_copy_threads),
      "Number of threads to parallelize copy to and from pinned jump buffers per GPU.");
  desc.add_options()(
      "jump-buffer-slots-per-device",
      po::value<size_t>(&g_jump_buffer_slots_per_device)
          ->default_value(g_jump_buffer_slots_per_device),
      "Number of concurrent pinned jump-buffer transfers allowed per GPU. Each slot "
      "allocates jump-buffer-size bytes of pinned host memory per GPU.");
  desc.add_options()(
      "enable-numa-local-jump-buffers",
      po::value<bool>(&g_enable_numa_local_jump_buffers)
          ->default_value(g_enable_numa_local_jump_buffers)
          ->implicit_value(true),
      "Prefer the GPU-local host NUMA node when allocating pinned jump buffers.");
  desc.add_options()(
      "enable-lazy-jump-buffer-allocation",
      po::value<bool>(&g_enable_lazy_jump_buffer_allocation)
          ->default_value(g_enable_lazy_jump_buffer_allocation),
      "Allocate pinned jump-buffer slots on first use instead of during server startup.");
  desc.add_options()(
      "enable-background-jump-buffer-allocation",
      po::value<bool>(&g_enable_background_jump_buffer_allocation)
          ->default_value(g_enable_background_jump_buffer_allocation),
      "Warm lazy pinned jump-buffer slots in background threads after server startup. "
      "Only active when enable-lazy-jump-buffer-allocation is true.");
  desc.add_options()("jump-buffer-min-h2d-transfer-threshold",
                     po::value<size_t>(&g_jump_buffer_min_h2d_transfer_threshold)
                         ->default_value(g_jump_buffer_min_h2d_transfer_threshold),
                     "Minimum host-to-device transfer size in bytes above which jump "
                     "buffers will be used for data transfer.");
  desc.add_options()("jump-buffer-min-d2h-transfer-threshold",
                     po::value<size_t>(&g_jump_buffer_min_d2h_transfer_threshold)
                         ->default_value(g_jump_buffer_min_d2h_transfer_threshold),
                     "Minimum device-to-host transfer size in bytes above which jump "
                     "buffers will be used for data transfer.");
  desc.add_options()(
      "peer-copy-mode",
      po::value<std::string>(&g_peer_copy_mode_name)
          ->default_value(g_peer_copy_mode_name),
      "Cross-GPU device-to-device copy transport. 'legacy' uses the original CUDA "
      "peer copy and waits when a stream is supplied. 'direct' uses CUDA peer copies "
      "directly when peer access is available, 'staged' uses per-GPU-pair peer-copy "
      "staging buffers, and 'host' forces host-staged fallback.");
  desc.add_options()(
      "peer-copy-staging-buffer-size",
      po::value<size_t>(&g_peer_copy_staging_buffer_size)
          ->default_value(g_peer_copy_staging_buffer_size),
      "Maximum per-GPU-pair peer-copy staging buffer size in bytes. Only used when "
      "peer-copy-mode=staged. Cross-GPU device-to-device copies are chunked at "
      "this size; 0 falls back to host-staged copies.");
  desc.add_options()(
      "enable-temporary-resultset-peer-access",
      po::value<bool>(&g_enable_temporary_resultset_peer_access)
          ->default_value(g_enable_temporary_resultset_peer_access)
          ->implicit_value(true),
      "Allow GPU kernels to read peer-resident temporary ResultSet fragments "
      "directly when CUDA peer access is available, avoiding eager replication "
      "of large temporary join columns to every GPU.");
  desc.add_options()(
      "enable-temporary-resultset-payload-peer-access",
      po::value<bool>(&g_enable_temporary_resultset_payload_peer_access)
          ->default_value(g_enable_temporary_resultset_payload_peer_access)
          ->implicit_value(true),
      "Allow GPU kernels to read peer-resident segmented temporary ResultSet payload "
      "columns directly when CUDA peer access is available, while leaving join-key "
      "hash-table builds on the peer-copy path.");
  desc.add_options()("num-executors",
                     po::value<int>(&system_parameters.num_executors)
                         ->default_value(system_parameters.num_executors),
                     "Number of executors to run in parallel.");
  desc.add_options()(
      "ratio-num-hash-entry-to-num-tuple-switch-to-baseline",
      po::value<size_t>(&g_ratio_num_hash_entry_to_num_tuple_switch_to_baseline)
          ->default_value(g_ratio_num_hash_entry_to_num_tuple_switch_to_baseline)
          ->implicit_value(100),
      "Control a threshold to switch perfect hash join to baseline hash join by "
      "comparing a hash entry range of the join column to the input table cardinality."
      "This condition checks the following: HASH_ENTRY_RANGE / |INPUT_TABLE| < "
      "{THIS_THRESHOLD}"
      "We switch hash table layout when this condition and the condition related to "
      "\'num-tuple-threshold-switch-to-baseline\' are satisfied together.");
  desc.add_options()(
      "gpu-shared-mem-threshold",
      po::value<size_t>(&g_gpu_smem_threshold)->default_value(g_gpu_smem_threshold),
      "GPU shared memory threshold (in bytes). If query requires larger buffers than "
      "this threshold, we disable those optimizations. 0 (default) means no static cap.");
  desc.add_options()(
      "enable-shared-mem-grouped-non-count-agg",
      po::value<bool>(&g_enable_smem_grouped_non_count_agg)
          ->default_value(g_enable_smem_grouped_non_count_agg)
          ->implicit_value(true),
      "Enable using GPU shared memory for grouped non-count aggregate queries.");
  desc.add_options()("enable-shared-mem-non-grouped-agg",
                     po::value<bool>(&g_enable_smem_non_grouped_agg)
                         ->default_value(g_enable_smem_non_grouped_agg)
                         ->implicit_value(true),
                     "Enable using GPU shared memory for non-grouped aggregate queries.");
  desc.add_options()("enable-direct-columnarization",
                     po::value<bool>(&g_enable_direct_columnarization)
                         ->default_value(g_enable_direct_columnarization)
                         ->implicit_value(true),
                     "Enables/disables a more optimized columnarization method "
                     "for intermediate steps in multi-step queries.");
  desc.add_options()(
      "offset-device-by-table-id",
      po::value<bool>(&g_use_table_device_offset)
          ->default_value(g_use_table_device_offset)
          ->implicit_value(true),
      "Enables/disables offseting the chosen device ID by the table ID for a given "
      "fragment. This improves balance of fragments across GPUs.");
  desc.add_options()("enable-window-functions",
                     po::value<bool>(&g_enable_window_functions)
                         ->default_value(g_enable_window_functions)
                         ->implicit_value(true),
                     "Enable window function support.");
  desc.add_options()("enable-parallel-window-partition-compute",
                     po::value<bool>(&g_enable_parallel_window_partition_compute)
                         ->default_value(g_enable_parallel_window_partition_compute)
                         ->implicit_value(true),
                     "Enable parallel window function partition computation.");
  desc.add_options()("enable-parallel-window-partition-sort",
                     po::value<bool>(&g_enable_parallel_window_partition_sort)
                         ->default_value(g_enable_parallel_window_partition_sort)
                         ->implicit_value(true),
                     "Enable parallel window function partition sorting.");
  desc.add_options()(
      "window-function-frame-aggregation-tree-fanout",
      po::value<size_t>(&g_window_function_aggregation_tree_fanout)->default_value(8),
      "A tree fanout for aggregation tree used to compute aggregation over "
      "window frame");
  desc.add_options()("enable-dev-table-functions",
                     po::value<bool>(&g_enable_dev_table_functions)
                         ->default_value(g_enable_dev_table_functions)
                         ->implicit_value(true),
                     "Enable dev (test or alpha) table functions. Also "
                     "requires --enable-table-functions to be turned on");

  desc.add_options()("enable-rf-prop-table-functions",
                     po::value<bool>(&g_enable_rf_prop_table_functions)
                         ->default_value(g_enable_rf_prop_table_functions)
                         ->implicit_value(true),
                     "Enable RF Propagation table functions. Also "
                     "requires --enable-table-functions to be turned on.");

  desc.add_options()("enable-geo-ops-on-uncompressed-coords",
                     po::value<bool>(&g_enable_geo_ops_on_uncompressed_coords)
                         ->default_value(g_enable_geo_ops_on_uncompressed_coords)
                         ->implicit_value(true),
                     "Enable faster geo operations on uncompressed coords");
  desc.add_options()(
      "jit-debug-ir",
      po::value<bool>(&jit_debug)->default_value(jit_debug)->implicit_value(true),
      "Enable runtime debugger support for the JIT. Note that this flag is "
      "incompatible "
      "with the `ENABLE_JIT_DEBUG` build flag. The generated code can be found at "
      "`/tmp/mapdquery`.");
  desc.add_options()(
      "intel-jit-profile",
      po::value<bool>(&intel_jit_profile)
          ->default_value(intel_jit_profile)
          ->implicit_value(true),
      "Enable runtime support for the JIT code profiling using Intel VTune.");
  desc.add_options()(
      "enable-cpu-sub-tasks",
      po::value<bool>(&g_enable_cpu_sub_tasks)
          ->default_value(g_enable_cpu_sub_tasks)
          ->implicit_value(true),
      "Enable parallel processing of a single data fragment on CPU. This can improve CPU "
      "load balance and decrease reduction overhead.");
  desc.add_options()(
      "enable-result-reduction-pipeline",
      po::value<bool>(&g_enable_result_reduction_pipeline)
          ->default_value(g_enable_result_reduction_pipeline)
          ->implicit_value(true),
      "Enable experimental device-resident intermediate results, aggregate result "
      "reuse, and asynchronous GPU result reduction. Unsupported shapes use the "
      "existing materialization and reduction paths.");
  desc.add_options()(
      "enable-partitioned-baseline-gpu-reduction",
      po::value<bool>(&g_enable_partitioned_baseline_gpu_reduction)
          ->default_value(g_enable_partitioned_baseline_gpu_reduction)
          ->implicit_value(true),
      "Enable experimental partitioned GPU reduction for baseline hash result sets.");
  desc.add_options()(
      "cpu-sub-task-size",
      po::value<size_t>(&g_cpu_sub_task_size)->default_value(g_cpu_sub_task_size),
      "Set CPU sub-task size in rows.");
  desc.add_options()(
      "cpu-threads",
      po::value<unsigned>(&g_cpu_threads_override)->default_value(g_cpu_threads_override),
      "Set max CPU concurrent threads. Values <= 0 will use default of 2X the number of "
      "hardware threads.");
  desc.add_options()(
      "skip-intermediate-count",
      po::value<bool>(&g_skip_intermediate_count)
          ->default_value(g_skip_intermediate_count)
          ->implicit_value(true),
      "Skip pre-flight counts for intermediate projections with no filters.");
  desc.add_options()("strip-join-covered-quals",
                     po::value<bool>(&g_strip_join_covered_quals)
                         ->default_value(g_strip_join_covered_quals)
                         ->implicit_value(true),
                     "Remove quals from the filtered count if they are covered by a "
                     "join condition (currently only ST_Contains).");

  desc.add_options()("min-cpu-slab-size",
                     po::value<size_t>(&system_parameters.min_cpu_slab_size)
                         ->default_value(system_parameters.min_cpu_slab_size),
                     "Min slab size (size of memory allocations) for CPU buffer pool.");
  desc.add_options()(
      "max-cpu-slab-size",
      po::value<size_t>(&system_parameters.max_cpu_slab_size)
          ->default_value(system_parameters.max_cpu_slab_size),
      "Max CPU buffer pool slab size (size of memory allocations). Note if "
      "there is not enough free memory to accomodate the target slab size, smaller "
      "slabs will be allocated, down to the minimum size specified by "
      "min-cpu-slab-size.");
  desc.add_options()("default-cpu-slab-size",
                     po::value<size_t>(&system_parameters.default_cpu_slab_size)
                         ->default_value(system_parameters.default_cpu_slab_size),
                     "Default CPU buffer pool slab size (size of memory allocations). "
                     "Note that allocations above this size are allowed up to the size "
                     "specified by max-cpu-slab-size.");

  desc.add_options()("min-gpu-slab-size",
                     po::value<size_t>(&system_parameters.min_gpu_slab_size)
                         ->default_value(system_parameters.min_gpu_slab_size),
                     "Min slab size (size of memory allocations) for GPU buffer pools.");
  desc.add_options()(
      "max-gpu-slab-size",
      po::value<size_t>(&system_parameters.max_gpu_slab_size)
          ->default_value(system_parameters.max_gpu_slab_size),
      "Max GPU buffer pool slab size (size of memory allocations). Note if "
      "there is not enough free memory to accomodate the target slab size, smaller "
      "slabs will be allocated, down to the minimum size speified by "
      "min-gpu-slab-size.");
  desc.add_options()("default-gpu-slab-size",
                     po::value<size_t>(&system_parameters.default_gpu_slab_size)
                         ->default_value(system_parameters.default_gpu_slab_size),
                     "Default GPU buffer pool slab size (size of memory allocations). "
                     "Note that allocations above this size are allowed up to the size "
                     "specified by max-gpu-slab-size.");

  desc.add_options()(
      "max-output-projection-allocation-bytes",
      po::value<size_t>(&g_max_memory_allocation_size)
          ->default_value(g_max_memory_allocation_size),
      "Maximum allocation size for a fixed output buffer allocation for projection "
      "queries with no pre-flight count. Default is the maximum slab size (sizes "
      "greater "
      "than the maximum slab size have no affect). Requires bump allocator.");
  desc.add_options()(
      "min-output-projection-allocation-bytes",
      po::value<size_t>(&g_min_memory_allocation_size)
          ->default_value(g_min_memory_allocation_size),
      "Minimum allocation size for a fixed output buffer allocation for projection "
      "queries with no pre-flight count. If an allocation of this size cannot be "
      "obtained, the query will be retried with different execution parameters and/or "
      "on "
      "CPU (if allow-cpu-retry is enabled). Requires bump allocator.");
  desc.add_options()("enable-bump-allocator",
                     po::value<bool>(&g_enable_bump_allocator)
                         ->default_value(g_enable_bump_allocator)
                         ->implicit_value(true),
                     "Enable the bump allocator for projection queries on "
                     "GPU. The bump allocator will "
                     "allocate a fixed size buffer for each query, track the "
                     "number of rows passing the "
                     "kernel during query execution, and copy back only the "
                     "rows that passed the kernel "
                     "to CPU after execution. When disabled, pre-flight "
                     "count queries are used to size "
                     "the output buffer for projection queries.");
  desc.add_options()(
      "code-cache-eviction-percent",
      po::value<float>(&g_fraction_code_cache_to_evict)
          ->default_value(g_fraction_code_cache_to_evict),
      "Percentage of the GPU code cache to evict if an out of memory error is "
      "encountered while attempting to place generated code on the GPU.");

  desc.add_options()("ssl-cert",
                     po::value<std::string>(&system_parameters.ssl_cert_file)
                         ->default_value(std::string("")),
                     "SSL Validated public certficate.");

  desc.add_options()(
      "gpu-code-cache-max-size-in-bytes",
      po::value<size_t>(&g_gpu_code_cache_max_size_in_bytes)
          ->default_value(g_gpu_code_cache_max_size_in_bytes),
      "The maximum size of cached compiled codes for the gpu code cache in bytes.");
  desc.add_options()(
      "gpu-cubin-cache-path",
      po::value<std::string>(&g_gpu_cubin_cache_path)
          ->default_value(g_gpu_cubin_cache_path),
      "Directory for the optional persistent GPU cubin cache. Empty disables it.");
  desc.add_options()(
      "gpu-cubin-cache-max-size-in-bytes",
      po::value<size_t>(&g_gpu_cubin_cache_max_size_in_bytes)
          ->default_value(g_gpu_cubin_cache_max_size_in_bytes),
      "Maximum on-disk size of the optional persistent GPU cubin cache in bytes. "
      "Set to 0 to disable pruning.");
  desc.add_options()(
      "cuda-jit-max-parallel-threads",
      po::value<unsigned int>(&g_cuda_jit_max_parallel_threads)
          ->default_value(g_cuda_jit_max_parallel_threads),
      "Maximum CUDA JIT split-compilation thread count. 0 uses all available CPUs; "
      "1 disables split compilation. Requires CUDA 13 or newer.");

  desc.add_options()("ssl-private-key",
                     po::value<std::string>(&system_parameters.ssl_key_file)
                         ->default_value(std::string("")),
                     "SSL private key file.");
  // Note ssl_trust_store is passed through to Calcite via system_parameters
  // todo(jack): add ensure ssl-trust-store exists if cert and private key in use
  desc.add_options()("ssl-trust-store",
                     po::value<std::string>(&system_parameters.ssl_trust_store)
                         ->default_value(std::string("")),
                     "SSL public CA certifcates (java trust store) to validate "
                     "TLS connections (passed through to the Calcite server).");

  desc.add_options()(
      "ssl-trust-password",
      po::value<std::string>(&system_parameters.ssl_trust_password)
          ->default_value(std::string("")),
      "SSL password for java trust store provided via --ssl-trust-store parameter.");

  desc.add_options()(
      "ssl-trust-ca",
      po::value<std::string>(&system_parameters.ssl_trust_ca_file)
          ->default_value(std::string("")),
      "SSL public CA certificates to validate TLS connection(as a client).");

  desc.add_options()("ssl-keystore",
                     po::value<std::string>(&system_parameters.ssl_keystore)
                         ->default_value(std::string("")),
                     "SSL server credentials as a java key store (passed "
                     "through to the Calcite server).");

  desc.add_options()("ssl-keystore-password",
                     po::value<std::string>(&system_parameters.ssl_keystore_password)
                         ->default_value(std::string("")),
                     "SSL password for java keystore, provide by via --ssl-keystore.");

  desc.add_options()(
      "udf",
      po::value<std::string>(&udf_file_name),
      "Load user defined extension functions from this file at startup. The file is "
      "expected to be a C/C++ file with extension .cpp.");

  desc.add_options()("udf-compiler-path",
                     po::value<std::string>(&udf_compiler_path),
                     "Provide absolute path to clang++ used in udf compilation.");

  desc.add_options()("udf-compiler-options",
                     po::value<std::vector<std::string>>(&udf_compiler_options),
                     "Specify compiler options to tailor udf compilation.");

#ifdef ENABLE_GEOS
  desc.add_options()("libgeos-so-filename",
                     po::value<std::string>(&libgeos_so_filename),
                     "Specify libgeos shared object filename to be used for "
                     "libgeos-backed geo operations.");
#endif
  desc.add_options()("enable-gpu-dynamic-smem",
                     po::value<bool>(&g_enable_gpu_dynamic_smem)
                         ->default_value(g_enable_gpu_dynamic_smem),
                     "Enable GPU dynamic shared memory (available on Nvidia GPU "
                     "starting from Pascal architecture)");
  desc.add_options()(
      "large-ndv-threshold",
      po::value<int64_t>(&g_large_ndv_threshold)->default_value(g_large_ndv_threshold));
  desc.add_options()(
      "large-ndv-multiplier",
      po::value<size_t>(&g_large_ndv_multiplier)->default_value(g_large_ndv_multiplier));
  desc.add_options()("approx_quantile_buffer",
                     po::value<size_t>(&g_approx_quantile_buffer)
                         ->default_value(g_approx_quantile_buffer));
  desc.add_options()("approx_quantile_centroids",
                     po::value<size_t>(&g_approx_quantile_centroids)
                         ->default_value(g_approx_quantile_centroids));
  desc.add_options()(
      "bitmap-memory-limit",
      po::value<int64_t>(&g_bitmap_memory_limit)->default_value(g_bitmap_memory_limit),
      "Limit for count distinct bitmap memory use. The limit is computed by taking the "
      "size of the group by buffer (entry count in Query Memory Descriptor) and "
      "multiplying it by the number of count distinct expression and the size of bitmap "
      "required for each. For approx_count_distinct this is typically 8192 bytes.");
  desc.add_options()(
      "enable-filter-function",
      po::value<bool>(&g_enable_filter_function)
          ->default_value(g_enable_filter_function)
          ->implicit_value(true),
      "Enable the filter function protection feature for the SQL JIT compiler. "
      "Normally should be on but techs might want to disable for troubleshooting.");
  desc.add_options()(
      "enable-idp-temporary-users",
      po::value<bool>(&g_enable_idp_temporary_users)
          ->default_value(g_enable_idp_temporary_users)
          ->implicit_value(true),
      "Enable temporary users for SAML and LDAP logins on read-only servers. "
      "Normally should be on but techs might want to disable for troubleshooting.");
  desc.add_options()("enable-foreign-table-scheduled-refresh",
                     po::value<bool>(&g_enable_foreign_table_scheduled_refresh)
                         ->default_value(g_enable_foreign_table_scheduled_refresh)
                         ->implicit_value(true),
                     "Enable scheduled foreign table refresh.");
  desc.add_options()(
      "enable-seconds-refresh-interval",
      po::value<bool>(&g_enable_seconds_refresh)
          ->default_value(g_enable_seconds_refresh)
          ->implicit_value(true),
      "Enable foreign table seconds refresh interval for testing purposes.");
  desc.add_options()("enable-auto-metadata-update",
                     po::value<bool>(&g_enable_auto_metadata_update)
                         ->default_value(g_enable_auto_metadata_update)
                         ->implicit_value(true),
                     "Enable automatic metadata update.");
  desc.add_options()(
      "parallel-top-min",
      po::value<size_t>(&g_parallel_top_min)->default_value(g_parallel_top_min),
      "For ResultSets requiring a heap sort, the number of rows necessary to trigger "
      "parallelTop() to sort.");
  desc.add_options()(
      "parallel-top-max",
      po::value<size_t>(&g_parallel_top_max)->default_value(g_parallel_top_max),
      "For ResultSets requiring a heap sort, the maximum number of rows allowed by "
      "watchdog.");
  desc.add_options()("watchdog-baseline-sort-max",
                     po::value<size_t>(&g_watchdog_baseline_sort_max)
                         ->default_value(g_watchdog_baseline_sort_max),
                     "For ResultSets requiring a CPU baseline sort, the maximum number "
                     "of rows allowed by watchdog.");
  desc.add_options()(
      "streaming-top-n-max",
      po::value<size_t>(&g_streaming_topn_max)->default_value(g_streaming_topn_max),
      "The maximum number of rows allowing streaming top-N sorting.");
  desc.add_options()("vacuum-min-selectivity",
                     po::value<float>(&g_vacuum_min_selectivity)
                         ->default_value(g_vacuum_min_selectivity),
                     "Minimum selectivity for automatic vacuuming. "
                     "This specifies the percentage (with a value of 0 "
                     "implying 0% and a value of 1 implying 100%) of "
                     "deleted rows in a fragment at which to perform "
                     "automatic vacuuming. A number greater than 1 can "
                     "be used to disable automatic vacuuming.");
  desc.add_options()("enable-automatic-ir-metadata",
                     po::value<bool>(&g_enable_automatic_ir_metadata)
                         ->default_value(g_enable_automatic_ir_metadata)
                         ->implicit_value(true),
                     "Enable automatic IR metadata (debug builds only).");
  desc.add_options()(
      "max-log-length",
      po::value<size_t>(&g_max_log_length)->default_value(g_max_log_length),
      "The maximum number of characters that a log message can has. If the log message "
      "is longer than this, we only record \'g_max_log_message_length\' characters.");
  desc.add_options()(
      "estimator-failure-max-groupby-size",
      po::value<size_t>(&g_estimator_failure_max_groupby_size)
          ->default_value(g_estimator_failure_max_groupby_size),
      "Maximum size of the groupby buffer if the estimator fails. By default we use the "
      "number of tuples in the table up to this value.");
  desc.add_options()("ndv-group-estimator-multiplier",
                     po::value<double>(&g_ndv_groups_estimator_multiplier)
                         ->default_value(g_ndv_groups_estimator_multiplier),
                     "A non-negative threshold to control the result of ndv group "
                     "estimator (default: 2.0). The value must be between 1.0 and 2.0");

  desc.add_options()("columnar-large-projections",
                     po::value<bool>(&g_columnar_large_projections)
                         ->default_value(g_columnar_large_projections)
                         ->implicit_value(true),
                     "Prefer columnar output if projection size is >= "
                     "threshold set by --columnar-large-projections-threshold "
                     "(default 1,000,000 rows).");
  desc.add_options()(
      "columnar-large-projections-threshold",
      po::value<size_t>(&g_columnar_large_projections_threshold)
          ->default_value(g_columnar_large_projections_threshold),
      "Threshold (in minimum number of rows) to prefer columnar output for projections. "
      "Requires --columnar-large-projections to be set.");

  desc.add_options()(
      "allow-memory-status-log",
      po::value<bool>(&g_allow_memory_status_log)
          ->default_value(g_allow_memory_status_log),
      "Allow CPU (and GPU if necessary) memory status before/after the query execution.");

  desc.add_options()("allow-system-dashboard-update",
                     po::value<bool>(&g_allow_system_dashboard_update)
                         ->default_value(g_allow_system_dashboard_update)
                         ->implicit_value(true),
                     "Allow updates to system dashboards. For internal use only.");
  desc.add_options()(
      "iq-url",
      po::value<std::string>(&g_heavyiq_url)->default_value("http://localhost:6275"),
      "The heavyiq endpoint url to call LLM_TRANSFORM function.");
  desc.add_options()(
      "max-concurrent-llm-transform-call",
      po::value<size_t>(&g_max_concurrent_llm_transform_call)->default_value(16),
      "The maximum number of concurrent threads calling LLM_TRANSFORM function.");
  desc.add_options()(
      "llm-transform-call-timeout-ms",
      po::value<int32_t>(&g_llm_transform_call_timeout_ms)->default_value(60000),
      "The maximum time in milliseconds that LLM_TRANSFORM function is marked as timed "
      "out.");

  desc.add_options()(
      "allow-query-step-cpu-retry",
      po::value<bool>(&g_allow_query_step_cpu_retry)
          ->default_value(g_allow_query_step_cpu_retry)
          ->implicit_value(true),
      R"(Allow certain query steps to retry on CPU, even when allow-cpu-retry is disabled)");
  desc.add_options()("enable-http-binary-server",
                     po::value<bool>(&g_enable_http_binary_server)
                         ->default_value(g_enable_http_binary_server)
                         ->implicit_value(true),
                     "Enable binary over HTTP Thrift server");

  desc.add_options()("enable-query-engine-cuda-streams",
                     po::value<bool>(&g_query_engine_cuda_streams)
                         ->default_value(g_query_engine_cuda_streams)
                         ->implicit_value(true),
                     "Enable Query Engine CUDA streams");

  desc.add_options()(
      "allow-invalid-literal-buffer-reads",
      po::value<bool>(&g_allow_invalid_literal_buffer_reads)
          ->default_value(g_allow_invalid_literal_buffer_reads)
          ->implicit_value(true),
      "For backwards compatibility. Enabling may cause invalid query results.");

#ifdef HAVE_TORCH_TFS
  desc.add_options()("torch-lib-path",
                     po::value<std::string>(&torch_lib_path),
                     "Absolute path to custom LibTorch shared library location to be "
                     "loaded at runtime. (If not provided, the library will be searched "
                     "for in the system's default library path.)");
#endif

  desc.add_options()(
      "max-import-fragment-byte-size",
      po::value<size_t>(&g_max_import_fragment_byte_size)
          ->default_value(g_max_import_fragment_byte_size),
      "Target size (in bytes) for amount of intermediate buffer memory "
      "use during import. See also import-heuristic-varlen-column-byte-size.");
  desc.add_options()(
      "max-import-num-fragments-buffered",
      po::value<size_t>(&g_max_import_num_fragment_buffered)
          ->default_value(g_max_import_num_fragment_buffered),
      "Maximum amount of simultaneously buffered fragments held in memory "
      "during import. See also import-heuristic-varlen-column-byte-size. ");
  desc.add_options()(
      "import-heuristic-varlen-column-byte-size",
      po::value<size_t>(&g_import_heuristic_varlen_column_byte_size)
          ->default_value(g_import_heuristic_varlen_column_byte_size),
      "A constant number of bytes each varlen column is assumed to not exceed. Along "
      "with max-import-num-fragments-buffered and max-import-fragment-byte-size used to "
      "compute the number of simultaneously buffered fragments held in memory.");
}

namespace {

std::stringstream sanitize_config_file(std::ifstream& in) {
  // Strip the web section out of the config file so boost can validate program options
  std::stringstream ss;
  std::string line;
  while (std::getline(in, line)) {
    ss << line << "\n";
    if (line == "[web]" || line == "[iq]") {
      break;
    }
  }
  return ss;
}

bool trim_and_check_file_exists(std::string& filename, const std::string desc) {
  if (!filename.empty()) {
    boost::algorithm::trim_if(filename, boost::is_any_of("\"'"));
    if (!boost::filesystem::exists(filename)) {
      std::cerr << desc << " " << filename << " does not exist." << std::endl;
      return false;
    }
  }
  return true;
}

void addOptionalFileToBlacklist(std::string& filename) {
  if (!filename.empty()) {
    ddl_utils::FilePathBlacklist::addToBlacklist(filename);
  }
}

}  // namespace

void CommandLineOptions::validate_base_path() {
  boost::algorithm::trim_if(base_path, boost::is_any_of("\"'"));
  if (!boost::filesystem::exists(base_path)) {
    throw std::runtime_error("HeavyDB base directory does not exist at " + base_path);
  }
}

void CommandLineOptions::validate() {
  boost::algorithm::trim_if(base_path, boost::is_any_of("\"'"));
  const auto data_path = boost::filesystem::path(base_path) / shared::kDataDirectoryName;
  if (!boost::filesystem::exists(data_path)) {
    throw std::runtime_error("HeavyDB data directory does not exist at '" + base_path +
                             "'");
  }

  {
    // If we aren't sharing the data directory, take and hold a write lock on
    // heavydb_pid.lck to prevent other processes from trying to share our dir.
    // TODO(sy): Probably need to get rid of this PID file because it doesn't make much
    // sense to store only one server's PID when we have the --multi-instance option.
    auto exe_filename = boost::filesystem::path(exe_name).filename().string();
    const std::string lock_file =
        (boost::filesystem::path(base_path) / std::string(exe_filename + "_pid.lck"))
            .string();
    auto pid = std::to_string(getpid());
    if (!g_multi_instance) {
      VLOG(1) << "taking [" << lock_file << "] read+write lock until process exit";
    } else {
      VLOG(1) << "taking [" << lock_file << "] read-only lock until process exit";
    }

    int fd;
    fd = heavyai::safe_open(lock_file.c_str(), O_RDWR | O_CREAT, 0664);
    if (fd == -1) {
      throw std::runtime_error("failed to open lockfile: " + lock_file + ": " +
                               std::string(strerror(errno)) + " (" +
                               std::to_string(errno) + ")");
    }

    struct flock fl;
    memset(&fl, 0, sizeof(fl));
    fl.l_type = !g_multi_instance ? F_WRLCK : F_RDLCK;
    fl.l_whence = SEEK_SET;
    int cmd;
#ifdef __linux__
    // cmd = F_OFD_SETLK;  // TODO(sy): broken on centos
    cmd = F_SETLK;
#else
    cmd = F_SETLK;
#endif  // __linux__
    int ret = heavyai::safe_fcntl(fd, cmd, &fl);
    if (ret == -1 && (errno == EACCES || errno == EAGAIN)) {  // locked by someone else
      heavyai::safe_close(fd);
      throw std::runtime_error(
          "another HeavyDB server instance is already using data directory: " +
          base_path);
    } else if (ret == -1) {
      auto errno0 = errno;
      heavyai::safe_close(fd);
      throw std::runtime_error("failed to lock lockfile: " + lock_file + ": " +
                               std::string(strerror(errno0)) + " (" +
                               std::to_string(errno0) + ")");
    }

    if (!g_multi_instance) {
      if (heavyai::ftruncate(fd, 0) == -1) {
        auto errno0 = errno;
        heavyai::safe_close(fd);
        throw std::runtime_error("failed to truncate lockfile: " + lock_file + ": " +
                                 std::string(strerror(errno0)) + " (" +
                                 std::to_string(errno0) + ")");
      }
      if (heavyai::safe_write(fd, pid.c_str(), pid.length()) == -1) {
        auto errno0 = errno;
        heavyai::safe_close(fd);
        throw std::runtime_error("failed to write lockfile: " + lock_file + ": " +
                                 std::string(strerror(errno0)) + " (" +
                                 std::to_string(errno0) + ")");
      }
    }

    // Intentionally leak the file descriptor. Lock will be held until process exit.
  }

  boost::algorithm::trim_if(db_query_file, boost::is_any_of("\"'"));
  if (db_query_file.length() > 0 && !boost::filesystem::exists(db_query_file)) {
    throw std::runtime_error("File containing DB queries " + db_query_file +
                             " does not exist.");
  }
  const auto db_file = boost::filesystem::path(base_path) /
                       shared::kCatalogDirectoryName / shared::kSystemCatalogName;
  if (!boost::filesystem::exists(db_file)) {
    {  // check old system catalog existsense
      const auto db_file =
          boost::filesystem::path(base_path) / shared::kCatalogDirectoryName / "mapd";
      if (!boost::filesystem::exists(db_file)) {
        throw std::runtime_error("System catalog " + shared::kSystemCatalogName +
                                 " does not exist.");
      }
    }
  }
  // add all parameters to be displayed on startup
  LOG(INFO) << "HeavyDB started with data directory at '" << base_path << "'";
  LOG(INFO) << " Scalable DECIMAL operations are "
            << (g_enable_scalable_decimal_ops ? "enabled" : "disabled")
            << " (--enable-scalable-decimal-ops)";

  g_read_only = read_only;
  LOG(INFO) << " Server read-only mode is " << read_only << " (--read-only)";
  if (g_multi_instance) {
    LOG(INFO) << " Multiple servers per --data directory is " << g_multi_instance
              << " (--multi-instance)";
  }
  if (g_read_only && g_multi_instance) {
    throw std::runtime_error(
        "You may not use the --read-only and --multi-instance configuration flags "
        "simultaneously.");
  }
  if (g_allow_invalid_literal_buffer_reads) {
    LOG(WARNING) << " Allowing invalid reads from the literal buffer. May cause invalid "
                    "query results! (--allow-invalid-literal-buffer-reads)";
  }
#if DISABLE_CONCURRENCY
  LOG(INFO) << " Threading layer: serial";
#elif ENABLE_TBB
  LOG(INFO) << " Threading layer: TBB";
#else
  LOG(INFO) << " Threading layer: std";
#endif
  LOG(INFO) << " Watchdog is set to " << enable_watchdog;
  LOG(INFO) << " Dynamic Watchdog is set to " << enable_dynamic_watchdog;
  if (enable_dynamic_watchdog) {
    LOG(INFO) << " Dynamic Watchdog timeout is set to " << dynamic_watchdog_time_limit;
  }
  LOG(INFO) << " Runtime query interrupt is set to " << enable_runtime_query_interrupt;
  if (enable_runtime_query_interrupt) {
    LOG(INFO) << " A frequency of checking pending query interrupt request is set to "
              << pending_query_interrupt_freq << " (in ms.)";
    LOG(INFO) << " A frequency of checking running query interrupt request is set to "
              << running_query_interrupt_freq << " (0.0 ~ 1.0)";
  }
  LOG(INFO) << " Non-kernel time query interrupt is set to "
            << enable_non_kernel_time_query_interrupt;

  LOG(INFO) << " Debug Timer is set to " << g_enable_debug_timer;
  if (system_parameters.enable_experimental_query_rewrites &&
      !g_enable_ranked_bitmap_hashjoin && !g_allow_cpu_retry &&
      !g_allow_query_step_cpu_retry) {
    LOG(WARNING)
        << "Experimental query rewrites are enabled while ranked bitmap hash joins "
           "and both CPU retry paths are disabled. Sparse intermediate keysets may "
           "have no executable join layout on GPU.";
  }
  LOG(INFO) << " LogUserId is set to " << Catalog_Namespace::g_log_user_id;
  LOG(INFO) << " Maximum idle session duration " << idle_session_duration;
  LOG(INFO) << " Maximum active session duration " << max_session_duration;
  LOG(INFO) << " Maximum number of sessions " << system_parameters.num_sessions;

  LOG(INFO) << "Legacy delimited import is set to " << g_enable_legacy_delimited_import;
#ifdef ENABLE_IMPORT_PARQUET
  LOG(INFO) << "Legacy parquet import is set to " << g_enable_legacy_parquet_import;
#endif
#ifdef EE_FSI_ODBC
  LOG(INFO) << "FSI ODBC import is set to " << g_enable_fsi_odbc_import;
#endif
  LOG(INFO) << "FSI regex parsed import is set to " << g_enable_fsi_regex_import;

  LOG(INFO) << "Allowed import paths is set to " << allowed_import_paths;
  LOG(INFO) << "Allowed export paths is set to " << allowed_export_paths;
  ddl_utils::FilePathWhitelist::initialize(
      base_path, allowed_import_paths, allowed_export_paths);

  ddl_utils::FilePathBlacklist::addToBlacklist(base_path + "/" +
                                               shared::kCatalogDirectoryName);
  ddl_utils::FilePathBlacklist::addToBlacklist(base_path + "/temporary/" +
                                               shared::kCatalogDirectoryName);
  ddl_utils::FilePathBlacklist::addToBlacklist(base_path + "/" +
                                               shared::kDataDirectoryName);
  ddl_utils::FilePathBlacklist::addToBlacklist(base_path + "/" +
                                               shared::kDefaultLogDirName);
  import_export::ForeignDataImporter::setDefaultImportPath(base_path);
  g_enable_s3_fsi = false;

  if (!g_enable_legacy_delimited_import ||
#ifdef ENABLE_IMPORT_PARQUET
      !g_enable_legacy_parquet_import ||
#endif
#ifdef EE_FSI_ODBC
      g_enable_fsi_odbc_import ||
#endif
      g_enable_fsi_regex_import) {
    g_enable_fsi =
        true;  // a requirement for FSI import code-paths is for FSI to be enabled
    LOG(INFO) << "FSI has been enabled as a side effect of enabling non-legacy import.";
  }

  const bool executor_resource_mgr_cpu_result_mem_ratio_flag_set =
      vm["executor-cpu-result-mem-ratio"].defaulted() ? false : true;
  const bool executor_resource_mgr_cpu_result_mem_bytes_flag_set =
      vm["executor-cpu-result-mem-bytes"].defaulted() ? false : true;
  const bool executor_resource_mgr_per_query_max_cpu_thread_ratio_flag_set =
      vm["executor-per-query-max-cpu-threads-ratio"].defaulted() ? false : true;
  const bool executor_resource_mgr_per_query_max_cpu_result_mem_ratio_flag_set =
      vm["executor-per-query-max-cpu-result-mem-ratio"].defaulted() ? false : true;
  const bool executor_resource_mgr_cpu_kernel_concurrency_flag_set =
      vm["allow-cpu-kernel-concurrency"].defaulted() ? false : true;
  const bool executor_resource_mgr_cpu_gpu_kernel_concurrency_flag_set =
      vm["allow-cpu-gpu-kernel-concurrency"].defaulted() ? false : true;
  const bool executor_resource_mgr_cpu_thread_oversubscription_concurrency_flag_set =
      vm["allow-cpu-thread-oversubscription-concurrency"].defaulted() ? false : true;
  const bool executor_resource_mgr_cpu_result_mem_oversubscription_concurrency_flag_set =
      vm["allow-cpu-result-mem-oversubscription-concurrency"].defaulted() ? false : true;

  if (!g_enable_executor_resource_mgr) {
    if (executor_resource_mgr_cpu_result_mem_bytes_flag_set) {
      throw std::runtime_error(
          "Cannot set executor-cpu-result-mem-bytes without enable-executor-resource-mgr "
          "option enabled");
    }
    if (executor_resource_mgr_cpu_result_mem_ratio_flag_set) {
      throw std::runtime_error(
          "Cannot set executor-cpu-result-mem-ratio without enable-executor-resource-mgr "
          "option enabled");
    }
    if (executor_resource_mgr_per_query_max_cpu_thread_ratio_flag_set) {
      throw std::runtime_error(
          "Cannot set executor-per-query-max-cpu-slots-ratio without "
          "enable-executor-resource-mgr option enabled");
    }
    if (executor_resource_mgr_per_query_max_cpu_result_mem_ratio_flag_set) {
      throw std::runtime_error(
          "Cannot set executor-per-query-max-cpu-result-mem-ratio without "
          "enable-executor-resource-mgr option enabled");
    }
    if (executor_resource_mgr_cpu_kernel_concurrency_flag_set) {
      throw std::runtime_error(
          "Cannot set allow-cpu-kernel-concurrency without "
          "enable-executor-resource-mgr option enabled");
    }
    if (executor_resource_mgr_cpu_gpu_kernel_concurrency_flag_set) {
      throw std::runtime_error(
          "Cannot set allow-cpu-gpu-kernel-concurrency without "
          "enable-executor-resource-mgr option enabled");
    }
    if (executor_resource_mgr_cpu_thread_oversubscription_concurrency_flag_set) {
      throw std::runtime_error(
          "Cannot set allow-cpu-thread-oversubscription-concurrency without "
          "enable-executor-resource-mgr option enabled");
    }
    if (executor_resource_mgr_cpu_result_mem_oversubscription_concurrency_flag_set) {
      throw std::runtime_error(
          "Cannot set allow-cpu-thread-result-mem-concurrency without "
          "enable-executor-resource-mgr option enabled");
    }
  }
  if (executor_resource_mgr_cpu_result_mem_bytes_flag_set &&
      executor_resource_mgr_cpu_result_mem_ratio_flag_set) {
    throw std::runtime_error(
        "Setting both executor-cpu-result-mem-bytes and executor-cpu-result-mem-ratio is "
        "not allowed as the flags are mutually exclusive.");
  }
  if (!(g_executor_resource_mgr_allow_cpu_kernel_concurrency ||
        g_executor_resource_mgr_allow_cpu_gpu_kernel_concurrency)) {
    if (g_executor_resource_mgr_allow_cpu_slot_oversubscription_concurrency) {
      throw std::runtime_error(
          "allow-cpu-thread-oversubscription-concurrency cannot be set without at least "
          "one of allow-cpu-kernel-concurrency or allow-cpu-gpu-kernel-concurrency being "
          "set.");
    }
    if (g_executor_resource_mgr_allow_cpu_result_mem_oversubscription_concurrency) {
      throw std::runtime_error(
          "allow-cpu-result-mem-oversubscription-concurrency cannot be set without at "
          "least one of allow-cpu-kernel-concurrency or allow-cpu-gpu-kernel-concurrency "
          "being set.");
    }
  }

  if (g_executor_resource_mgr_cpu_result_mem_ratio <= 0.0) {
    throw std::runtime_error(
        "Invalid value for executor-cpu-result-mem-ratio, must be greater than 0.");
  }
  if (g_executor_resource_mgr_per_query_max_cpu_slots_ratio <= 0.0) {
    throw std::runtime_error(
        "Invalid value for executor-per-query-max-cpu-slots-ratio, must be greater than "
        "0.");
  }
  if (g_executor_resource_mgr_per_query_max_cpu_result_mem_ratio <= 0.0) {
    throw std::runtime_error(
        "Invalid value for executor-per-query-max-cpu-result-mem-ratio, must be greater "
        "than "
        "0.");
  }
  if (g_executor_resource_mgr_max_available_resource_use_ratio <= 0.0 ||
      g_executor_resource_mgr_max_available_resource_use_ratio > 1.0) {
    throw std::runtime_error(
        "Invalid value for executor-max-available-resource-use-ratio, must be greater "
        "than "
        "0. and less than or equal to 1.0");
  }

  if (g_window_function_aggregation_tree_fanout < 2) {
    throw std::runtime_error(
        "Invalid value for window-function-frame-aggregation-tree-fanout, must be "
        "greater than 1.");
  } else if (g_window_function_aggregation_tree_fanout > 1024) {
    throw std::runtime_error(
        "Invalid value for window-function-frame-aggregation-tree-fanout, must be "
        "less than or equal to 1024.");
  } else if (!shared::isPowOfTwo(g_window_function_aggregation_tree_fanout)) {
    throw std::runtime_error(
        "Invalid value for window-function-frame-aggregation-tree-fanout, must be a "
        "power of two.");
  }

#ifndef HAVE_SYSTEM_TFS
  if (g_enable_table_functions) {
    g_enable_table_functions = false;
    LOG(INFO) << "System table functions turned off due to HeavyDB being built without "
                 "table function support.";
  }
#endif  // HAVE_SYSTEM_TFS
  if (g_enable_ml_functions && !g_enable_table_functions) {
    g_enable_ml_functions = false;
    LOG(INFO) << "ML functions turned off due to `--enable-table-functions` being set to "
                 "false. Please enable table functions to use ML functionality.";
  }

#if defined(HAVE_AWS_S3)
  if (g_enable_fsi) {
    g_enable_s3_fsi = true;
    const std::string default_key_store_path =
        base_path + "/" + shared::kDefaultKeyStoreDirName;
    if (encryption_key_store_path.empty()) {
      encryption_key_store_path = default_key_store_path;
    } else if (encryption_key_store_path != default_key_store_path &&
               boost::filesystem::exists(default_key_store_path)) {
      throw std::runtime_error{
          "A new encryption key store and the default key store cannot exist at the same "
          "time. Please move keys in the default key store to the new location and "
          "delete the default key store."};
    }

    bool create_key_store_symlink{false};
    if (!boost::filesystem::exists(encryption_key_store_path)) {
      boost::filesystem::create_directory(encryption_key_store_path);
      boost::filesystem::permissions(encryption_key_store_path,
                                     boost::filesystem::perms::group_all |
                                         boost::filesystem::perms::others_all |
                                         boost::filesystem::perms::remove_perms);
      // Create a symlink with the legacy key store directory and file name, if a new key
      // store is created and the default path is used.
      if (encryption_key_store_path == default_key_store_path) {
        create_key_store_symlink = true;
      }
    }
    PkiEncryptor::setKeyStorePath(encryption_key_store_path);
    PkiEncryptor::generateEncryptionCertificateIfNotExists();
    ddl_utils::FilePathBlacklist::addToBlacklist(encryption_key_store_path);
    if (create_key_store_symlink) {
      auto path = boost::filesystem::canonical(base_path);
      path /= "omnisci_key_store";
      boost::filesystem::create_symlink(shared::kDefaultKeyStoreDirName, path);
      path /= "omnisci.pem";
      boost::filesystem::create_symlink(shared::kDefaultKeyFileName, path);
    }
  }
#endif  // defined(HAVE_AWS_S3)

  if (disk_cache_level == "foreign_tables") {
    if (g_enable_fsi) {
      disk_cache_config.enabled_level = File_Namespace::DiskCacheLevel::fsi;
      LOG(INFO) << "Disk cache enabled for foreign tables only";
    } else {
      LOG(INFO) << "Cannot enable disk cache for fsi when fsi is disabled.  Defaulted to "
                   "disk cache disabled";
    }
  } else if (disk_cache_level == "all") {
    disk_cache_config.enabled_level = File_Namespace::DiskCacheLevel::all;
    LOG(INFO) << "Disk cache enabled for all tables";
  } else if (disk_cache_level == "local_tables") {
    disk_cache_config.enabled_level = File_Namespace::DiskCacheLevel::non_fsi;
    LOG(INFO) << "Disk cache enabled for non-FSI tables";
  } else if (disk_cache_level == "none") {
    disk_cache_config.enabled_level = File_Namespace::DiskCacheLevel::none;
    LOG(INFO) << "Disk cache disabled";
  } else {
    throw std::runtime_error{
        "Unexpected \"disk-cache-level\" value: " + disk_cache_level +
        ". Valid options are 'foreign_tables', "
        "'local_tables', 'none', and 'all'."};
  }

  if (disk_cache_config.size_limit < File_Namespace::CachingFileMgr::getMinimumSize()) {
    throw std::runtime_error{"disk-cache-size must be at least " +
                             to_string(File_Namespace::CachingFileMgr::getMinimumSize())};
  }

  if (disk_cache_config.path.empty()) {
    disk_cache_config.path = base_path + "/" + shared::kDefaultDiskCacheDirName;
  }
  ddl_utils::FilePathBlacklist::addToBlacklist(disk_cache_config.path);

  ddl_utils::FilePathBlacklist::addToBlacklist("/etc/passwd");
  ddl_utils::FilePathBlacklist::addToBlacklist("/etc/shadow");

  // If passed in, blacklist all security config files
  addOptionalFileToBlacklist(system_parameters.ssl_cert_file);
  addOptionalFileToBlacklist(system_parameters.ssl_trust_store);
  addOptionalFileToBlacklist(system_parameters.ssl_keystore);
  addOptionalFileToBlacklist(system_parameters.ssl_key_file);
  addOptionalFileToBlacklist(system_parameters.ssl_trust_ca_file);
#ifdef HAVE_SAML
  addOptionalFileToBlacklist(authMetadata.samlIdpMetadataFile);
#endif

  if (g_vacuum_min_selectivity < 0) {
    throw std::runtime_error{"vacuum-min-selectivity cannot be less than 0."};
  }
  LOG(INFO) << "Vacuum Min Selectivity: " << g_vacuum_min_selectivity;

  LOG(INFO) << "Enable system tables is set to " << g_enable_system_tables;
  if (g_enable_system_tables) {
    // System tables currently reuse FSI infrastructure and therefore, require FSI to be
    // enabled
    if (!g_enable_fsi) {
      g_enable_fsi = true;
      LOG(INFO) << "FSI has been enabled as a side effect of enabling system tables";
    }
  }
  LOG(INFO) << "Enable FSI is set to " << g_enable_fsi;
  LOG(INFO) << "Enable logs system tables set to " << g_enable_logs_system_tables;

  if (g_enable_foreign_table_scheduled_refresh) {
    LOG(INFO) << "Enable logs system tables auto refresh set to "
              << g_enable_logs_system_tables_auto_refresh;
  } else {
    g_enable_logs_system_tables_auto_refresh = false;
    LOG(INFO) << "Logs system tables auto refresh has been disabled as a side effect of "
                 "disabling foreign table scheduled refresh";
  }

  static const boost::regex interval_regex{"^\\d{1,}[SHD]$",
                                           boost::regex::extended | boost::regex::icase};
  if (!boost::regex_match(g_logs_system_tables_refresh_interval, interval_regex)) {
    throw std::runtime_error{
        "Invalid interval value provided for the \"logs-system-tables-refresh-interval\" "
        "option. Interval should have the following format: nS, nH, or nD"};
  }
  LOG(INFO) << "Logs system tables refresh interval set to "
            << g_logs_system_tables_refresh_interval;

  if (g_logs_system_tables_max_files_count == 0) {
    throw std::runtime_error{
        "Invalid value provided for the \"logs-system-tables-max-files-count\" "
        "option. Value must be greater than 0."};
  }
  LOG(INFO) << "Maximum number of logs system table files set to "
            << g_logs_system_tables_max_files_count;

  if (g_ndv_groups_estimator_multiplier < 1.0 ||
      g_ndv_groups_estimator_multiplier > 2.0) {
    throw std::runtime_error(
        "Invalid value provided for the \"ndv-groups-estimator-correction\" option. "
        "Value must be between 1.0 and 2.0");
  }

  // Check for the g_use_cpu_mem_pool_size_for_max_cpu_slab_size flag, since DataMgr
  // ensures that min_cpu_slab_size cannot be greater than the buffer pool size.
  if (!g_use_cpu_mem_pool_size_for_max_cpu_slab_size &&
      system_parameters.max_cpu_slab_size < system_parameters.min_cpu_slab_size) {
    throw std::runtime_error("max-cpu-slab-size (" +
                             std::to_string(system_parameters.max_cpu_slab_size) +
                             ") cannot be less than min-cpu-slab-size (" +
                             std::to_string(system_parameters.min_cpu_slab_size) + ").");
  }
  if (system_parameters.default_cpu_slab_size < system_parameters.min_cpu_slab_size) {
    throw std::runtime_error("default-cpu-slab-size (" +
                             std::to_string(system_parameters.default_cpu_slab_size) +
                             ") cannot be less than min-cpu-slab-size (" +
                             std::to_string(system_parameters.min_cpu_slab_size) + ").");
  }
  // Check for the g_use_cpu_mem_pool_size_for_max_cpu_slab_size flag, since DataMgr
  // ensures that default_cpu_slab_size cannot be greater than the buffer pool size.
  if (!g_use_cpu_mem_pool_size_for_max_cpu_slab_size &&
      system_parameters.default_cpu_slab_size > system_parameters.max_cpu_slab_size) {
    throw std::runtime_error("default-cpu-slab-size (" +
                             std::to_string(system_parameters.default_cpu_slab_size) +
                             ") cannot be greater than max-cpu-slab-size (" +
                             std::to_string(system_parameters.max_cpu_slab_size) + ").");
  }
  if (system_parameters.max_gpu_slab_size < system_parameters.min_gpu_slab_size) {
    throw std::runtime_error("max-gpu-slab-size (" +
                             std::to_string(system_parameters.max_gpu_slab_size) +
                             ") cannot be less than min-gpu-slab-size (" +
                             std::to_string(system_parameters.min_gpu_slab_size) + ").");
  }
  if (system_parameters.default_gpu_slab_size < system_parameters.min_gpu_slab_size) {
    throw std::runtime_error("default-gpu-slab-size (" +
                             std::to_string(system_parameters.default_gpu_slab_size) +
                             ") cannot be less than min-gpu-slab-size (" +
                             std::to_string(system_parameters.min_gpu_slab_size) + ").");
  }
  if (system_parameters.default_gpu_slab_size > system_parameters.max_gpu_slab_size) {
    throw std::runtime_error("default-gpu-slab-size (" +
                             std::to_string(system_parameters.default_gpu_slab_size) +
                             ") cannot be greater than max-gpu-slab-size (" +
                             std::to_string(system_parameters.max_gpu_slab_size) + ").");
  }

  LOG(INFO) << "Jump buffer size is set to " << g_jump_buffer_size;
  if (g_jump_buffer_size == 1) {
    throw std::runtime_error("jump-buffer-size must be 0 or at least 2 bytes");
  }

  LOG(INFO) << "Jump buffer parallel copy thread count is set to "
            << g_jump_buffer_parallel_copy_threads;
  if (g_jump_buffer_parallel_copy_threads < 1) {
    throw std::runtime_error(
        "jump-buffer-parallel-copy-threads must be greater than or equal to 1");
  }
  LOG(INFO) << "Jump buffer slots per device is set to "
            << g_jump_buffer_slots_per_device;
  if (g_jump_buffer_slots_per_device < 1) {
    throw std::runtime_error(
        "jump-buffer-slots-per-device must be greater than or equal to 1");
  }
  LOG(INFO) << "Lazy jump buffer allocation is "
            << (g_enable_lazy_jump_buffer_allocation ? "enabled" : "disabled");
  LOG(INFO) << "Background jump buffer allocation is "
            << (g_enable_background_jump_buffer_allocation ? "enabled" : "disabled");
  LOG(INFO) << "GPU input prefetch is "
            << (g_enable_gpu_input_prefetch ? "enabled" : "disabled");
  LOG(INFO) << "GPU input batched prefetch is "
            << (g_enable_gpu_input_batched_prefetch ? "enabled" : "disabled");
  LOG(INFO) << "GPU input prefetch worker count is set to "
            << g_gpu_input_prefetch_workers;
  if (g_gpu_input_prefetch_workers < 1) {
    throw std::runtime_error(
        "gpu-input-prefetch-workers must be greater than or equal to 1");
  }
  LOG(INFO) << "GPU aggregate payload host mapping is "
            << (g_enable_gpu_aggregate_payload_host_mapping ? "enabled" : "disabled");
  LOG(INFO) << "GPU selected-dense aggregate payload fetch is "
            << (g_enable_gpu_selected_dense_aggregate_payload_fetch ? "enabled"
                                                                    : "disabled");
  LOG(INFO) << "Native storage compression writer is "
            << (File_Namespace::g_enable_native_storage_compression ? "enabled"
                                                                    : "disabled");
  std::transform(File_Namespace::g_native_storage_compression_codec.begin(),
                 File_Namespace::g_native_storage_compression_codec.end(),
                 File_Namespace::g_native_storage_compression_codec.begin(),
                 [](const unsigned char c) { return std::tolower(c); });
  LOG(INFO) << "Native storage compression codec for explicit TRUE table policy is "
            << File_Namespace::g_native_storage_compression_codec;
  LOG(INFO) << "Native storage compression frame size is set to "
            << File_Namespace::g_native_storage_compression_frame_size;
  LOG(INFO) << "Native storage GDeflate compression level is set to "
            << File_Namespace::g_native_storage_compression_gdeflate_level;
  LOG(INFO) << "FileBuffer metadata sidecar-only mode is "
            << (File_Namespace::g_enable_file_buffer_metadata_sidecar_only ? "enabled"
                                                                           : "disabled");
  LOG(INFO) << "FileMgr manifests are "
            << (File_Namespace::g_enable_file_mgr_manifests ? "enabled" : "disabled");
  try {
    File_Namespace::validate_native_storage_compression_config(
        File_Namespace::configured_native_storage_compression());
  } catch (const std::invalid_argument& e) {
    throw std::runtime_error(e.what());
  }
  LOG(INFO) << "GPU input CPU buffer bypass reader thread count is set to "
            << g_gpu_input_cpu_buffer_bypass_reader_threads;
  if (g_gpu_input_cpu_buffer_bypass_reader_threads < 1) {
    throw std::runtime_error(
        "gpu-input-cpu-buffer-bypass-reader-threads must be greater than or equal to 1");
  }
  LOG(INFO) << "GPU input compressed batch maximum payload size is set to "
            << g_gpu_input_compressed_batch_max_bytes << " bytes";
  LOG(INFO) << "GPU input compressed transfer/decode pipeline is "
            << (g_enable_gpu_input_compressed_pipeline ? "enabled" : "disabled");
  LOG(INFO) << "GPU input compressed peer exchange is "
            << (g_enable_gpu_input_compressed_peer_exchange ? "enabled" : "disabled");
  LOG(INFO) << "GPU input CPU buffer bypass mode is set to "
            << g_gpu_input_cpu_buffer_bypass_mode;
  if (g_gpu_input_cpu_buffer_bypass_mode != "staged" &&
      g_gpu_input_cpu_buffer_bypass_mode != "mmap") {
    throw std::runtime_error(
        "gpu-input-cpu-buffer-bypass-mode must be either 'staged' or 'mmap'");
  }
  LOG(INFO) << "Jump buffer minimum host-to-device transfer threshold is set to "
            << g_jump_buffer_min_h2d_transfer_threshold;
  LOG(INFO) << "Jump buffer minimum device-to-host transfer threshold is set to "
            << g_jump_buffer_min_d2h_transfer_threshold;

  LOG(INFO) << "Peer-copy mode is set to " << g_peer_copy_mode_name;
  LOG(INFO) << "enable-numa-local-jump-buffers=" << g_enable_numa_local_jump_buffers;
  if (g_peer_copy_mode_name == "legacy") {
    g_peer_copy_mode = CudaMgr_Namespace::kPeerCopyModeLegacy;
  } else if (g_peer_copy_mode_name == "direct") {
    g_peer_copy_mode = CudaMgr_Namespace::kPeerCopyModeDirect;
  } else if (g_peer_copy_mode_name == "staged") {
    g_peer_copy_mode = CudaMgr_Namespace::kPeerCopyModeStaged;
  } else if (g_peer_copy_mode_name == "host") {
    g_peer_copy_mode = CudaMgr_Namespace::kPeerCopyModeHost;
  } else {
    throw std::runtime_error(
        "peer-copy-mode must be one of: legacy, direct, staged, host");
  }
  LOG(INFO) << "Peer-copy staging buffer size is set to "
            << g_peer_copy_staging_buffer_size;
  LOG(INFO) << "Temporary ResultSet peer access is set to "
            << g_enable_temporary_resultset_peer_access;
  LOG(INFO) << "Temporary ResultSet payload peer access is set to "
            << g_enable_temporary_resultset_payload_peer_access;
  LOG(INFO) << "Partitioned baseline GPU result reduction is set to "
            << g_enable_partitioned_baseline_gpu_reduction;
  LOG(INFO) << "Query acceleration: " << std::boolalpha
            << "enable-result-reduction-pipeline=" << g_enable_result_reduction_pipeline
            << " enable-bitmap-hashjoin=" << g_enable_bitmap_hashjoin
            << " enable-ranked-bitmap-hashjoin=" << g_enable_ranked_bitmap_hashjoin
            << " enable-deferred-lazy-fetch=" << g_enable_deferred_lazy_fetch
            << " enable-gpu-input-cpu-buffer-bypass="
            << g_enable_gpu_input_cpu_buffer_bypass;

  LOG(INFO) << "Export timestamps in ISO format set to "
            << g_export_timestamps_in_iso_format;
}

SystemParameters::RuntimeUdfRegistrationPolicy construct_runtime_udf_registration_policy(
    const bool enable_runtime_udfs,
    const bool enable_udf_registration_for_all_users) {
  return enable_runtime_udfs
             ? (enable_udf_registration_for_all_users
                    ? SystemParameters::RuntimeUdfRegistrationPolicy::ALLOWED_ALL_USERS
                    : SystemParameters::RuntimeUdfRegistrationPolicy::
                          ALLOWED_SUPERUSERS_ONLY)
             : SystemParameters::RuntimeUdfRegistrationPolicy::DISALLOWED;
}

boost::optional<int> CommandLineOptions::parse_command_line(
    int argc,
    char const* const* argv,
    const bool should_init_logging) {
  po::options_description all_desc("All options");
  all_desc.add(help_desc_).add(developer_desc_);

  try {
    po::store(po::command_line_parser(argc, argv)
                  .options(all_desc)
                  .positional(positional_options)
                  .run(),
              vm);
    po::notify(vm);

    if (vm.count("help")) {
      std::cerr << "Usage: heavydb <data directory path> [-p <port number>] "
                   "[--http-port <http port number>] [--flush-log] [--version|-v]"
                << std::endl
                << std::endl;
      std::cout << help_desc_ << std::endl;
      return 0;
    }
    if (vm.count("dev-options")) {
      std::cout << "Usage: heavydb <data directory path> [-p <port number>] "
                   "[--http-port <http port number>] [--flush-log] [--version|-v]"
                << std::endl
                << std::endl;
      std::cout << developer_desc_ << std::endl;
      return 0;
    }
    if (vm.count("version")) {
      std::cout << "HeavyDB Version: " << MAPD_RELEASE << std::endl;
      return 0;
    }

    if (vm.count("config")) {
      std::ifstream settings_file(system_parameters.config_file);

      auto sanitized_settings = sanitize_config_file(settings_file);

      po::store(po::parse_config_file(sanitized_settings, all_desc, false), vm);
      po::notify(vm);
      settings_file.close();
    }

    if (!g_enable_union) {
      std::cerr
          << "The enable-union option is DEPRECATED and is now enabled by default. "
             "Please remove use of this option, as it may be disabled in the future."
          << std::endl;
    }

    // Trim base path before executing migration
    boost::algorithm::trim_if(base_path, boost::is_any_of("\"'"));
    if (!boost::filesystem::exists(base_path)) {
      std::cerr << "Storage folder (--data) not found: " << base_path << std::endl;
      std::cerr << "Need to run initheavy before heavydb." << std::endl;
      return 1;
    }

    // Execute rebrand migration before accessing any system files.
    std::string lockfiles_path = base_path + "/" + shared::kLockfilesDirectoryName;
    if (!boost::filesystem::exists(lockfiles_path)) {
      if (!boost::filesystem::create_directory(lockfiles_path)) {
        std::cerr << "Cannot create " + shared::kLockfilesDirectoryName +
                         " subdirectory under "
                  << base_path << std::endl;
        return 1;
      }
    }
    std::string lockfiles_path2 = lockfiles_path + "/" + shared::kCatalogDirectoryName;
    if (!boost::filesystem::exists(lockfiles_path2)) {
      if (!boost::filesystem::create_directory(lockfiles_path2)) {
        std::cerr << "Cannot create " + shared::kLockfilesDirectoryName + "/" +
                         shared::kCatalogDirectoryName + " subdirectory under "
                  << base_path << std::endl;
        return 1;
      }
    }
    std::string lockfiles_path3 = lockfiles_path + "/" + shared::kDataDirectoryName;
    if (!boost::filesystem::exists(lockfiles_path3)) {
      if (!boost::filesystem::create_directory(lockfiles_path3)) {
        std::cerr << "Cannot create " + shared::kLockfilesDirectoryName + "/" +
                         shared::kDataDirectoryName + " subdirectory under "
                  << base_path << std::endl;
        return 1;
      }
    }
    migrations::MigrationMgr::takeMigrationLock(base_path);
    if (migrations::MigrationMgr::migrationEnabled()) {
      migrations::MigrationMgr::executeRebrandMigration(base_path);
    }

    if (!vm["enable-runtime-udf"].defaulted()) {
      if (!vm["enable-runtime-udfs"].defaulted()) {
        std::cerr << "Usage Error: Both enable-runtime-udf and enable-runtime-udfs "
                     "specified. Please remove use of the enable-runtime-udfs flag, "
                     "as it will be deprecated in the future."
                  << std::endl;
        return 1;
      } else {
        enable_runtime_udfs = enable_runtime_udf;
        std::cerr << "The enable-runtime-udf flag has been deprecated and replaced "
                     "with enable-runtime-udfs. Please remove use of this option "
                     "as it will be disabled in the future."
                  << std::endl;
      }
    }
    system_parameters.runtime_udf_registration_policy =
        construct_runtime_udf_registration_policy(enable_runtime_udfs,
                                                  enable_udf_registration_for_all_users);

    if (should_init_logging) {
      init_logging();
    }

    if (!trim_and_check_file_exists(system_parameters.ssl_cert_file, "ssl cert file")) {
      return 1;
    }
    if (!trim_and_check_file_exists(system_parameters.ssl_trust_store,
                                    "ssl trust store")) {
      return 1;
    }
    if (!trim_and_check_file_exists(system_parameters.ssl_keystore, "ssl key store")) {
      return 1;
    }
    if (!trim_and_check_file_exists(system_parameters.ssl_key_file, "ssl key file")) {
      return 1;
    }
    if (!trim_and_check_file_exists(system_parameters.ssl_trust_ca_file, "ssl ca file")) {
      return 1;
    }
    if (vm.count("iq-url")) {
      g_heavyiq_url = vm["iq-url"].as<std::string>();
      // remove unnecessary characters after parsing `iq-url`
      g_heavyiq_url.erase(std::remove_if(g_heavyiq_url.begin(),
                                         g_heavyiq_url.end(),
                                         [](char c) { return c == '\\' || c == '\"'; }),
                          g_heavyiq_url.end());
    }
    g_enable_watchdog = enable_watchdog;
    g_watchdog_max_projected_rows_per_device = watchdog_max_projected_rows_per_device;
    g_preflight_count_query_threshold = preflight_count_query_threshold;
    g_enable_dynamic_watchdog = enable_dynamic_watchdog;
    g_dynamic_watchdog_time_limit = dynamic_watchdog_time_limit;
    g_enable_runtime_query_interrupt = enable_runtime_query_interrupt;
    g_enable_non_kernel_time_query_interrupt = enable_non_kernel_time_query_interrupt;
    g_pending_query_interrupt_freq = pending_query_interrupt_freq;
    g_running_query_interrupt_freq = running_query_interrupt_freq;
    g_use_estimator_result_cache = use_estimator_result_cache;
    g_enable_data_recycler = enable_data_recycler;
    g_use_hashtable_cache = use_hashtable_cache;
    g_max_cacheable_hashtable_size_bytes = max_cacheable_hashtable_size_bytes;
    g_hashtable_cache_total_bytes = hashtable_cache_total_bytes;
    if (g_use_hashtable_cache) {
      PerfectJoinHashTable::getHashTableCache()->setTotalCacheSize(
          CacheItemType::PERFECT_HT, g_hashtable_cache_total_bytes);
      BaselineJoinHashTable::getHashTableCache()->setTotalCacheSize(
          CacheItemType::BASELINE_HT, g_hashtable_cache_total_bytes);
      BoundingBoxIntersectJoinHashTable::getHashTableCache()->setTotalCacheSize(
          CacheItemType::BBOX_INTERSECT_HT, g_hashtable_cache_total_bytes);
      BitmapJoinHashTable::getHashTableCache()->setTotalCacheSize(
          CacheItemType::BITMAP_HT, g_hashtable_cache_total_bytes);
      RankedBitmapJoinHashTable::getHashTableCache()->setTotalCacheSize(
          CacheItemType::RANKED_BITMAP_HT, g_hashtable_cache_total_bytes);
      PerfectJoinHashTable::getHashTableCache()->setMaxCacheItemSize(
          CacheItemType::PERFECT_HT, g_max_cacheable_hashtable_size_bytes);
      BaselineJoinHashTable::getHashTableCache()->setMaxCacheItemSize(
          CacheItemType::BASELINE_HT, g_max_cacheable_hashtable_size_bytes);
      BoundingBoxIntersectJoinHashTable::getHashTableCache()->setMaxCacheItemSize(
          CacheItemType::BBOX_INTERSECT_HT, g_max_cacheable_hashtable_size_bytes);
      BitmapJoinHashTable::getHashTableCache()->setMaxCacheItemSize(
          CacheItemType::BITMAP_HT, g_max_cacheable_hashtable_size_bytes);
      RankedBitmapJoinHashTable::getHashTableCache()->setMaxCacheItemSize(
          CacheItemType::RANKED_BITMAP_HT, g_max_cacheable_hashtable_size_bytes);
    }
    g_optimize_cuda_block_and_grid_sizes = optimize_cuda_block_and_grid_sizes;
  } catch (po::error& e) {
    std::cerr << "Usage Error: " << e.what() << std::endl;
    return 1;
  }

  if (g_hll_precision_bits < 1 || g_hll_precision_bits > 16) {
    std::cerr << "hll-precision-bits must be between 1 and 16." << std::endl;
    return 1;
  }

  if (!g_from_table_reordering) {
    LOG(INFO) << " From clause table reordering is disabled";
  }

  if (g_filter_push_down_max_selectivity < 0.0f ||
      g_filter_push_down_max_selectivity > 1.0f) {
    std::cerr << "\'filter-push-down-max-selectivity\' must be between 0.0 and 1.0"
              << std::endl;
    return 1;
  }

  if (g_enable_filter_push_down) {
    LOG(INFO) << " Filter push down for JOIN is enabled";
    LOG(INFO) << " \t \'filter-push-down-max-selectivity\' is set to "
              << g_filter_push_down_max_selectivity;
    LOG(INFO)
        << " \t \'filter-push-down-selectivity-override-max-passing-num-rows\' is set to "
        << g_filter_push_down_selectivity_override_max_passing_num_rows;
  }

  if (vm.count("udf")) {
    boost::algorithm::trim_if(udf_file_name, boost::is_any_of("\"'"));

    if (!boost::filesystem::exists(udf_file_name)) {
      LOG(ERROR) << " User defined function file " << udf_file_name << " does not exist.";
      return 1;
    }

    LOG(INFO) << " User provided extension functions loaded from " << udf_file_name;
  }

  if (vm.count("udf-compiler-path")) {
    boost::algorithm::trim_if(udf_compiler_path, boost::is_any_of("\"'"));
  }

#ifdef HAVE_TORCH_TFS
  if (vm.count("torch-lib-path")) {
    boost::algorithm::trim_if(torch_lib_path, boost::is_any_of("\"'"));
  }
#endif

  auto trim_string = [](std::string& s) {
    boost::algorithm::trim_if(s, boost::is_any_of("\"'"));
  };

  if (vm.count("udf-compiler-options")) {
    std::for_each(udf_compiler_options.begin(), udf_compiler_options.end(), trim_string);
  }

  boost::algorithm::trim_if(system_parameters.master_address, boost::is_any_of("\"'"));
  if (!system_parameters.master_address.empty()) {
    if (!read_only) {
      LOG(ERROR) << "The master-address setting is only allowed in read-only mode";
      return 9;
    }
    LOG(INFO) << " Master Address is " << system_parameters.master_address;
    LOG(INFO) << " Master Port is " << system_parameters.master_port;
  }

  if (g_max_import_threads < 1) {
    std::cerr << "max-import-threads must be >= 1 (was set to " << g_max_import_threads
              << ")." << std::endl;
    return 8;
  } else {
    LOG(INFO) << " Max import threads " << g_max_import_threads;
  }

  if (system_parameters.cuda_block_size) {
    LOG(INFO) << " cuda block size " << system_parameters.cuda_block_size;
  }
  if (system_parameters.cuda_grid_size) {
    LOG(INFO) << " cuda grid size " << system_parameters.cuda_grid_size;
  }

  if (g_use_cpu_mem_pool_for_output_buffers) {
    if (vm["max-cpu-slab-size"].defaulted()) {
      LOG(INFO)
          << "max-cpu-slab-size is not set while use-cpu-mem-pool-for-output-buffers is "
             "true. Using the CPU memory buffer pool size for the max CPU slab size.";
      g_use_cpu_mem_pool_size_for_max_cpu_slab_size = true;
    }
  } else {
    if (!vm["max-cpu-slab-size"].defaulted() && vm["default-cpu-slab-size"].defaulted()) {
      LOG(INFO)
          << "default-cpu-slab-size is not set while max-cpu-slab-size is set. "
             "Setting default-cpu-slab-size to the same value as max-cpu-slab-size ("
          << system_parameters.max_cpu_slab_size << " bytes)";
      system_parameters.default_cpu_slab_size = system_parameters.max_cpu_slab_size;
    }
  }

  if (!vm["max-gpu-slab-size"].defaulted() && vm["default-gpu-slab-size"].defaulted()) {
    LOG(INFO) << "default-gpu-slab-size is not set while max-gpu-slab-size is set. "
                 "Setting default-gpu-slab-size to the same value as max-gpu-slab-size ("
              << system_parameters.max_gpu_slab_size << " bytes)";
    system_parameters.default_gpu_slab_size = system_parameters.max_gpu_slab_size;
  }

  LOG(INFO) << " Min CPU buffer pool slab size (in bytes) "
            << system_parameters.min_cpu_slab_size;
  if (g_use_cpu_mem_pool_size_for_max_cpu_slab_size) {
    LOG(INFO) << " Max CPU buffer pool slab size is set to the CPU buffer pool size";
  } else {
    LOG(INFO) << " Max CPU buffer pool slab size (in bytes) "
              << system_parameters.max_cpu_slab_size;
  }
  LOG(INFO) << " Default CPU buffer pool slab size (in bytes) "
            << system_parameters.default_cpu_slab_size;
  LOG(INFO) << " Min GPU buffer pool slab size (in bytes) "
            << system_parameters.min_gpu_slab_size;
  LOG(INFO) << " Max GPU buffer pool slab size (in bytes) "
            << system_parameters.max_gpu_slab_size;
  LOG(INFO) << " Default GPU buffer pool slab size (in bytes) "
            << system_parameters.default_gpu_slab_size;
  LOG(INFO) << " calcite JVM max memory (in MB) " << system_parameters.calcite_max_mem;
  LOG(INFO) << " HeavyDB Server Port " << system_parameters.omnisci_server_port;
  LOG(INFO) << " HeavyDB Calcite Port " << system_parameters.calcite_port;
  LOG(INFO) << " Enable Calcite view optimize "
            << system_parameters.enable_calcite_view_optimize;
  LOG(INFO) << " Enable experimental query rewrites "
            << system_parameters.enable_experimental_query_rewrites;
  LOG(INFO) << " Trust unenforced table constraints "
            << system_parameters.trust_unenforced_table_constraints;
  LOG(INFO) << " Allow Local Auth Fallback: "
            << (authMetadata.allowLocalAuthFallback ? "enabled" : "disabled");
  LOG(INFO) << " ParallelTop min threshold: " << g_parallel_top_min;
  LOG(INFO) << " ParallelTop watchdog max: " << g_parallel_top_max;
  LOG(INFO) << " Baseline sort watchdog max: " << g_watchdog_baseline_sort_max;

  LOG(INFO) << " Enable Data Recycler: "
            << (g_enable_data_recycler ? "enabled" : "disabled");
  if (g_enable_data_recycler) {
    LOG(INFO) << " \t Use hashtable cache: "
              << (g_use_hashtable_cache ? "enabled" : "disabled");
    if (g_use_hashtable_cache) {
      LOG(INFO) << " \t\t Total amount of bytes that hashtable cache keeps: "
                << g_hashtable_cache_total_bytes / (1024 * 1024) << " MB.";
      LOG(INFO) << " \t\t Per-hashtable size limit: "
                << g_max_cacheable_hashtable_size_bytes / (1024 * 1024) << " MB.";
    }
    LOG(INFO) << " \t Use query resultset cache: "
              << (g_use_query_resultset_cache ? "enabled" : "disabled");
    if (g_use_query_resultset_cache) {
      LOG(INFO) << " \t\t Total amount of bytes that query resultset cache keeps: "
                << g_query_resultset_cache_total_bytes / (1024 * 1024) << " MB.";
      LOG(INFO) << " \t\t Per-query resultset size limit: "
                << g_max_cacheable_query_resultset_size_bytes / (1024 * 1024) << " MB.";
    }
    LOG(INFO) << " \t\t Use auto query resultset caching: "
              << (g_allow_auto_resultset_caching ? "enabled" : "disabled");
    if (g_allow_auto_resultset_caching) {
      LOG(INFO) << " \t\t\t The maximum bytes of a query resultset which is "
                   "automatically cached: "
                << g_auto_resultset_caching_threshold << " Bytes.";
    }
    LOG(INFO) << " \t\t Use query step skipping: "
              << (g_allow_query_step_skipping ? "enabled" : "disabled");
    LOG(INFO) << " \t Use chunk metadata cache: "
              << (g_use_chunk_metadata_cache ? "enabled" : "disabled");
  }
  LOG(INFO) << "Number of executors is set to " << system_parameters.num_executors;

  if (g_max_num_gpu_per_query < 0) {
    LOG(ERROR) << "\'g_max_num_gpu_per_query\' must be larger than zero";
    return 1;
  }
  LOG(INFO) << "Number of maximum GPU per query is set to " << g_max_num_gpu_per_query;
  LOG(INFO) << "Persistent GPU cubin cache path: "
            << (g_gpu_cubin_cache_path.empty() ? "<disabled>" : g_gpu_cubin_cache_path);
  LOG(INFO) << "Persistent GPU cubin cache max size in bytes: "
            << g_gpu_cubin_cache_max_size_in_bytes;
  LOG(INFO) << "CUDA JIT split-compilation maximum thread count: "
            << g_cuda_jit_max_parallel_threads;
#if !defined(HAVE_CUDA) || !defined(CUDA_VERSION) || CUDA_VERSION < 13000
  if (g_cuda_jit_max_parallel_threads != 1) {
    throw std::runtime_error(
        "cuda-jit-max-parallel-threads requires a CUDA 13 or newer build");
  }
#endif
  LOG(INFO) << "Use CPU memory pool for output buffers is set to "
            << g_use_cpu_mem_pool_for_output_buffers;

  LOG(INFO) << "Enable data manager global lock is set to "
            << g_enable_data_mgr_global_lock;

  LOG(INFO) << "Executor Resource Manager: "
            << (g_enable_executor_resource_mgr ? "enabled" : "disabled");
  if (g_enable_executor_resource_mgr) {
    LOG(INFO) << "\tCPU kernel concurrency: "
              << (g_executor_resource_mgr_allow_cpu_kernel_concurrency ? "enabled"
                                                                       : "disabled");
    LOG(INFO) << "\tCPU-GPU kernel concurrency: "
              << (g_executor_resource_mgr_allow_cpu_gpu_kernel_concurrency ? "enabled"
                                                                           : "disabled");
    LOG(INFO) << "\tPer-query max CPU threads ratio: "
              << g_executor_resource_mgr_per_query_max_cpu_slots_ratio;
    LOG(INFO) << "\tAllow concurrent CPU thread/slot oversubscription: "
              << (g_executor_resource_mgr_allow_cpu_slot_oversubscription_concurrency
                      ? "enabled"
                      : "disabled");
    if (g_use_cpu_mem_pool_for_output_buffers) {
      LOG(INFO) << "\tCPU result set is managed by using CPU buffer pool memory";
    } else {
      if (g_executor_resource_mgr_cpu_result_mem_bytes != 0UL) {
        LOG(INFO) << "\tCPU result set reserved allocation: "
                  << g_executor_resource_mgr_cpu_result_mem_bytes / (1024 * 1024)
                  << " MB";
      } else {
        LOG(INFO) << "\tCPU result set reserved ratio of CPU buffer pool size: "
                  << g_executor_resource_mgr_cpu_result_mem_ratio;
      }
    }

    LOG(INFO) << "\tPer-query max CPU result memory ratio of allocated total: "
              << g_executor_resource_mgr_per_query_max_cpu_result_mem_ratio;
    LOG(INFO)
        << "\tAllow concurrent CPU result memory oversubscription: "
        << (g_executor_resource_mgr_allow_cpu_result_mem_oversubscription_concurrency
                ? "enabled"
                : "disabled");
    LOG(INFO) << "\tPer-query Max available resource utilization ratio: "
              << g_executor_resource_mgr_max_available_resource_use_ratio;
  }

  const std::string udf_reg_policy_log_prefix{"Runtime UDF/UDTF Registration Policy: "};
  switch (system_parameters.runtime_udf_registration_policy) {
    case SystemParameters::RuntimeUdfRegistrationPolicy::DISALLOWED: {
      LOG(INFO) << udf_reg_policy_log_prefix << " DISALLOWED";
      break;
    }
    case SystemParameters::RuntimeUdfRegistrationPolicy::ALLOWED_SUPERUSERS_ONLY: {
      LOG(INFO) << udf_reg_policy_log_prefix << " ALLOWED for superusers only";
      break;
    }
    case SystemParameters::RuntimeUdfRegistrationPolicy::ALLOWED_ALL_USERS: {
      LOG(INFO) << udf_reg_policy_log_prefix << " ALLOWED for all users";
      break;
    }
    default: {
      UNREACHABLE() << "Unrecognized option for Runtime UDF/UDTF registration policy.";
    }
  }

  boost::algorithm::trim_if(authMetadata.distinguishedName, boost::is_any_of("\"'"));
  boost::algorithm::trim_if(authMetadata.uri, boost::is_any_of("\"'"));
  boost::algorithm::trim_if(authMetadata.ldapQueryUrl, boost::is_any_of("\"'"));
  boost::algorithm::trim_if(authMetadata.ldapRoleRegex, boost::is_any_of("\"'"));
  boost::algorithm::trim_if(authMetadata.ldapSuperUserRole, boost::is_any_of("\"'"));
#ifdef HAVE_SAML
  boost::algorithm::trim_if(authMetadata.samlIdpMetadataFile, boost::is_any_of("\"'"));
  boost::algorithm::trim_if(authMetadata.samlSpTargetUrl, boost::is_any_of("\"'"));
#endif

  boost::algorithm::trim_if(Geospatial::g_importer_additional_proj_data_path,
                            boost::is_any_of("\"'"));
  if (Geospatial::g_importer_additional_proj_data_path.length() &&
      !boost::filesystem::is_directory(
          Geospatial::g_importer_additional_proj_data_path)) {
    LOG(ERROR) << "Invalid importer_additional_proj_data_path server config option "
                  "value: path does not exist or is not readable";
    return 1;
  }

  return boost::none;
}
