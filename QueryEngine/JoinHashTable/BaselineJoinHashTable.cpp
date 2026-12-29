/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "QueryEngine/JoinHashTable/BaselineJoinHashTable.h"

#include <algorithm>
#include <boost/functional/hash.hpp>
#include <future>
#include <string_view>

#include "DataMgr/Allocators/CudaAllocator.h"
#ifdef HAVE_CUDA
#include "QueryEngine/JoinHashTable/Runtime/GpuPairJoinFilter.h"
#endif
#include "QueryEngine/CodeGenerator.h"
#include "QueryEngine/ColumnFetcher.h"
#include "QueryEngine/Execute.h"
#include "QueryEngine/ExpressionRewrite.h"
#include "QueryEngine/JoinHashTable/BaselineHashTable.h"
#include "QueryEngine/JoinHashTable/Builders/BaselineHashTableBuilder.h"
#include "QueryEngine/JoinHashTable/JoinColumnFetchPolicy.h"
#include "QueryEngine/JoinHashTable/PerfectJoinHashTable.h"
#include "QueryEngine/JoinHashTable/Runtime/HashJoinKeyHandlers.h"
#include "QueryEngine/JoinHashTable/Runtime/JoinHashTableGpuUtils.h"

bool g_enable_gpu_pair_join_filter{false};

namespace {
// Zero means the ordinary build-column representation suffices.
int mixed_integer_key_width(const SQLTypeInfo& build, const SQLTypeInfo& probe) {
  if (!build.is_integer() || !probe.is_integer() ||
      build.get_logical_size() == probe.get_logical_size()) {
    return 0;
  }
  return std::max({4, build.get_logical_size(), probe.get_logical_size()});
}

int64_t mixed_integer_key_null(const int width) {
  CHECK(width == 4 || width == 8);
  return width == 8 ? inline_int_null_value<int64_t>() : inline_int_null_value<int32_t>();
}
}  // namespace

// let's only consider CPU hashtable recycler at this moment
// todo (yoonmin): support GPU hashtable cache without regression
std::unique_ptr<HashtableRecycler> BaselineJoinHashTable::hash_table_cache_ =
    std::make_unique<HashtableRecycler>(CacheItemType::BASELINE_HT,
                                        DataRecyclerUtil::CPU_DEVICE_IDENTIFIER);
std::unique_ptr<HashingSchemeRecycler> BaselineJoinHashTable::hash_table_layout_cache_ =
    std::make_unique<HashingSchemeRecycler>();

//! Make hash table from an in-flight SQL query's parse tree etc.
std::shared_ptr<BaselineJoinHashTable> BaselineJoinHashTable::getInstance(
    const std::shared_ptr<Analyzer::BinOper> condition,
    const std::vector<InputTableInfo>& query_infos,
    const Data_Namespace::MemoryLevel memory_level,
    const JoinType join_type,
    const HashType preferred_hash_type,
    const std::set<int>& device_ids,
    ColumnCacheMap& column_cache,
    Executor* executor,
    const HashTableBuildDagMap& hashtable_build_dag_map,
    const RegisteredQueryHint& query_hints,
    const TableIdToNodeMap& table_id_to_node_map) {
  decltype(std::chrono::steady_clock::now()) ts1, ts2;

  auto hash_type = preferred_hash_type;
  if (query_hints.force_one_to_many_hash_join) {
    LOG(INFO) << "A user's query hint forced the join operation to use OneToMany hash "
                 "join layout";
    hash_type = HashType::OneToMany;
  }

  if (VLOGGING(1)) {
    VLOG(1) << "Building keyed hash table " << getHashTypeString(hash_type)
            << " for qual: " << condition->toString();
    ts1 = std::chrono::steady_clock::now();
  }
  auto inner_outer_pairs =
      HashJoin::normalizeColumnPairs(condition.get(), executor->getTemporaryTables());
  const auto& inner_outer_cols = inner_outer_pairs.first;
  const auto& col_pairs_string_op_infos = inner_outer_pairs.second;
  HashJoin::checkStringEncodingForHashJoin(
      inner_outer_cols, executor, table_id_to_node_map);
  auto join_hash_table = std::shared_ptr<BaselineJoinHashTable>(
      new BaselineJoinHashTable(condition,
                                join_type,
                                query_infos,
                                memory_level,
                                column_cache,
                                executor,
                                inner_outer_cols,
                                col_pairs_string_op_infos,
                                device_ids,
                                query_hints,
                                hashtable_build_dag_map,
                                table_id_to_node_map));
  for (size_t i = 0; i < inner_outer_cols.size(); ++i) {
    const auto width =
        mixed_integer_key_width(inner_outer_cols[i].first->get_type_info(),
                                inner_outer_cols[i].second->get_type_info());
    if (width) {
      auto& widths = join_hash_table->mixed_integer_key_widths_;
      if (widths.empty()) {
        widths.resize(inner_outer_cols.size());
      }
      widths[i] = width;
    }
    if (!inner_outer_cols[i].first->get_type_info().is_dict_encoded_string()) {
      continue;
    }
    const auto marker = dictionary_join_marker(inner_outer_cols[i],
                                               col_pairs_string_op_infos[i],
                                               join_type,
                                               executor,
                                               table_id_to_node_map);
    if (marker != DictionaryJoinMarker::Default) {
      auto& markers = join_hash_table->dictionary_join_markers_;
      if (markers.empty()) {
        markers.resize(inner_outer_cols.size(), DictionaryJoinMarker::Default);
      }
      markers[i] = marker;
      if (uses_logical_dictionary_empty(marker)) {
        auto& local_keys = join_hash_table->query_local_dictionary_keys_;
        if (local_keys.empty()) {
          local_keys.resize(inner_outer_cols.size());
        }
        local_keys[i].probe_empty_id = dictionary_join_probe_empty_id(
            inner_outer_cols[i], executor, table_id_to_node_map);
      }
    }
  }
  try {
    join_hash_table->reify(hash_type);
  } catch (const HashJoinFail& e) {
    // HashJoinFail exceptions log an error and trigger a retry with a join loop (if
    // possible)
    join_hash_table->freeHashBufferMemory();
    throw HashJoinFail(std::string("Could not build a 1-to-1 correspondence for columns "
                                   "involved in equijoin | ") +
                       e.what());
  } catch (const ColumnarConversionNotSupported& e) {
    throw HashJoinFail(std::string("Could not build hash tables for equijoin | ") +
                       e.what());
  } catch (const OutOfMemory& e) {
    join_hash_table->freeHashBufferMemory();
    throw HashJoinOutOfMemory(
        std::string("Ran out of memory while building hash tables for equijoin | ") +
        e.what());
  } catch (const JoinHashTableTooBig& e) {
    throw e;
  } catch (const std::exception& e) {
    throw std::runtime_error(
        std::string("Fatal error while attempting to build hash tables for join: ") +
        e.what());
  }
  if (VLOGGING(1)) {
    ts2 = std::chrono::steady_clock::now();
    VLOG(1) << "Built keyed hash table "
            << getHashTypeString(join_hash_table->getHashType()) << " in "
            << std::chrono::duration_cast<std::chrono::milliseconds>(ts2 - ts1).count()
            << " ms";
  }
  return join_hash_table;
}

BaselineJoinHashTable::BaselineJoinHashTable(
    const std::shared_ptr<Analyzer::BinOper> condition,
    const JoinType join_type,
    const std::vector<InputTableInfo>& query_infos,
    const Data_Namespace::MemoryLevel memory_level,
    ColumnCacheMap& column_cache,
    Executor* executor,
    const std::vector<InnerOuter>& inner_outer_pairs,
    const std::vector<InnerOuterStringOpInfos>& col_pairs_string_op_infos,
    const std::set<int>& device_ids,
    const RegisteredQueryHint& query_hints,
    const HashTableBuildDagMap& hashtable_build_dag_map,
    const TableIdToNodeMap& table_id_to_node_map)
    : condition_(condition)
    , join_type_(join_type)
    , query_infos_(query_infos)
    , memory_level_(memory_level)
    , executor_(executor)
    , column_cache_(column_cache)
    , inner_outer_pairs_(inner_outer_pairs)
    , inner_outer_string_op_infos_pairs_(col_pairs_string_op_infos)
    , device_ids_(device_ids)
    , query_hints_(query_hints)
    , needs_dict_translation_(false)
    , hashtable_build_dag_map_(hashtable_build_dag_map)
    , table_id_to_node_map_(table_id_to_node_map)
    , rowid_size_(sizeof(int32_t)) {
  CHECK_GT(device_ids_.size(), 0u);
}

size_t BaselineJoinHashTable::getShardCountForCondition(
    const Analyzer::BinOper* condition,
    const Executor* executor,
    const std::vector<InnerOuter>& inner_outer_pairs) {
  for (const auto& inner_outer_pair : inner_outer_pairs) {
    const auto pair_shard_count = get_shard_count(inner_outer_pair, executor);
    if (pair_shard_count) {
      return pair_shard_count;
    }
  }
  return 0;
}

std::string BaselineJoinHashTable::toString(const ExecutorDeviceType device_type,
                                            const int device_id,
                                            bool raw) const {
  auto buffer = getJoinHashBuffer(device_type, device_id);
  if (!buffer) {
    return "EMPTY";
  }
  auto hash_table = getHashTableForDevice(device_id);
  auto buffer_size = hash_table->getHashTableBufferSize(device_type);
#ifdef HAVE_CUDA
  std::unique_ptr<int8_t[]> buffer_copy;
  if (device_type == ExecutorDeviceType::GPU) {
    buffer_copy = std::make_unique<int8_t[]>(buffer_size);
    auto device_allocator = executor_->getCudaAllocator(device_id);
    CHECK(device_allocator);
    device_allocator->copyFromDevice(
        buffer_copy.get(), buffer, buffer_size, "Baseline join hashtable");
  }
  auto ptr1 = buffer_copy ? buffer_copy.get() : buffer;
#else
  auto ptr1 = buffer;
#endif  // HAVE_CUDA
  auto ptr2 = ptr1 + offsetBufferOff();
  auto ptr3 = ptr1 + countBufferOff();
  auto ptr4 = ptr1 + payloadBufferOff();
  CHECK(hash_table);
  const auto layout = getHashType();
  return HashTable::toString(
      "keyed",
      getHashTypeString(layout),
      getKeyComponentCount() + (layout == HashType::OneToOne ? 1 : 0),
      getKeyComponentWidth(),
      hash_table->getEntryCount(),
      ptr1,
      ptr2,
      ptr3,
      ptr4,
      buffer_size,
      raw);
}

std::set<DecodedJoinHashBufferEntry> BaselineJoinHashTable::toSet(
    const ExecutorDeviceType device_type,
    const int device_id) const {
  auto buffer = getJoinHashBuffer(device_type, device_id);
  auto hash_table = getHashTableForDevice(device_id);
  CHECK(hash_table);
  auto buffer_size = hash_table->getHashTableBufferSize(device_type);
#ifdef HAVE_CUDA
  std::unique_ptr<int8_t[]> buffer_copy;
  if (device_type == ExecutorDeviceType::GPU) {
    buffer_copy = std::make_unique<int8_t[]>(buffer_size);
    auto device_allocator = executor_->getCudaAllocator(device_id);
    CHECK(device_allocator);
    device_allocator->copyFromDevice(
        buffer_copy.get(), buffer, buffer_size, "Baseline join hashtable");
  }
  auto ptr1 = buffer_copy ? buffer_copy.get() : buffer;
#else
  auto ptr1 = buffer;
#endif  // HAVE_CUDA
  auto ptr2 = ptr1 + offsetBufferOff();
  auto ptr3 = ptr1 + countBufferOff();
  auto ptr4 = ptr1 + payloadBufferOff();
  const auto layout = hash_table->getLayout();
  return HashTable::toSet(getKeyComponentCount() + (layout == HashType::OneToOne ? 1 : 0),
                          getKeyComponentWidth(),
                          hash_table->getEntryCount(),
                          ptr1,
                          ptr2,
                          ptr3,
                          ptr4,
                          buffer_size);
}

bool needs_dictionary_translation(
    const std::vector<InnerOuter>& inner_outer_pairs,
    const std::vector<InnerOuterStringOpInfos>& inner_outer_string_op_infos_pairs,
    const Executor* executor,
    const TableIdToNodeMap& table_id_to_node_map) {
  const auto num_col_pairs = inner_outer_pairs.size();
  CHECK_EQ(num_col_pairs, inner_outer_string_op_infos_pairs.size());
  for (size_t col_pair_idx = 0; col_pair_idx < num_col_pairs; ++col_pair_idx) {
    if (needs_dictionary_translation(inner_outer_pairs[col_pair_idx],
                                     inner_outer_string_op_infos_pairs[col_pair_idx],
                                     executor,
                                     table_id_to_node_map)) {
      return true;
    }
  }
  return false;
}

void BaselineJoinHashTable::reify(const HashType preferred_layout) {
  auto timer = DEBUG_TIMER(__func__);

  auto layout = preferred_layout;
  if (condition_->is_bbox_intersect_oper()) {
    CHECK_EQ(inner_outer_pairs_.size(), size_t(1));

    if (inner_outer_pairs_[0].second->get_type_info().is_array()) {
      layout = HashType::ManyToMany;
    } else {
      layout = HashType::OneToMany;
    }
    try {
      reifyWithLayout(layout);
      return;
    } catch (const std::exception& e) {
      VLOG(1) << "Caught exception while building baseline hash table for bounding box "
                 "intersection: "
              << e.what();
      throw;
    }
  }

  // Automatically prefer One-To-Many layouts when string operations are involved as these
  // tend to be cardinality-reducing operations.
  // Todo(todd): Ostensibly only string ops on the rhs/inner expression cause rhs dups and
  // so we may be too conservative here, but validate

  for (const auto& inner_outer_string_op_infos : inner_outer_string_op_infos_pairs_) {
    if (inner_outer_string_op_infos.first.size() ||
        inner_outer_string_op_infos.second.size()) {
      layout = HashType::OneToMany;
      break;
    }
  }

  try {
    reifyWithLayout(layout);
  } catch (const std::exception& e) {
    VLOG(1) << "Caught exception while building baseline hash table: " << e.what();
    // In perfect hash we CHECK that the layout is not OnetoMany here, but for baseline
    // we are catching all exceptions, so should determine if that is safe first
    // before we would CHECK and not throw an exception here
    if (layout == HashType::OneToMany) {
      throw(e);
    }
    freeHashBufferMemory();
    reifyWithLayout(HashType::OneToMany);
  }
}

void BaselineJoinHashTable::reifyWithLayout(const HashType layout) {
  const auto& query_info = get_inner_query_info(getInnerTableId(), query_infos_).info;
  if (query_info.fragments.empty()) {
    return;
  }

  const auto total_entries = get_hash_join_table_slot_count(query_info, memory_level_);

  std::unordered_map<int, std::vector<Fragmenter_Namespace::FragmentInfo>>
      fragments_per_device;
  std::unordered_map<int, ColumnsForDevice> columns_per_device;
  const auto shard_count = shardCount();
  gpu_pair_filter_probes_ = 0;
  if (g_enable_gpu_pair_join_filter && memory_level_ == Data_Namespace::GPU_LEVEL &&
      layout == HashType::OneToOne && !shard_count && !device_ids_.empty() &&
      !query_infos_.empty() && query_infos_.front().table_key.table_id > 0) {
    gpu_pair_filter_probes_ =
        query_infos_.front().info.getNumTuplesUpperBound() / device_ids_.size();
  }
  auto entries_per_device =
      get_entries_per_device(total_entries, shard_count, device_ids_, memory_level_);
  const auto effective_memory_level = getEffectiveMemoryLevel(inner_outer_pairs_);
  // cached hash table lookup logic is similar with perfect join hash table
  // first, prepare fragment lists per device
  std::unordered_map<int, ChunkKey> chunk_key_per_device;
  for (auto device_id : device_ids_) {
    fragments_per_device.emplace(
        device_id,
        shard_count
            ? only_shards_for_device(
                  query_info.fragments, effective_memory_level, device_id, device_ids_)
            : query_info.fragments);
    const auto chunk_key = genChunkKey(fragments_per_device[device_id]);
    // todo (yoonmin): check whether we should prepare chunk_key per device
    auto [it, success] = chunk_key_per_device.emplace(device_id, std::move(chunk_key));
    CHECK(success);
  }

  // prepare per-device cache key
  auto inner_outer_pairs =
      HashJoin::normalizeColumnPairs(condition_.get(), executor_->getTemporaryTables());
  const auto& inner_outer_cols = inner_outer_pairs.first;
  const auto& col_pairs_string_op_infos = inner_outer_pairs.second;
  auto hashtable_access_path_info =
      HashtableRecycler::getHashtableAccessPathInfo(inner_outer_cols,
                                                    col_pairs_string_op_infos,
                                                    condition_->get_optype(),
                                                    join_type_,
                                                    hashtable_build_dag_map_,
                                                    device_ids_,
                                                    shard_count,
                                                    fragments_per_device,
                                                    executor_);
  hashtable_cache_key_ = hashtable_access_path_info.hashed_query_plan_dag;
  hashtable_cache_meta_info_ = hashtable_access_path_info.meta_info;
  table_keys_ = hashtable_access_path_info.table_keys;

  // the actual chunks fetched per device can be different but they constitute the same
  // table in the same db, so we can exploit this to create an alternative table key
  if (table_keys_.empty()) {
    const auto& inner_table_key = getInnerTableId();
    table_keys_ =
        DataRecyclerUtil::getAlternativeTableKeys(chunk_key_per_device, inner_table_key);
  }
  CHECK(!table_keys_.empty());

  if (HashtableRecycler::isInvalidHashTableCacheKey(hashtable_cache_key_) &&
      getInnerTableId().table_id > 0) {
    // sometimes we cannot retrieve query plan dag, so try to recycler cache
    // with the old-passioned cache key if we deal with hashtable of non-temporary table
    for (auto device_id : device_ids_) {
      const auto num_tuples = std::accumulate(fragments_per_device[device_id].begin(),
                                              fragments_per_device[device_id].end(),
                                              size_t(0),
                                              [](const auto& sum, const auto& fragment) {
                                                return sum + fragment.getNumTuples();
                                              });
      AlternativeCacheKeyForBaselineHashJoin cache_key{inner_outer_pairs_,
                                                       inner_outer_string_op_infos_pairs_,
                                                       num_tuples,
                                                       condition_->get_optype(),
                                                       join_type_,
                                                       chunk_key_per_device[device_id]};
      hashtable_cache_key_[device_id] = getAlternativeCacheKey(cache_key);
    }
  }

  // The same SQL operator can now build different physical keys, component by
  // component. Apply the policy to both plan-derived and fallback cache keys.
  if (!dictionary_join_markers_.empty()) {
    for (auto& entry : hashtable_cache_key_) {
      if (entry.second != EMPTY_HASHED_PLAN_DAG_KEY) {
        for (const auto marker : dictionary_join_markers_) {
          boost::hash_combine(entry.second, static_cast<int>(marker));
        }
      }
    }
  }
  if (!mixed_integer_key_widths_.empty()) {
    for (auto& [device, key] : hashtable_cache_key_) {
      if (key != EMPTY_HASHED_PLAN_DAG_KEY) {
        boost::hash_combine(key, std::string_view{"baseline-mixed-integer"});
        boost::hash_range(
            key, mixed_integer_key_widths_.begin(), mixed_integer_key_widths_.end());
      }
    }
  }
  // Equal transient IDs from different query owners need not name equal strings.
  const bool invalid_cache_key =
      !query_local_dictionary_keys_.empty() ||
      HashtableRecycler::isInvalidHashTableCacheKey(hashtable_cache_key_);
  if (!invalid_cache_key) {
    if (!shard_count) {
      hash_table_cache_->addQueryPlanDagForTableKeys(hashtable_cache_key_.begin()->second,
                                                     table_keys_);
    } else {
      std::for_each(hashtable_cache_key_.cbegin(),
                    hashtable_cache_key_.cend(),
                    [this](auto const& kv) {
                      hash_table_cache_->addQueryPlanDagForTableKeys(kv.second,
                                                                     table_keys_);
                    });
    }
  }

  // now, let's try to check whether we have a cached hash table for this join qual
  // todo (yoonmin) : support dictionary proxy cache for join including string op(s)
  if (effective_memory_level == Data_Namespace::CPU_LEVEL) {
    std::unique_lock<std::mutex> str_proxy_translation_lock(str_proxy_translation_mutex_);
    if (str_proxy_translation_maps_.empty()) {
      auto composite_key_info =
          HashJoin::getCompositeKeyInfo(inner_outer_pairs_,
                                        executor_,
                                        inner_outer_string_op_infos_pairs_,
                                        &table_id_to_node_map_);
      for (size_t i = 0; i < query_local_dictionary_keys_.size(); ++i) {
        auto& local = query_local_dictionary_keys_[i];
        const auto* src = static_cast<const StringDictionaryProxy*>(
            composite_key_info.sd_inner_proxy_per_key[i]);
        const auto* dst = static_cast<const StringDictionaryProxy*>(
            composite_key_info.sd_outer_proxy_per_key[i]);
        if (local.probe_empty_id == StringDictionary::INVALID_STR_ID || !src || !dst) {
          continue;
        }
        // An earlier map for the same dictionaries may predate materialization
        // or the new empty ID. Snapshot these keys after both domains are ready.
        local.translation = std::make_unique<StringDictionaryProxy::IdMap>(
            src->buildIntersectionTranslationMapToOtherProxy(dst, {}));
        composite_key_info.sd_inner_proxy_per_key[i] = nullptr;
        composite_key_info.sd_outer_proxy_per_key[i] = nullptr;
      }
      str_proxy_translation_maps_ = HashJoin::translateCompositeStrDictProxies(
          composite_key_info, inner_outer_string_op_infos_pairs_, executor_);
      CHECK_EQ(str_proxy_translation_maps_.size(), inner_outer_pairs_.size());
      for (size_t i = 0; i < query_local_dictionary_keys_.size(); ++i) {
        if (const auto* map = query_local_dictionary_keys_[i].translation.get()) {
          str_proxy_translation_maps_[i] = map;
        }
      }
    }
  }

  auto allow_hashtable_recycling =
      HashtableRecycler::isSafeToCacheHashtable(table_id_to_node_map_,
                                                needs_dict_translation_,
                                                inner_outer_string_op_infos_pairs_,
                                                getInnerTableId(inner_outer_pairs_));
  bool has_invalid_cached_hash_table = false;
  const auto allow_full_cpu_hashtable_recycling =
      allow_hashtable_recycling && getInnerTableId(inner_outer_pairs_).table_id >= 0;
  if (effective_memory_level == Data_Namespace::CPU_LEVEL &&
      HashJoin::canAccessHashTable(
          allow_full_cpu_hashtable_recycling, invalid_cache_key, join_type_)) {
    // build a hash table on CPU, and we have a chance to recycle the cached one if
    // available
    for (auto device_id : device_ids_) {
      auto hash_table =
          initHashTableOnCpuFromCache(hashtable_cache_key_[device_id],
                                      CacheItemType::BASELINE_HT,
                                      DataRecyclerUtil::CPU_DEVICE_IDENTIFIER);
      if (hash_table) {
        moveHashTableForDevice(std::move(hash_table), device_id);
      } else {
        has_invalid_cached_hash_table = true;
        break;
      }
    }

    if (has_invalid_cached_hash_table) {
      clearHashTableForDevice();
    } else {
      if (memory_level_ == Data_Namespace::GPU_LEVEL) {
#ifdef HAVE_CUDA
        for (auto device_id : device_ids_) {
          auto hash_table = getHashTableForDevice(device_id);
          auto cpu_hash_table = std::dynamic_pointer_cast<BaselineHashTable>(hash_table);
          if (cpu_hash_table->getEntryCount()) {
            copyCpuHashTableToGpu(cpu_hash_table, device_id);
          }
        }
#else
        UNREACHABLE();
#endif
      }
      return;
    }
  }

  // we have no cached hash table for this qual
  // so, start building the hash table by fetching columns for devices
  const auto fetch_columns = [this, &fragments_per_device](const int device_id) {
    DeviceAllocator* device_allocator{nullptr};
    if (memory_level_ == Data_Namespace::MemoryLevel::GPU_LEVEL) {
      device_allocator = executor_->getCudaAllocator(device_id);
      CHECK(device_allocator);
    }
    return fetchColumnsForDevice(
        fragments_per_device.at(device_id), device_id, device_allocator);
  };
  if (device_ids_.size() == 1 ||
      !can_fetch_join_columns_in_parallel(getInnerTableId(), effective_memory_level)) {
    for (const auto device_id : device_ids_) {
      columns_per_device.emplace(device_id, fetch_columns(device_id));
    }
  } else {
    std::vector<std::future<std::pair<int, ColumnsForDevice>>> column_fetch_threads;
    column_fetch_threads.reserve(device_ids_.size());
    const auto parent_thread_local_ids = logger::thread_local_ids();
    for (auto device_id : device_ids_) {
      column_fetch_threads.push_back(std::async(
          std::launch::async, [device_id, &fetch_columns, parent_thread_local_ids] {
            logger::LocalIdsScopeGuard lisg = parent_thread_local_ids.setNewThreadId();
            DEBUG_TIMER_NEW_THREAD(parent_thread_local_ids.thread_id_);
            return std::make_pair(device_id, fetch_columns(device_id));
          }));
    }
    for (auto& column_fetch_thread : column_fetch_threads) {
      column_fetch_thread.wait();
    }
    for (auto& column_fetch_thread : column_fetch_threads) {
      auto [device_id, columns_for_device] = column_fetch_thread.get();
      const auto inserted =
          columns_per_device.emplace(device_id, std::move(columns_for_device)).second;
      CHECK(inserted);
    }
  }

  auto hashtable_layout_type = layout;
  if (hashtable_layout_type == HashType::OneToMany) {
    CHECK(!columns_per_device.begin()->second.join_columns.empty());
    size_t tuple_count;
    std::tie(tuple_count, std::ignore) = approximateTupleCount(columns_per_device);
    const auto entry_count = 2 * std::max(tuple_count, size_t(1));
    // reset entries per device with one to many info
    entries_per_device =
        get_entries_per_device(entry_count, shard_count, device_ids_, memory_level_);
  }
  std::vector<std::future<void>> init_threads;
  for (auto device_id : device_ids_) {
    BaselineHashTableEntryInfo hash_table_entry_info(
        entries_per_device,
        columns_per_device[device_id].join_columns.front().num_elems,
        rowid_size_,
        getKeyComponentCount(),
        getKeyComponentWidth(),
        hashtable_layout_type,
        join_type_ == JoinType::WINDOW_FUNCTION_FRAMING);
    init_threads.push_back(std::async(std::launch::async,
                                      &BaselineJoinHashTable::reifyForDevice,
                                      this,
                                      columns_per_device[device_id],
                                      hashtable_layout_type,
                                      device_id,
                                      hash_table_entry_info,
                                      logger::thread_local_ids()));
  }
  for (auto& init_thread : init_threads) {
    init_thread.wait();
  }
  for (auto& init_thread : init_threads) {
    init_thread.get();
  }
}

std::pair<size_t, size_t> BaselineJoinHashTable::approximateTupleCount(
    const std::unordered_map<int, ColumnsForDevice>& columns_per_device) const {
  const auto effective_memory_level = getEffectiveMemoryLevel(inner_outer_pairs_);
  CountDistinctDescriptor count_distinct_desc{
      CountDistinctImplType::Bitmap,
      0,
      0,
      11,
      true,
      effective_memory_level == Data_Namespace::MemoryLevel::GPU_LEVEL
          ? ExecutorDeviceType::GPU
          : ExecutorDeviceType::CPU,
      1};
  const auto padded_size_bytes = count_distinct_desc.bitmapPaddedSizeBytes();

  CHECK(!columns_per_device.empty() &&
        !columns_per_device.begin()->second.join_columns.empty());

  if (effective_memory_level == Data_Namespace::MemoryLevel::CPU_LEVEL) {
    int thread_count = cpu_threads();
    std::vector<uint8_t> hll_buffer_all_cpus(thread_count * padded_size_bytes);
    auto hll_result = &hll_buffer_all_cpus[0];

    approximate_distinct_tuples(hll_result,
                                count_distinct_desc.bitmap_sz_bits,
                                padded_size_bytes,
                                columns_per_device.begin()->second.join_columns,
                                columns_per_device.begin()->second.join_column_types,
                                thread_count);
    for (int i = 1; i < thread_count; ++i) {
      hll_unify(hll_result,
                hll_result + i * padded_size_bytes,
                size_t(1) << count_distinct_desc.bitmap_sz_bits);
    }
    return std::make_pair(hll_size(hll_result, count_distinct_desc.bitmap_sz_bits), 0);
  }
#ifdef HAVE_CUDA
  std::unordered_map<int, std::vector<uint8_t>> host_hll_buffers;
  for (auto device_id : device_ids_) {
    std::vector<uint8_t> host_hll_buffer;
    host_hll_buffer.resize(count_distinct_desc.bitmapPaddedSizeBytes());
    host_hll_buffers.emplace(device_id, std::move(host_hll_buffer));
  }
  std::vector<std::future<void>> approximate_distinct_device_threads;
  for (auto device_id : device_ids_) {
    approximate_distinct_device_threads.emplace_back(std::async(
        std::launch::async,
        [this, device_id, &columns_per_device, &count_distinct_desc, &host_hll_buffers] {
          auto device_allocator = executor_->getCudaAllocator(device_id);
          CHECK(device_allocator);
          auto cuda_stream = executor_->getCudaStream(device_id);
          auto device_hll_buffer =
              device_allocator->alloc(count_distinct_desc.bitmapPaddedSizeBytes());
          device_allocator->zeroDeviceMem(device_hll_buffer,
                                          count_distinct_desc.bitmapPaddedSizeBytes());
          auto& columns_for_device = columns_per_device.at(device_id);
          auto join_columns_gpu = transfer_vector_of_flat_objects_to_gpu(
              columns_for_device.join_columns,
              *device_allocator,
              "Baseline hash join input join column(s)");
          auto join_column_types_gpu = transfer_vector_of_flat_objects_to_gpu(
              columns_for_device.join_column_types,
              *device_allocator,
              "Baseline hash join input join column type(s)");
          const auto key_handler =
              GenericKeyHandler(columns_for_device.join_columns.size(),
                                true,
                                join_columns_gpu,
                                join_column_types_gpu,
                                nullptr,
                                nullptr,
                                nullptr);
          const auto key_handler_gpu = transfer_flat_object_to_gpu(
              key_handler, *device_allocator, "Baseline hash join key handler");
          approximate_distinct_tuples_on_device(
              reinterpret_cast<uint8_t*>(device_hll_buffer),
              count_distinct_desc.bitmap_sz_bits,
              key_handler_gpu,
              columns_for_device.join_columns[0].num_elems,
              cuda_stream);

          auto& host_hll_buffer = host_hll_buffers[device_id];
          device_allocator->copyFromDevice(&host_hll_buffer[0],
                                           device_hll_buffer,
                                           count_distinct_desc.bitmapPaddedSizeBytes(),
                                           "HyperLogLog buffer");
        }));
  }
  for (auto& child : approximate_distinct_device_threads) {
    child.get();
  }
  CHECK_EQ(Data_Namespace::MemoryLevel::GPU_LEVEL, effective_memory_level);
  auto it = device_ids_.begin();
  auto& result_hll_buffer = host_hll_buffers[*it];
  auto hll_result = reinterpret_cast<int32_t*>(&result_hll_buffer[*it]);
  it++;
  for (; it != device_ids_.end(); it++) {
    auto& host_hll_buffer = host_hll_buffers[*it];
    hll_unify(hll_result,
              reinterpret_cast<int32_t*>(&host_hll_buffer[0]),
              size_t(1) << count_distinct_desc.bitmap_sz_bits);
  }
  return std::make_pair(hll_size(hll_result, count_distinct_desc.bitmap_sz_bits), 0);
#else
  UNREACHABLE();
  return {0, 0};
#endif  // HAVE_CUDA
}

ColumnsForDevice BaselineJoinHashTable::fetchColumnsForDevice(
    const std::vector<Fragmenter_Namespace::FragmentInfo>& fragments,
    const int device_id,
    DeviceAllocator* dev_buff_owner) {
  const auto effective_memory_level =
      get_effective_memory_level(memory_level_, needs_dict_translation_);

  std::vector<JoinColumn> join_columns;
  std::vector<std::shared_ptr<Chunk_NS::Chunk>> chunks_owner;
  std::vector<JoinColumnTypeInfo> join_column_types;
  std::vector<JoinBucketInfo> join_bucket_info;
  std::vector<std::shared_ptr<void>> malloc_owner;
  for (const auto& inner_outer_pair : inner_outer_pairs_) {
    const auto inner_col = inner_outer_pair.first;
    const auto inner_cd = get_column_descriptor_maybe(inner_col->getColumnKey());
    if (inner_cd && inner_cd->isVirtualCol) {
      throw FailedToJoinOnVirtualColumn();
    }
    join_columns.emplace_back(fetchJoinColumn(inner_col,
                                              fragments,
                                              effective_memory_level,
                                              device_id,
                                              chunks_owner,
                                              dev_buff_owner,
                                              malloc_owner,
                                              executor_,
                                              &column_cache_));
    const auto& ti = inner_col->get_type_info();
    const auto marker = dictionary_join_markers_.empty()
                            ? DictionaryJoinMarker::Default
                            : dictionary_join_markers_[join_column_types.size()];
    const auto physical_null = inline_fixed_encoding_null_val(ti);
    // A stored empty is either the shared raw key or a value in the probe proxy.
    // A logical build must skip SQL NULL, even for BW_EQ against a NOT NULL key.
    const bool use_probe_empty = marker == DictionaryJoinMarker::StoredBuildLogicalProbe;
    const bool match_marker = marker == DictionaryJoinMarker::MatchEmpty ||
                              use_probe_empty ||
                              (marker == DictionaryJoinMarker::Default && isBitwiseEq());
    auto translated_null = physical_null;
    if (use_probe_empty) {
      translated_null =
          query_local_dictionary_keys_[join_column_types.size()].probe_empty_id;
    } else if (marker == DictionaryJoinMarker::MatchEmpty) {
      translated_null = NULL_INT;
    } else if (match_marker && !mixed_integer_key_widths_.empty() &&
               mixed_integer_key_widths_[join_column_types.size()]) {
      translated_null =
          mixed_integer_key_null(mixed_integer_key_widths_[join_column_types.size()]);
    }
    join_column_types.emplace_back(JoinColumnTypeInfo{static_cast<size_t>(ti.get_size()),
                                                      0,
                                                      0,
                                                      physical_null,
                                                      match_marker,
                                                      translated_null,
                                                      get_join_column_type_kind(ti)});
  }
  return {join_columns, join_column_types, chunks_owner, join_bucket_info, malloc_owner};
}

void BaselineJoinHashTable::reifyForDevice(
    const ColumnsForDevice& columns_for_device,
    const HashType layout,
    const int device_id,
    const BaselineHashTableEntryInfo hash_table_entries_info,
    const logger::ThreadLocalIds parent_thread_local_ids) {
  logger::LocalIdsScopeGuard lisg = parent_thread_local_ids.setNewThreadId();
  DEBUG_TIMER_NEW_THREAD(parent_thread_local_ids.thread_id_);
  const auto effective_memory_level =
      get_effective_memory_level(memory_level_, needs_dict_translation_);
  const auto err = initHashTableForDevice(columns_for_device.join_columns,
                                          columns_for_device.join_column_types,
                                          columns_for_device.join_buckets,
                                          layout,
                                          effective_memory_level,
                                          hash_table_entries_info,
                                          device_id);
  if (err) {
    throw HashJoinFail(
        std::string("Unrecognized error when initializing baseline hash table (") +
        std::to_string(err) + std::string(")"));
  }
}

size_t BaselineJoinHashTable::shardCount() const {
  if (memory_level_ != Data_Namespace::GPU_LEVEL) {
    return 0;
  }
  return BaselineJoinHashTable::getShardCountForCondition(
      condition_.get(), executor_, inner_outer_pairs_);
}

size_t BaselineJoinHashTable::getKeyComponentWidth() const {
  // todo: relax the assumption that all keys have the same width
  // (i.e., 3 join keys having different integer types: (smallint, int, bigint)
  // current: 3 * 8 = 24 bytes / ideal: 2 + 4 + 8 = 14 bytes)
  if (std::find(mixed_integer_key_widths_.begin(), mixed_integer_key_widths_.end(), 8) !=
      mixed_integer_key_widths_.end()) {
    return 8;
  }
  for (const auto& inner_outer_pair : inner_outer_pairs_) {
    const auto inner_col = inner_outer_pair.first;
    const auto& inner_col_ti = inner_col->get_type_info();
    if (inner_col_ti.get_logical_size() > 4) {
      CHECK_EQ(8, inner_col_ti.get_logical_size());
      return 8;
    }
  }
  return 4;
}

size_t BaselineJoinHashTable::getKeyComponentCount() const {
  return inner_outer_pairs_.size();
}

Data_Namespace::MemoryLevel BaselineJoinHashTable::getEffectiveMemoryLevel(
    const std::vector<InnerOuter>& inner_outer_pairs) const {
  if (needs_dictionary_translation(inner_outer_pairs,
                                   inner_outer_string_op_infos_pairs_,
                                   executor_,
                                   table_id_to_node_map_)) {
    needs_dict_translation_ = true;
    return Data_Namespace::CPU_LEVEL;
  }
  return memory_level_;
}

void BaselineJoinHashTable::copyCpuHashTableToGpu(
    std::shared_ptr<BaselineHashTable>& cpu_hash_table,
    const int device_id) {
  BaselineJoinHashTableBuilder builder(gpu_pair_filter_probes_);

  builder.allocateDeviceMemory(
      cpu_hash_table->getHashTableEntryInfo(), device_id, executor_, query_hints_);
  auto gpu_target_hash_table = builder.getHashTable();
  CHECK(gpu_target_hash_table);
  const auto gpu_buff = gpu_target_hash_table->getGpuBuffer();
  if (gpu_buff) {
    auto device_allocator = executor_->getCudaAllocator(device_id);
    CHECK(device_allocator);
    device_allocator->copyToDevice(
        gpu_buff,
        cpu_hash_table->getCpuBuffer(),
        cpu_hash_table->getHashTableBufferSize(ExecutorDeviceType::CPU),
        "Baseline join hashtable");
  }
  replaceHashTableForDevice(std::move(gpu_target_hash_table), device_id);
}

StrProxyTranslationMapsPtrsAndOffsets decomposeStrDictTranslationMaps(
    const std::vector<const StringDictionaryProxy::IdMap*>& str_proxy_translation_maps) {
  StrProxyTranslationMapsPtrsAndOffsets translation_map_ptrs_and_offsets;
  const size_t num_translation_maps = str_proxy_translation_maps.size();
  translation_map_ptrs_and_offsets.maps.reserve(num_translation_maps);
  translation_map_ptrs_and_offsets.min_inner_elems.reserve(num_translation_maps);
  translation_map_ptrs_and_offsets.max_inner_elems.reserve(num_translation_maps);
  for (const auto& str_proxy_translation_map : str_proxy_translation_maps) {
    if (str_proxy_translation_map) {
      translation_map_ptrs_and_offsets.maps.emplace_back(
          str_proxy_translation_map->data());
      translation_map_ptrs_and_offsets.min_inner_elems.emplace_back(
          str_proxy_translation_map->domainStart());
      translation_map_ptrs_and_offsets.max_inner_elems.emplace_back(
          str_proxy_translation_map->domainEnd());
    } else {
      // dummy values
      translation_map_ptrs_and_offsets.maps.emplace_back(nullptr);
      translation_map_ptrs_and_offsets.min_inner_elems.emplace_back(0);
      translation_map_ptrs_and_offsets.max_inner_elems.emplace_back(0);
    }
  }
  return translation_map_ptrs_and_offsets;
}

int BaselineJoinHashTable::initHashTableForDevice(
    const std::vector<JoinColumn>& join_columns,
    const std::vector<JoinColumnTypeInfo>& join_column_types,
    const std::vector<JoinBucketInfo>& join_bucket_info,
    const HashType layout,
    const Data_Namespace::MemoryLevel effective_memory_level,
    const BaselineHashTableEntryInfo hash_table_entry_info,
    const int device_id) {
  auto timer = DEBUG_TIMER(__func__);
  const auto key_component_count = getKeyComponentCount();
  int err = 0;
  decltype(std::chrono::steady_clock::now()) ts1, ts2;
  ts1 = std::chrono::steady_clock::now();
  auto allow_hashtable_recycling =
      query_local_dictionary_keys_.empty() &&
      HashtableRecycler::isSafeToCacheHashtable(table_id_to_node_map_,
                                                needs_dict_translation_,
                                                inner_outer_string_op_infos_pairs_,
                                                getInnerTableId(inner_outer_pairs_));
  if (effective_memory_level == Data_Namespace::CPU_LEVEL) {
    std::lock_guard<std::mutex> cpu_hash_table_buff_lock(cpu_hash_table_buff_mutex_);

    const auto composite_key_info =
        HashJoin::getCompositeKeyInfo(inner_outer_pairs_,
                                      executor_,
                                      inner_outer_string_op_infos_pairs_,
                                      &table_id_to_node_map_);

    CHECK(!join_columns.empty());

    if (memory_level_ == Data_Namespace::MemoryLevel::CPU_LEVEL) {
      CHECK_EQ(device_id, 0);
    }
    std::shared_ptr<HashTable> hash_table{nullptr};
    const auto str_proxy_translation_map_ptrs_and_offsets =
        decomposeStrDictTranslationMaps(str_proxy_translation_maps_);
    BaselineJoinHashTableBuilder builder;

    const auto key_handler =
        GenericKeyHandler(key_component_count,
                          true,
                          &join_columns[0],
                          &join_column_types[0],
                          &str_proxy_translation_map_ptrs_and_offsets.maps[0],
                          &str_proxy_translation_map_ptrs_and_offsets.min_inner_elems[0],
                          &str_proxy_translation_map_ptrs_and_offsets.max_inner_elems[0]);
    err = builder.initHashTableOnCpu(&key_handler,
                                     composite_key_info,
                                     join_columns,
                                     join_column_types,
                                     join_bucket_info,
                                     str_proxy_translation_map_ptrs_and_offsets,
                                     hash_table_entry_info,
                                     join_type_,
                                     executor_,
                                     query_hints_);
    moveHashTableForDevice(builder.getHashTable(), device_id);
    ts2 = std::chrono::steady_clock::now();
    auto hashtable_build_time =
        std::chrono::duration_cast<std::chrono::milliseconds>(ts2 - ts1).count();
    hash_table = getHashTableForDevice(device_id);
    const auto allow_full_cpu_hashtable_recycling =
        allow_hashtable_recycling && getInnerTableId(inner_outer_pairs_).table_id >= 0;
    if (!err && allow_full_cpu_hashtable_recycling &&
        hash_table->getHashTableBufferSize(ExecutorDeviceType::CPU) > 0) {
      // add ht-related items to cache iff we have a valid hashtable
      putHashTableOnCpuToCache(hashtable_cache_key_[device_id],
                               CacheItemType::BASELINE_HT,
                               hash_table,
                               DataRecyclerUtil::CPU_DEVICE_IDENTIFIER,
                               hashtable_build_time);

      hash_table_layout_cache_->putItemToCache(hashtable_cache_key_[device_id],
                                               hash_table->getLayout(),
                                               CacheItemType::HT_HASHING_SCHEME,
                                               DataRecyclerUtil::CPU_DEVICE_IDENTIFIER,
                                               0,
                                               0,
                                               {});
    }
    // Transfer the hash table on the GPU if we've only built it on CPU
    // but the query runs on GPU (join on dictionary encoded columns).
    // Don't transfer the buffer if there was an error since we'll bail anyway.
    if (memory_level_ == Data_Namespace::GPU_LEVEL && !err) {
#ifdef HAVE_CUDA
      auto cpu_hash_table = std::dynamic_pointer_cast<BaselineHashTable>(hash_table);
      if (cpu_hash_table->getEntryCount()) {
        copyCpuHashTableToGpu(cpu_hash_table, device_id);
      }
#else
      CHECK(false);
#endif
    }
  } else {
#ifdef HAVE_CUDA
    BaselineJoinHashTableBuilder builder(gpu_pair_filter_probes_);
    auto device_allocator = executor_->getCudaAllocator(device_id);
    CHECK(device_allocator);
    auto join_column_types_gpu = transfer_vector_of_flat_objects_to_gpu(
        join_column_types,
        *device_allocator,
        "Baseline hash join input join column type(s)");
    auto join_columns_gpu = transfer_vector_of_flat_objects_to_gpu(
        join_columns, *device_allocator, "Baseline hash join input column(s)");
    const auto key_handler = GenericKeyHandler(key_component_count,
                                               true,
                                               join_columns_gpu,
                                               join_column_types_gpu,
                                               nullptr,
                                               nullptr,
                                               nullptr);

    err = builder.initHashTableOnGpu(&key_handler,
                                     join_columns,
                                     join_type_,
                                     hash_table_entry_info,
                                     device_id,
                                     executor_,
                                     query_hints_);
    moveHashTableForDevice(builder.getHashTable(), device_id);
    std::shared_ptr<HashTable> hash_table = getHashTableForDevice(device_id);
    if (!err && allow_hashtable_recycling) {
      // add layout to cache iff we have a valid hashtable
      hash_table_layout_cache_->putItemToCache(hashtable_cache_key_[device_id],
                                               hash_table->getLayout(),
                                               CacheItemType::HT_HASHING_SCHEME,
                                               DataRecyclerUtil::CPU_DEVICE_IDENTIFIER,
                                               0,
                                               0,
                                               {});
    }
#else
    UNREACHABLE();
#endif
  }
  return err;
}

#define LL_CONTEXT executor_->cgen_state_->context_
#define LL_BUILDER executor_->cgen_state_->ir_builder_
#define LL_INT(v) executor_->cgen_state_->llInt(v)
#define LL_FP(v) executor_->cgen_state_->llFp(v)
#define ROW_FUNC executor_->cgen_state_->row_func_

#ifdef HAVE_CUDA
namespace {
uint32_t build_pair_filters(Executor* executor,
                            const BaselineJoinHashTable& join,
                            size_t slots) {
  const auto& devices = executor->getAvailableDevicesToProcessQuery();
  // All devices share one generated function. A single failed reservation
  // must disable filtering everywhere, without reading any uninitialized tail.
  uint32_t words = 0;
  for (auto d : devices) {
    const auto table =
        std::dynamic_pointer_cast<BaselineHashTable>(join.getHashTableForDevice(d));
    if (!table || !table->getGpuBuffer() || table->getEntryCount() != slots ||
        !table->gpuPairFilterWords() || (words && words != table->gpuPairFilterWords())) {
      return 0;
    }
    words = table->gpuPairFilterWords();
  }

  CUcontext previous;
  checkCudaErrors(cuCtxGetCurrent(&previous));
  ScopeGuard restore = [previous] {
    if (const auto status = cuCtxSetCurrent(previous); status != CUDA_SUCCESS) {
      LOG(ERROR) << "Could not restore CUDA context: " << CudaErrorLog{status};
    }
  };
  for (auto d : devices) {
    executor->getDataMgr()->getCudaMgr()->setContext(d);
    gpu_pair_filter::build(join.getHashTableForDevice(d)->getGpuBuffer(),
                           slots,
                           words,
                           executor->getCudaStream(d));
  }
  return words;
}

llvm::Value* may_match_pair(llvm::IRBuilder<>& b,
                            llvm::Value* address,
                            llvm::Value* keys,
                            uint32_t word_count) {
  const auto load = [&](int i) {
    return b.CreateLoad(b.getInt64Ty(), b.CreateGEP(b.getInt64Ty(), keys, b.getInt32(i)));
  };
  const auto fold = [&](llvm::Value* value, uint32_t factor) {
    const auto folded = b.CreateXor(value, b.CreateLShr(value, 32));
    return b.CreateMul(b.CreateTrunc(folded, b.getInt32Ty()), b.getInt32(factor));
  };
  // Match build_pair_filter. A set bit can be a collision, never a hit.
  const auto first = load(0);
  const auto hash = b.CreateXor(fold(first, gpu_pair_filter::kFirst),
                                fold(load(1), gpu_pair_filter::kSecond));
  const auto offset = b.CreateAnd(b.CreateLShr(hash, gpu_pair_filter::kWordShift),
                                  b.getInt32(word_count - 1));
  const auto bit =
      b.CreateAnd(b.CreateLShr(hash, gpu_pair_filter::kBitShift), b.getInt32(31));
  const auto mask = b.CreatePointerCast(address, b.getInt32Ty()->getPointerTo());
  const auto word =
      b.CreateLoad(b.getInt32Ty(), b.CreateGEP(b.getInt32Ty(), mask, offset));
  const auto hit = b.CreateAnd(word, b.CreateShl(b.getInt32(1), bit));
  // The exact lookup compares both words before testing for an empty slot.
  return b.CreateOr(b.CreateICmpEQ(first, b.getInt64(EMPTY_KEY_64)),
                    b.CreateICmpNE(hit, b.getInt32(0)));
}
}  // namespace
#endif

llvm::Value* BaselineJoinHashTable::codegenSlot(const CompilationOptions& co,
                                                const size_t index) {
  AUTOMATIC_IR_METADATA(executor_->cgen_state_.get());
  CHECK(getHashType() == HashType::OneToOne);
  const auto key_component_width = getKeyComponentWidth();
  CHECK(key_component_width == 4 || key_component_width == 8);
  auto key_buff_lv = codegenKey(co);
  const auto hash_ptr = hashPtr(index);
  const auto key_ptr_lv =
      LL_BUILDER.CreatePointerCast(key_buff_lv, llvm::Type::getInt8PtrTy(LL_CONTEXT));
  const auto key_size_lv = LL_INT(getKeyComponentCount() * key_component_width);
  const auto hash_table = getAnyHashTableForDevice();
  llvm::BasicBlock* miss = nullptr;
  llvm::BasicBlock* done = nullptr;
#ifdef HAVE_CUDA
  if (gpu_pair_filter_probes_ && co.device_type == ExecutorDeviceType::GPU &&
      key_component_width == 8 && getKeyComponentCount() == 2 &&
      device_ids_ == executor_->getAvailableDevicesToProcessQuery()) {
    const auto slots = hash_table->getEntryCount();
    if (const auto words = build_pair_filters(executor_, *this, slots)) {
      auto& b = LL_BUILDER;
      auto* address =
          b.CreateConstGEP1_64(b.getInt8Ty(), hash_ptr, slots * 3 * sizeof(int64_t));
      auto* maybe = may_match_pair(b, address, key_buff_lv, words);
      miss = b.GetInsertBlock();
      auto* probe = llvm::BasicBlock::Create(LL_CONTEXT, "pair_probe", miss->getParent());
      done = llvm::BasicBlock::Create(LL_CONTEXT, "pair_result", miss->getParent());
      b.CreateCondBr(maybe, probe, done);
      b.SetInsertPoint(probe);
    }
  }
#endif
  auto* slot = executor_->cgen_state_->emitExternalCall(
      "baseline_hash_join_idx_" + std::to_string(key_component_width * 8),
      get_int_type(64, LL_CONTEXT),
      {hash_ptr, key_ptr_lv, key_size_lv, LL_INT(hash_table->getEntryCount())});
  if (!done) {
    return slot;
  }
  auto* exact = LL_BUILDER.GetInsertBlock();
  LL_BUILDER.CreateBr(done);
  LL_BUILDER.SetInsertPoint(done);
  auto* result = LL_BUILDER.CreatePHI(LL_BUILDER.getInt64Ty(), 2);
  result->addIncoming(LL_BUILDER.getInt64(-2), miss);  // kNotPresent
  result->addIncoming(slot, exact);
  return result;
}

HashJoinMatchingSet BaselineJoinHashTable::codegenMatchingSet(
    const CompilationOptions& co,
    const size_t index) {
  AUTOMATIC_IR_METADATA(executor_->cgen_state_.get());
  const auto hash_table = getAnyHashTableForDevice();
  const auto key_component_width = getKeyComponentWidth();
  CHECK(key_component_width == 4 || key_component_width == 8);
  auto key_buff_lv = codegenKey(co);
  CHECK(getHashType() == HashType::OneToMany);
  auto hash_ptr = HashJoin::codegenHashTableLoad(index, executor_);
  const auto composite_dict_ptr_type =
      llvm::Type::getIntNPtrTy(LL_CONTEXT, key_component_width * 8);
  const auto composite_key_dict =
      hash_ptr->getType()->isPointerTy()
          ? LL_BUILDER.CreatePointerCast(hash_ptr, composite_dict_ptr_type)
          : LL_BUILDER.CreateIntToPtr(hash_ptr, composite_dict_ptr_type);
  const auto key_component_count = getKeyComponentCount();
  const auto key = executor_->cgen_state_->emitExternalCall(
      "get_composite_key_index_" + std::to_string(key_component_width * 8),
      get_int_type(64, LL_CONTEXT),
      {key_buff_lv,
       LL_INT(key_component_count),
       composite_key_dict,
       LL_INT(hash_table->getEntryCount())});
  auto one_to_many_ptr = hash_ptr;
  if (one_to_many_ptr->getType()->isPointerTy()) {
    one_to_many_ptr =
        LL_BUILDER.CreatePtrToInt(hash_ptr, llvm::Type::getInt64Ty(LL_CONTEXT));
  } else {
    CHECK(one_to_many_ptr->getType()->isIntegerTy(64));
  }
  const auto composite_key_dict_size = offsetBufferOff();
  one_to_many_ptr =
      LL_BUILDER.CreateAdd(one_to_many_ptr, LL_INT(composite_key_dict_size));
  return HashJoin::codegenMatchingSet(
      {one_to_many_ptr, key, LL_INT(int64_t(0)), LL_INT(hash_table->getEntryCount() - 1)},
      false,
      false,
      false,
      getComponentBufferSize(),
      executor_);
}

size_t BaselineJoinHashTable::offsetBufferOff() const noexcept {
  return getKeyBufferSize();
}

size_t BaselineJoinHashTable::countBufferOff() const noexcept {
  if (layoutRequiresAdditionalBuffers(getHashType())) {
    return offsetBufferOff() + getComponentBufferSize();
  } else {
    return getKeyBufferSize();
  }
}

size_t BaselineJoinHashTable::payloadBufferOff() const noexcept {
  if (layoutRequiresAdditionalBuffers(getHashType())) {
    return countBufferOff() + getComponentBufferSize();
  } else {
    return getKeyBufferSize();
  }
}

size_t BaselineJoinHashTable::getKeyBufferSize() const noexcept {
  const auto key_component_width = getKeyComponentWidth();
  CHECK(key_component_width == 4 || key_component_width == 8);
  const auto key_component_count = getKeyComponentCount();
  const auto hash_table = getAnyHashTableForDevice();
  if (layoutRequiresAdditionalBuffers(hash_table->getLayout())) {
    return hash_table->getEntryCount() * key_component_count * key_component_width;
  } else {
    return hash_table->getEntryCount() * (key_component_count + 1) * key_component_width;
  }
}

size_t BaselineJoinHashTable::getComponentBufferSize() const noexcept {
  const auto hash_table = getAnyHashTableForDevice();
  return hash_table->getEntryCount() * sizeof(int32_t);
}

llvm::Value* BaselineJoinHashTable::codegenKey(const CompilationOptions& co) {
  AUTOMATIC_IR_METADATA(executor_->cgen_state_.get());
  const auto key_component_width = getKeyComponentWidth();
  CHECK(key_component_width == 4 || key_component_width == 8);
  const auto key_size_lv = LL_INT(getKeyComponentCount() * key_component_width);
  llvm::Value* key_buff_lv{nullptr};
  switch (key_component_width) {
    case 4:
      key_buff_lv =
          LL_BUILDER.CreateAlloca(llvm::Type::getInt32Ty(LL_CONTEXT), key_size_lv);
      break;
    case 8:
      key_buff_lv =
          LL_BUILDER.CreateAlloca(llvm::Type::getInt64Ty(LL_CONTEXT), key_size_lv);
      break;
    default:
      CHECK(false);
  }

  CodeGenerator code_generator(executor_);
  for (size_t i = 0; i < getKeyComponentCount(); ++i) {
    const auto key_comp_dest_lv = LL_BUILDER.CreateGEP(
        key_buff_lv->getType()->getScalarType()->getPointerElementType(),
        key_buff_lv,
        LL_INT(i));
    const auto& inner_outer_pair = inner_outer_pairs_[i];
    const auto outer_col = inner_outer_pair.second;
    const auto key_col_var = dynamic_cast<const Analyzer::ColumnVar*>(outer_col);
    const auto val_col_var =
        dynamic_cast<const Analyzer::ColumnVar*>(inner_outer_pair.first);
    if (key_col_var && val_col_var &&
        self_join_not_covered_by_left_deep_tree(
            key_col_var,
            val_col_var,
            get_max_rte_scan_table(executor_->cgen_state_->scan_idx_to_hash_pos_))) {
      throw std::runtime_error(
          "Query execution fails because the query contains not supported self-join "
          "pattern. We suspect the query requires multiple left-deep join tree due to "
          "the join condition of the self-join and is not supported for now. Please "
          "consider rewriting table order in "
          "FROM clause.");
    }
    auto key_lv = HashJoin::codegenColOrStringOper(
        outer_col, inner_outer_string_op_infos_pairs_[i].second, code_generator, co);
    const auto key_type = get_int_type(key_component_width * 8, LL_CONTEXT);
    if (!key_lv->getType()->isIntegerTy() ||
        key_lv->getType()->getIntegerBitWidth() > key_type->getIntegerBitWidth()) {
      throw std::runtime_error(
          "Baseline hash join probe does not fit the selected key type");
    }
    auto key_lv_ext = LL_BUILDER.CreateSExt(key_lv, key_type);
    // Sign extension preserves values, but not NULL when one integer type has
    // a narrower sentinel. For EQ the build skips NULL; for BW_EQ it stores
    // the same canonical NULL. A valid wide value equal to the narrow
    // sentinel remains an ordinary key.
    if (!mixed_integer_key_widths_.empty() && mixed_integer_key_widths_[i] &&
        !outer_col->get_type_info().get_notnull()) {
      const auto null = inline_int_null_val(outer_col->get_type_info());
      const auto canonical = mixed_integer_key_null(mixed_integer_key_widths_[i]);
      if (canonical != null) {
        auto is_null = LL_BUILDER.CreateICmpEQ(
            key_lv, llvm::ConstantInt::getSigned(key_lv->getType(), null));
        key_lv_ext = LL_BUILDER.CreateSelect(
            is_null, llvm::ConstantInt::getSigned(key_type, canonical), key_lv_ext);
      }
    }
    if (!dictionary_join_markers_.empty() &&
        dictionary_join_markers_[i] != DictionaryJoinMarker::Default &&
        dictionary_join_markers_[i] != DictionaryJoinMarker::StoredBuildLogicalProbe) {
      const auto marker = dictionary_join_probe_null(outer_col);
      const auto lookup_key =
          dictionary_join_markers_[i] == DictionaryJoinMarker::LogicalBuildStoredProbe
              ? query_local_dictionary_keys_[i].probe_empty_id
              : NULL_INT;
      if (marker != lookup_key) {
        // Change only the raw marker; e.g. a wide dictionary's 255 is a real ID.
        const auto is_marker = LL_BUILDER.CreateICmpEQ(
            key_lv_ext, llvm::ConstantInt::getSigned(key_type, marker));
        key_lv_ext = LL_BUILDER.CreateSelect(
            is_marker, llvm::ConstantInt::getSigned(key_type, lookup_key), key_lv_ext);
      }
    }
    LL_BUILDER.CreateStore(key_lv_ext, key_comp_dest_lv);
  }
  return key_buff_lv;
}

llvm::Value* BaselineJoinHashTable::hashPtr(const size_t index) {
  AUTOMATIC_IR_METADATA(executor_->cgen_state_.get());
  auto hash_ptr = HashJoin::codegenHashTableLoad(index, executor_);
  const auto pi8_type = llvm::Type::getInt8PtrTy(LL_CONTEXT);
  return hash_ptr->getType()->isPointerTy()
             ? LL_BUILDER.CreatePointerCast(hash_ptr, pi8_type)
             : LL_BUILDER.CreateIntToPtr(hash_ptr, pi8_type);
}

#undef ROW_FUNC
#undef LL_INT
#undef LL_BUILDER
#undef LL_CONTEXT

shared::TableKey BaselineJoinHashTable::getInnerTableId() const noexcept {
  try {
    return getInnerTableId(inner_outer_pairs_);
  } catch (...) {
    CHECK(false);
  }
  return {0, 0};
}

int BaselineJoinHashTable::getInnerTableRteIdx() const noexcept {
  CHECK(!inner_outer_pairs_.empty());
  const auto first_inner_col = inner_outer_pairs_.front().first;
  return first_inner_col->get_rte_idx();
}

HashType BaselineJoinHashTable::getHashType() const noexcept {
  const auto hash_table = getAnyHashTableForDevice();
  if (layout_override_) {
    return *layout_override_;
  } else {
    return hash_table->getLayout();
  }
}

shared::TableKey BaselineJoinHashTable::getInnerTableId(
    const std::vector<InnerOuter>& inner_outer_pairs) {
  CHECK(!inner_outer_pairs.empty());
  const auto first_inner_col = inner_outer_pairs.front().first;
  return first_inner_col->getTableKey();
}

std::shared_ptr<HashTable> BaselineJoinHashTable::initHashTableOnCpuFromCache(
    QueryPlanHash key,
    CacheItemType item_type,
    DeviceIdentifier device_identifier) {
  auto timer = DEBUG_TIMER(__func__);
  VLOG(1) << "Checking CPU hash table cache.";
  CHECK(hash_table_cache_);
  return hash_table_cache_->getItemFromCache(key, item_type, device_identifier);
}

void BaselineJoinHashTable::putHashTableOnCpuToCache(
    QueryPlanHash key,
    CacheItemType item_type,
    std::shared_ptr<HashTable> hashtable_ptr,
    DeviceIdentifier device_identifier,
    size_t hashtable_building_time) {
  CHECK(hash_table_cache_);
  CHECK(hashtable_ptr && !hashtable_ptr->getGpuBuffer());
  hash_table_cache_->putItemToCache(
      key,
      hashtable_ptr,
      item_type,
      device_identifier,
      hashtable_ptr->getHashTableBufferSize(ExecutorDeviceType::CPU),
      hashtable_building_time);
}

bool BaselineJoinHashTable::isBitwiseEq() const {
  return condition_->get_optype() == kBW_EQ;
}

ChunkKey BaselineJoinHashTable::genChunkKey(
    const std::vector<Fragmenter_Namespace::FragmentInfo>& fragments) const {
  std::vector<int> fragment_ids;
  std::for_each(
      fragments.cbegin(), fragments.cend(), [&fragment_ids](const auto& fragment) {
        fragment_ids.push_back(fragment.fragmentId);
      });
  return fragment_ids;
}
