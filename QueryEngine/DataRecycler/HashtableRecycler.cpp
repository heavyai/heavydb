/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "HashtableRecycler.h"

#include <string_view>

extern bool g_is_test_env;
extern bool g_enable_result_reduction_pipeline;

namespace {
std::string_view ranked_date_key(const std::optional<HashtableCacheMetaInfo>& meta) {
  return meta ? std::string_view(meta->ranked_date_key) : std::string_view{};
}
}  // namespace

void HashtableRecycler::discardRankedDateSlot(QueryPlanHash key,
                                              DeviceIdentifier device_identifier) {
  std::lock_guard<std::mutex> lock(getCacheLock());
  const auto* item =
      getCachedItem(key, RANKED_BITMAP_HT, device_identifier, lock, std::nullopt);
  if (item && !ranked_date_key(item->meta_info).empty()) {
    removeItemFromCache(key, RANKED_BITMAP_HT, device_identifier, lock);
  }
}

bool HashtableRecycler::hasItemInCache(
    QueryPlanHash key,
    CacheItemType item_type,
    DeviceIdentifier device_identifier,
    std::lock_guard<std::mutex>& lock,
    std::optional<HashtableCacheMetaInfo> meta_info) const {
  if (!g_enable_data_recycler || !g_use_hashtable_cache ||
      key == EMPTY_HASHED_PLAN_DAG_KEY) {
    return false;
  }
  const auto* item = getCachedItem(key, item_type, device_identifier, lock, meta_info);
  return item && (item_type != RANKED_BITMAP_HT ||
                  ranked_date_key(item->meta_info) == ranked_date_key(meta_info));
}

std::shared_ptr<HashTable> HashtableRecycler::getItemFromCache(
    QueryPlanHash key,
    CacheItemType item_type,
    DeviceIdentifier device_identifier,
    std::optional<HashtableCacheMetaInfo> meta_info) {
  if (!g_enable_data_recycler || !g_use_hashtable_cache ||
      key == EMPTY_HASHED_PLAN_DAG_KEY) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(getCacheLock());
  auto* cached_item = getCachedItem(key, item_type, device_identifier, lock, meta_info);
  if (!cached_item) {
    return nullptr;
  } else if (cached_item->isDirty()) {
    removeItemFromCache(key, item_type, device_identifier, lock, cached_item->meta_info);
    return nullptr;
  }
  if (item_type == RANKED_BITMAP_HT &&
      ranked_date_key(cached_item->meta_info) != ranked_date_key(meta_info)) {
    // Release the old range before allocating its replacement. In-flight
    // queries still own their references. Never evict a non-date collision.
    if (!ranked_date_key(cached_item->meta_info).empty() &&
        !ranked_date_key(meta_info).empty()) {
      removeItemFromCache(key, item_type, device_identifier, lock);
    }
    return nullptr;
  }
  cached_item->item_metric->incRefCount();
  VLOG(1) << '[' << item_type << ", "
          << DataRecyclerUtil::getDeviceIdentifierString(device_identifier)
          << "] Recycle item in a cache (key: " << key << ')';
  return cached_item->cached_item;
}

namespace {
struct IsCompatibleBBox {
  QueryPlanHash key;
  BoundingBoxIntersectMetaInfo const& bbox_intersect_meta_info;

  template <typename T>
  bool operator()(T const& cached_item) const {
    if (key != cached_item.key) {
      return false;
    }
    CHECK(cached_item.meta_info);
    CHECK(cached_item.meta_info->bbox_intersect_meta_info);
    return bbox_intersect_meta_info.isCompatibleWith(
        *cached_item.meta_info->bbox_intersect_meta_info);
  }
};

struct MatchesKey {
  QueryPlanHash key;

  template <typename T>
  bool operator()(T const& cached_item) const {
    return key == cached_item.key;
  }
};
}  // namespace

bool BoundingBoxIntersectMetaInfo::isCompatibleWith(
    BoundingBoxIntersectMetaInfo const& rhs) const {
  if (bbox_intersect_max_table_size_bytes == rhs.bbox_intersect_max_table_size_bytes &&
      bbox_intersect_bucket_threshold == rhs.bbox_intersect_bucket_threshold &&
      bucket_sizes.size() == rhs.bucket_sizes.size()) {
    for (size_t i = 0; i < bucket_sizes.size(); ++i) {
      if (bucket_sizes[i] != rhs.bucket_sizes[i]) {
        return false;
      }
    }
    return true;
  }
  return false;
}

// NOTE: The returned pointer may become invalidated if not protected w/ a cache lock.
HashtableRecycler::CachedItemContainer::value_type* HashtableRecycler::getCachedItem(
    QueryPlanHash key,
    CacheItemType item_type,
    DeviceIdentifier device_identifier,
    std::lock_guard<std::mutex>&,
    std::optional<HashtableCacheMetaInfo> const& meta_info) const {
  auto container = getCachedItemContainer(item_type, device_identifier);
  CHECK(container);
  CachedItemContainer::iterator itr;
  if (item_type == BBOX_INTERSECT_HT) {
    if (!meta_info || !meta_info->bbox_intersect_meta_info) {
      return nullptr;
    }
    IsCompatibleBBox const is_compatible_bbox{key, *meta_info->bbox_intersect_meta_info};
    itr = std::find_if(container->begin(), container->end(), is_compatible_bbox);
  } else {
    itr = std::find_if(container->begin(), container->end(), MatchesKey{key});
  }
  return itr == container->end() ? nullptr : &*itr;
}

void HashtableRecycler::putItemToCache(QueryPlanHash key,
                                       std::shared_ptr<HashTable> item_ptr,
                                       CacheItemType item_type,
                                       DeviceIdentifier device_identifier,
                                       size_t item_size,
                                       size_t compute_time,
                                       std::optional<HashtableCacheMetaInfo> meta_info) {
  if (!g_enable_data_recycler || !g_use_hashtable_cache ||
      key == EMPTY_HASHED_PLAN_DAG_KEY) {
    return;
  }
  std::lock_guard<std::mutex> lock(getCacheLock());
  auto* cached_item = getCachedItem(key, item_type, device_identifier, lock, meta_info);
  if (cached_item && cached_item->isDirty()) {
    removeItemFromCache(key, item_type, device_identifier, lock, cached_item->meta_info);
    cached_item = nullptr;
  }

  if (!cached_item) {
    // check cache's space availability
    auto& metric_tracker = getMetricTracker(item_type);
    auto cache_status = metric_tracker.canAddItem(device_identifier, item_size);
    if (cache_status == CacheAvailability::UNAVAILABLE) {
      // hashtable is too large
      LOG(INFO) << "Caching hash table fails: hash table is too large";
      return;
    } else if (cache_status == CacheAvailability::AVAILABLE_AFTER_CLEANUP) {
      // A date-specific table must not displace reusable unfiltered tables.
      if (item_type == RANKED_BITMAP_HT && !ranked_date_key(meta_info).empty()) {
        return;
      }
      // we need to clean up some cached hashtables to make a room to insert this
      // hashtable here we try to cache the new one anyway since we don't know the
      // importance of this hashtable yet and if it is not that frequently reused it is
      // removed in a near future
      auto required_size = metric_tracker.calculateRequiredSpaceForItemAddition(
          device_identifier, item_size);
      cleanupCacheForInsertion(item_type, device_identifier, required_size, lock);
    }
    // put hashtable's metric to metric tracker
    auto new_cache_metric_ptr = metric_tracker.putNewCacheItemMetric(
        key, device_identifier, item_size, compute_time);
    CHECK_EQ(item_size, new_cache_metric_ptr->getMemSize());
    // put hashtable to cache
    VLOG(1) << "[" << item_type << ", "
            << DataRecyclerUtil::getDeviceIdentifierString(device_identifier)
            << "] Put item to cache (key: " << key << ")";
    auto hashtable_cache = getCachedItemContainer(item_type, device_identifier);
    hashtable_cache->emplace_back(key, item_ptr, new_cache_metric_ptr, meta_info);
  }
  // we have a cached hashtable in a clean status
  return;
}

void HashtableRecycler::removeItemFromCache(
    QueryPlanHash key,
    CacheItemType item_type,
    DeviceIdentifier device_identifier,
    std::lock_guard<std::mutex>& lock,
    std::optional<HashtableCacheMetaInfo> meta_info) {
  if (!g_enable_data_recycler || !g_use_hashtable_cache ||
      key == EMPTY_HASHED_PLAN_DAG_KEY) {
    return;
  }
  auto& cache_metrics = getMetricTracker(item_type);
  auto hashtable_container = getCachedItemContainer(item_type, device_identifier);
  auto filter = [key](auto const& item) { return item.key == key; };
  auto itr =
      std::find_if(hashtable_container->cbegin(), hashtable_container->cend(), filter);
  auto cache_metric = cache_metrics.getCacheItemMetric(key, device_identifier);
  if (itr == hashtable_container->cend()) {
    if (cache_metric) {
      auto hashtable_size = cache_metric->getMemSize();
      cache_metrics.removeCacheItemMetric(key, device_identifier);
      if (auto current_cache_size =
              cache_metrics.getCurrentCacheSize(device_identifier)) {
        auto size_to_remove = std::min(hashtable_size, *current_cache_size);
        if (size_to_remove > 0) {
          cache_metrics.updateCurrentCacheSize(
              device_identifier, CacheUpdateAction::REMOVE, size_to_remove);
        }
      }
    }
    return;
  }

  hashtable_container->erase(itr);

  if (!cache_metric) {
    return;
  }
  // remove cache metric
  auto hashtable_size = cache_metric->getMemSize();
  cache_metrics.removeCacheItemMetric(key, device_identifier);
  // update current cache size
  if (auto current_cache_size = cache_metrics.getCurrentCacheSize(device_identifier)) {
    auto size_to_remove = std::min(hashtable_size, *current_cache_size);
    if (size_to_remove > 0) {
      cache_metrics.updateCurrentCacheSize(
          device_identifier, CacheUpdateAction::REMOVE, size_to_remove);
    }
  }
  return;
}

void HashtableRecycler::cleanupCacheForInsertion(
    CacheItemType item_type,
    DeviceIdentifier device_identifier,
    size_t required_size,
    std::lock_guard<std::mutex>& lock,
    std::optional<HashtableCacheMetaInfo> meta_info) {
  // sort the vector based on the importance of the cached items (by # referenced, size
  // and compute time) and then remove unimportant cached items
  size_t elimination_target_offset = 0;
  size_t removed_size = 0;
  auto& metric_tracker = getMetricTracker(item_type);
  auto actual_space_to_free = metric_tracker.getTotalCacheSize() / 2;
  if (!g_is_test_env && required_size < actual_space_to_free) {
    // remove enough items to avoid too frequent cache cleanup
    // we do not apply thin to test code since test scenarios are designed to
    // specific size of items and their caches
    required_size = actual_space_to_free;
  }
  metric_tracker.sortCacheInfoByQueryMetric(device_identifier);
  auto cached_item_metrics = metric_tracker.getCacheItemMetrics(device_identifier);
  sortCacheContainerByQueryMetric(item_type, device_identifier);

  // collect targets to eliminate
  for (auto& metric : cached_item_metrics) {
    auto target_size = metric->getMemSize();
    ++elimination_target_offset;
    removed_size += target_size;
    if (removed_size >= required_size) {
      break;
    }
  }

  // eliminate targets in 1) cache container and 2) their metrics
  removeCachedItemFromBeginning(item_type, device_identifier, elimination_target_offset);
  metric_tracker.removeMetricFromBeginning(device_identifier, elimination_target_offset);

  // update the current cache size after this cleanup
  metric_tracker.updateCurrentCacheSize(
      device_identifier, CacheUpdateAction::REMOVE, removed_size);
}

void HashtableRecycler::clearCache() {
  std::lock_guard<std::mutex> lock(getCacheLock());
  for (auto& item_type : getCacheItemType()) {
    getMetricTracker(item_type).clearCacheMetricTracker();
    auto item_cache = getItemCache().find(item_type)->second;
    for (auto& kv : *item_cache) {
      if (!kv.second->empty()) {
        VLOG(1) << "[" << item_type << ", "
                << DataRecyclerUtil::getDeviceIdentifierString(
                       DataRecyclerUtil::CPU_DEVICE_IDENTIFIER)
                << "] clear cache (# items: " << kv.second->size() << ")";
        kv.second->clear();
      }
    }
  }
  table_key_to_query_plan_dag_map_.clear();
}

void HashtableRecycler::markCachedItemAsDirty(size_t table_key,
                                              std::unordered_set<QueryPlanHash>& key_set,
                                              CacheItemType item_type,
                                              DeviceIdentifier device_identifier) {
  if (!g_enable_data_recycler || !g_use_hashtable_cache || key_set.empty()) {
    return;
  }
  std::lock_guard<std::mutex> lock(getCacheLock());
  auto hashtable_cache = getCachedItemContainer(item_type, device_identifier);
  for (auto key : key_set) {
    markCachedItemAsDirtyImpl(key, *hashtable_cache);
  }
  // after marking all cached hashtable having the given "table_key" as its one of input,
  // we remove the mapping between the table_key -> hashed_query_plan_dag
  // since we do not need to care about "already marked" item in the cache
  removeTableKeyInfoFromQueryPlanDagMap(table_key);

  // hash tables built from synthetically generated tables have no chance to be cleared
  // since we assume their table keys as {-1, -1}
  // this means that typically we do not have a chance to invalidate cached items
  // by calling invalidation request with table key {-1, -1}
  // thus, we manually invalidate them here to maintain cache space based on the
  // assumption that synthetically generated table is not frequently used as typical
  // tables do
  removeCachedHashtableBuiltFromSyntheticTable(item_type, device_identifier, lock);
}

void HashtableRecycler::removeCachedHashtableBuiltFromSyntheticTable(
    CacheItemType item_type,
    DeviceIdentifier device_identifier,
    std::lock_guard<std::mutex>& lock) {
  auto hashtable_cache = getCachedItemContainer(item_type, device_identifier);
  CHECK(hashtable_cache);
  auto unitary_table_key = DataRecyclerUtil::getUnitaryTableKey();
  auto key_set_it = table_key_to_query_plan_dag_map_.find(unitary_table_key);
  if (key_set_it != table_key_to_query_plan_dag_map_.end()) {
    auto& key_set = key_set_it->second;
    for (auto key : key_set) {
      removeItemFromCache(key, item_type, device_identifier, lock);
    }
    // after marking all cached hashtable having the given "table_key" as its one of
    // input, we remove the mapping between the table_key -> hashed_query_plan_dag since
    // we do not need to care about "already marked" item in the cache
    removeTableKeyInfoFromQueryPlanDagMap(unitary_table_key);
  }
}

std::string HashtableRecycler::toString() const {
  std::ostringstream oss;
  oss << "A current status of the Hashtable Recycler:\n";
  for (auto& item_type : getCacheItemType()) {
    oss << "\t" << item_type;
    auto& metric_tracker = getMetricTracker(item_type);
    oss << "\n\t# cached hashtables:\n";
    auto item_cache = getItemCache().find(item_type)->second;
    for (auto& cache_container : *item_cache) {
      oss << "\t\tDevice"
          << DataRecyclerUtil::getDeviceIdentifierString(cache_container.first)
          << ", # hashtables: " << cache_container.second->size() << "\n";
      for (auto& ht : *cache_container.second) {
        oss << "\t\t\tHT] " << ht.item_metric->toString() << "\n";
      }
    }
    oss << "\t" << metric_tracker.toString() << "\n";
  }
  return oss.str();
}

size_t HashtableRecycler::getJoinColumnInfoHash(
    std::vector<const Analyzer::ColumnVar*>& inner_cols,
    std::vector<const Analyzer::ColumnVar*>& outer_cols,
    Executor* executor) {
  auto hashed_join_col_info = EMPTY_HASHED_PLAN_DAG_KEY;
  boost::hash_combine(
      hashed_join_col_info,
      executor->getQueryPlanDagCache().translateColVarsToInfoHash(inner_cols, false));
  boost::hash_combine(
      hashed_join_col_info,
      executor->getQueryPlanDagCache().translateColVarsToInfoHash(outer_cols, false));
  return hashed_join_col_info;
}

bool HashtableRecycler::isSafeToCacheHashtable(
    const TableIdToNodeMap& table_id_to_node_map,
    bool need_dict_translation,
    const std::vector<InnerOuterStringOpInfos>&,
    const shared::TableKey& table_key) {
  auto getNodeByTableId =
      [&table_id_to_node_map](
          const shared::TableKey& table_key_param) -> const RelAlgNode* {
    auto it = table_id_to_node_map.find(table_key_param);
    return it == table_id_to_node_map.end() ? nullptr : it->second;
  };
  bool found_sort_node = false;
  if (table_key.table_id < 0) {
    const auto origin_table_id = table_key.table_id * -1;
    auto inner_node = getNodeByTableId({table_key.db_id, origin_table_id});
    if (!inner_node && g_enable_result_reduction_pipeline && table_key.db_id != 0) {
      inner_node = getNodeByTableId({0, origin_table_id});
    }
    if (!inner_node) {
      return false;
    }
    if (dynamic_cast<const RelSort*>(inner_node)) {
      found_sort_node = true;
    }
  }
  return !found_sort_node && !need_dict_translation;
}

bool HashtableRecycler::isInvalidHashTableCacheKey(
    const std::unordered_map<int, QueryPlanHash>& cache_keys) {
  return cache_keys.empty() ||
         std::any_of(cache_keys.cbegin(), cache_keys.cend(), [](auto const& kv) {
           return kv.second == EMPTY_HASHED_PLAN_DAG_KEY;
         });
}

HashtableAccessPathInfo HashtableRecycler::getHashtableAccessPathInfo(
    const std::vector<InnerOuter>& inner_outer_pairs,
    const std::vector<InnerOuterStringOpInfos>& inner_outer_string_op_infos_pairs,
    const SQLOps op_type,
    const JoinType join_type,
    const HashTableBuildDagMap& hashtable_build_dag_map,
    const std::set<int>& device_ids,
    int shard_count,
    const std::unordered_map<int, std::vector<Fragmenter_Namespace::FragmentInfo>>&
        frags_for_device,
    Executor* executor) {
  CHECK_GT(device_ids.size(), 0u);
  CHECK_GE(shard_count, (int)0);
  std::vector<const Analyzer::ColumnVar*> inner_cols_vec, outer_cols_vec;
  size_t join_qual_info = EMPTY_HASHED_PLAN_DAG_KEY;
  for (auto& join_col_pair : inner_outer_pairs) {
    inner_cols_vec.push_back(join_col_pair.first);
    // extract inner join col's id
    // b/c when the inner col comes from a subquery's resulset,
    // table id / rte_index can be different even if we have the same
    // subquery's semantic, i.e., project col A from table T
    boost::hash_combine(join_qual_info,
                        executor->getQueryPlanDagCache().getJoinColumnsInfoHash(
                            join_col_pair.first, JoinColumnSide::kDirect, true));
    boost::hash_combine(join_qual_info, op_type);
    boost::hash_combine(join_qual_info, join_type);
    auto outer_col_var = dynamic_cast<const Analyzer::ColumnVar*>(join_col_pair.second);
    boost::hash_combine(join_qual_info, join_col_pair.first->get_type_info().toString());
    if (outer_col_var) {
      outer_cols_vec.push_back(outer_col_var);
      if (join_col_pair.first->get_type_info().is_dict_encoded_string()) {
        // add comp param for dict encoded string
        boost::hash_combine(join_qual_info,
                            executor->getQueryPlanDagCache().getJoinColumnsInfoHash(
                                outer_col_var, JoinColumnSide::kDirect, true));
        boost::hash_combine(join_qual_info, outer_col_var->get_type_info().toString());
      }
    }
  }

  if (inner_outer_string_op_infos_pairs.size()) {
    boost::hash_combine(join_qual_info, ::toString(inner_outer_string_op_infos_pairs));
  }

  auto join_cols_info = getJoinColumnInfoHash(inner_cols_vec, outer_cols_vec, executor);
  HashtableAccessPathInfo access_path_info(device_ids);
  auto it = hashtable_build_dag_map.find(join_cols_info);
  if (it != hashtable_build_dag_map.end()) {
    size_t hashtable_access_path = EMPTY_HASHED_PLAN_DAG_KEY;
    boost::hash_combine(hashtable_access_path, it->second.inner_cols_access_path);
    boost::hash_combine(hashtable_access_path, join_qual_info);
    if (inner_cols_vec.front()->get_type_info().is_dict_encoded_string()) {
      boost::hash_combine(hashtable_access_path, it->second.outer_cols_access_path);
    }
    boost::hash_combine(hashtable_access_path, shard_count);

    if (!shard_count) {
      const auto frag_list =
          HashJoin::collectFragmentIds(frags_for_device.begin()->second);
      auto cache_key_for_device = hashtable_access_path;
      // no sharding, so all devices have the same fragments
      boost::hash_combine(cache_key_for_device, frag_list);
      for (auto const device_id : device_ids) {
        access_path_info.hashed_query_plan_dag[device_id] = cache_key_for_device;
      }
    } else {
      // we need to retrieve specific fragments for each device
      // and consider them to make a cache key for it
      for (auto device_id : device_ids) {
        const auto frag_list_for_device =
            HashJoin::collectFragmentIds(frags_for_device.at(device_id));
        auto cache_key_for_device = hashtable_access_path;
        boost::hash_combine(cache_key_for_device, frag_list_for_device);
        access_path_info.hashed_query_plan_dag[device_id] = cache_key_for_device;
      }
    }
    access_path_info.table_keys = it->second.inputTableKeys;
  }
  return access_path_info;
}

std::tuple<QueryPlanHash,
           std::shared_ptr<HashTable>,
           std::optional<HashtableCacheMetaInfo>>
HashtableRecycler::getCachedHashtableWithoutCacheKey(std::set<size_t>& visited,
                                                     CacheItemType hash_table_type,
                                                     DeviceIdentifier device_identifier) {
  std::lock_guard<std::mutex> lock(getCacheLock());
  auto hashtable_cache = getCachedItemContainer(hash_table_type, device_identifier);
  for (auto& ht : *hashtable_cache) {
    if (!visited.count(ht.key)) {
      return std::make_tuple(ht.key, ht.cached_item, ht.meta_info);
    }
  }
  return std::make_tuple(EMPTY_HASHED_PLAN_DAG_KEY, nullptr, std::nullopt);
}

void HashtableRecycler::addQueryPlanDagForTableKeys(
    size_t hashed_query_plan_dag,
    const std::unordered_set<size_t>& table_keys) {
  std::lock_guard<std::mutex> lock(getCacheLock());
  for (auto table_key : table_keys) {
    auto itr = table_key_to_query_plan_dag_map_.try_emplace(table_key).first;
    itr->second.insert(hashed_query_plan_dag);
  }
}

std::optional<std::unordered_set<size_t>>
HashtableRecycler::getMappedQueryPlanDagsWithTableKey(size_t table_key) const {
  std::lock_guard<std::mutex> lock(getCacheLock());
  auto it = table_key_to_query_plan_dag_map_.find(table_key);
  return it != table_key_to_query_plan_dag_map_.end() ? std::make_optional(it->second)
                                                      : std::nullopt;
}

void HashtableRecycler::removeTableKeyInfoFromQueryPlanDagMap(size_t table_key) {
  // this function is called when marking cached item for the given table_key as dirty
  // and when we do that we already acquire the cache lock so we skip to lock in this func
  table_key_to_query_plan_dag_map_.erase(table_key);
}
