/*
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file    ResultSetSort.cpp
 * @brief   Efficient baseline sort implementation.
 *
 */

#ifdef HAVE_CUDA
#include "Execute.h"
#include "ResultSet.h"
#include "ResultSetSortImpl.h"

#include "../Shared/thread_count.h"
#include "../Shared/threading.h"

#include <future>

extern size_t g_parallel_top_min;

std::unique_ptr<CudaMgr_Namespace::CudaMgr> g_cuda_mgr;  // for unit tests only

namespace {

void set_cuda_context(Data_Namespace::DataMgr* data_mgr, const int device_id) {
  if (data_mgr) {
    data_mgr->getCudaMgr()->setContext(device_id);
    return;
  }
  // for unit tests only
  CHECK(g_cuda_mgr);
  g_cuda_mgr->setContext(device_id);
}

}  // namespace

void ResultSet::doBaselineSort(const ExecutorDeviceType device_type,
                               const std::list<Analyzer::OrderEntry>& order_entries,
                               const size_t top_n,
                               const Executor* executor) {
  CHECK_EQ(size_t(1), order_entries.size());
  CHECK(!query_mem_desc_.didOutputColumnar());
  const auto& oe = order_entries.front();
  CHECK_GT(oe.tle_no, 0);
  CHECK_LE(static_cast<size_t>(oe.tle_no), targets_.size());
  const auto target_idx = static_cast<size_t>(oe.tle_no - 1);
  const auto target_groupby_indices_sz = query_mem_desc_.targetGroupbyIndicesSize();
  CHECK(target_groupby_indices_sz == 0 || target_idx < target_groupby_indices_sz);
  const int64_t target_groupby_index{
      target_groupby_indices_sz == 0 ? -1
                                     : query_mem_desc_.getTargetGroupbyIndex(target_idx)};
  size_t col_off{0};
  size_t col_bytes{0};
  if (target_groupby_index >= 0) {
    col_bytes = query_mem_desc_.getEffectiveKeyWidth();
  } else {
    const auto& target_slots =
        query_mem_desc_.getColSlotContext().getSlotsForCol(target_idx);
    CHECK(!target_slots.empty());
    const auto slot_idx = target_slots.front();
    col_off = query_mem_desc_.getColOffInBytes(slot_idx);
    col_bytes = query_mem_desc_.getPaddedSlotWidthBytes(slot_idx);
  }
  const auto row_bytes = get_row_bytes(query_mem_desc_);
  GroupByBufferLayoutInfo layout{query_mem_desc_.getEntryCount(),
                                 col_off,
                                 col_bytes,
                                 row_bytes,
                                 targets_[oe.tle_no - 1],
                                 target_groupby_index};
  PodOrderEntry pod_oe{oe.tle_no, oe.is_desc, oe.nulls_first};
  auto groupby_buffer = storage_->getUnderlyingBuffer();
  auto data_mgr = getDataManager();
  std::set<int> device_ids_to_sort = executor->getAvailableDevicesToProcessQuery();
  if (device_type == ExecutorDeviceType::CPU) {
    // CPU partitions use logical device IDs without CUDA contexts.
    device_ids_to_sort.clear();
    const auto worker_count = baseline_sort_cpu_worker_count(
        layout.entry_count, cpu_threads(), g_parallel_top_min);
    for (size_t thread_id = 0; thread_id < worker_count; ++thread_id) {
      device_ids_to_sort.insert(thread_id);
    }
  }
  auto const num_devices_to_sort = device_ids_to_sort.size();
  CHECK_GE(num_devices_to_sort, size_t(1));
  const auto key_bytewidth = query_mem_desc_.getEffectiveKeyWidth();
  if (num_devices_to_sort > 1) {
    std::vector<std::future<void>> top_futures;
    std::vector<Permutation> strided_permutations(num_devices_to_sort);
    std::vector<std::exception_ptr> cpu_errors(num_devices_to_sort);
    threading::task_group cpu_tasks;
    for (auto it = device_ids_to_sort.begin(); it != device_ids_to_sort.end(); it++) {
      auto const device_id = *it;
      auto const slot_idx = std::distance(device_ids_to_sort.begin(), it);
      const auto sort_partition = [&strided_permutations,
                                   data_mgr,
                                   device_type,
                                   groupby_buffer,
                                   pod_oe,
                                   key_bytewidth,
                                   layout,
                                   top_n,
                                   device_id,
                                   slot_idx,
                                   num_devices_to_sort,
                                   &executor] {
        CudaAllocator* device_allocator{nullptr};
        CUstream cuda_stream{nullptr};
        if (device_type == ExecutorDeviceType::GPU) {
          set_cuda_context(data_mgr, device_id);
          device_allocator = executor->getCudaAllocator(device_id);
          CHECK(device_allocator);
          cuda_stream = executor->getCudaStream(device_id);
        }
        strided_permutations[slot_idx] = (key_bytewidth == 4)
                                             ? baseline_sort<int32_t>(device_type,
                                                                      device_id,
                                                                      data_mgr,
                                                                      device_allocator,
                                                                      groupby_buffer,
                                                                      pod_oe,
                                                                      layout,
                                                                      top_n,
                                                                      slot_idx,
                                                                      num_devices_to_sort,
                                                                      cuda_stream)
                                             : baseline_sort<int64_t>(device_type,
                                                                      device_id,
                                                                      data_mgr,
                                                                      device_allocator,
                                                                      groupby_buffer,
                                                                      pod_oe,
                                                                      layout,
                                                                      top_n,
                                                                      slot_idx,
                                                                      num_devices_to_sort,
                                                                      cuda_stream);
      };
      if (device_type == ExecutorDeviceType::CPU) {
        cpu_tasks.run([sort_partition,
                       &cpu_errors,
                       slot_idx,
                       parent_thread_local_ids = logger::thread_local_ids()] {
          try {
            logger::LocalIdsScopeGuard lisg = parent_thread_local_ids.setNewThreadId();
            sort_partition();
          } catch (...) {
            // The std task_group backend waits without rethrowing task exceptions.
            cpu_errors[slot_idx] = std::current_exception();
          }
        });
      } else {
        top_futures.emplace_back(std::async(std::launch::async, sort_partition));
      }
    }
    cpu_tasks.wait();
    for (const auto& error : cpu_errors) {
      if (error) {
        std::rethrow_exception(error);
      }
    }
    for (auto& top_future : top_futures) {
      top_future.wait();
    }
    for (auto& top_future : top_futures) {
      top_future.get();
    }
    permutation_.reserve(strided_permutations.size() * top_n);
    for (const auto& strided_permutation : strided_permutations) {
      permutation_.insert(
          permutation_.end(), strided_permutation.begin(), strided_permutation.end());
    }
    auto pv = PermutationView(permutation_.data(), permutation_.size());
    initMaterializedSortBuffers(order_entries, false, pv.size());
    pv = topPermutation(
        pv, top_n, createComparator(order_entries, pv, executor, false).get());
    if (pv.size() < permutation_.size()) {
      permutation_.resize(pv.size());
      permutation_.shrink_to_fit();
    }
    return;
  } else {
    auto const device_id = *device_ids_to_sort.begin();
    CudaAllocator* device_allocator{nullptr};
    CUstream cuda_stream{nullptr};
    if (device_type == ExecutorDeviceType::GPU) {
      device_allocator = executor->getCudaAllocator(device_id);
      CHECK(device_allocator);
      cuda_stream = executor->getCudaStream(device_id);
    }
    permutation_ = (key_bytewidth == 4) ? baseline_sort<int32_t>(device_type,
                                                                 device_id,
                                                                 data_mgr,
                                                                 device_allocator,
                                                                 groupby_buffer,
                                                                 pod_oe,
                                                                 layout,
                                                                 top_n,
                                                                 /*start=*/0,
                                                                 /*step=*/1,
                                                                 cuda_stream)
                                        : baseline_sort<int64_t>(device_type,
                                                                 device_id,
                                                                 data_mgr,
                                                                 device_allocator,
                                                                 groupby_buffer,
                                                                 pod_oe,
                                                                 layout,
                                                                 top_n,
                                                                 /*start=*/0,
                                                                 /*step=*/1,
                                                                 cuda_stream);
    // A worker concatenates separately sorted value/null buckets, each with candidates.
    // With no merge pass, enforce the final limit here as well.
    if (permutation_.size() > top_n) {
      permutation_.resize(top_n);
    }
  }
}

bool ResultSet::canUseFastBaselineSort(
    const std::list<Analyzer::OrderEntry>& order_entries,
    const size_t top_n) {
  // The fast sorter scans a single buffer using the result-wide entry count.
  if (!appended_storage_.empty() || order_entries.size() != 1 ||
      query_mem_desc_.hasKeylessHash() || query_mem_desc_.sortOnGpu() ||
      query_mem_desc_.didOutputColumnar()) {
    return false;
  }
  const auto& order_entry = order_entries.front();
  CHECK_GE(order_entry.tle_no, 1);
  CHECK_LE(static_cast<size_t>(order_entry.tle_no), targets_.size());
  const auto& target_info = targets_[order_entry.tle_no - 1];
  if (!target_info.sql_type.is_number() || is_distinct_target(target_info) ||
      hasWideDecimalColumn(order_entry.tle_no - 1)) {
    return false;
  }
  return (query_mem_desc_.getQueryDescriptionType() ==
              QueryDescriptionType::GroupByBaselineHash ||
          query_mem_desc_.isSingleColumnGroupByWithPerfectHash()) &&
         top_n;
}

Data_Namespace::DataMgr* ResultSet::getDataManager() const {
  return &Catalog_Namespace::SysCatalog::instance().getDataMgr();
}

int ResultSet::getGpuCount() const {
  const auto data_mgr = getDataManager();
  if (!data_mgr) {
    return g_cuda_mgr ? g_cuda_mgr->getDeviceCount() : 0;
  }
  return data_mgr->gpusPresent() ? data_mgr->getCudaMgr()->getDeviceCount() : 0;
}
#endif  // HAVE_CUDA
