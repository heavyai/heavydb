/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file    QueryFragmentDescriptor.h
 * @brief   Descriptor for the fragments required for an execution kernel.
 *
 */

#pragma once

#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <ostream>
#include <set>
#include <unordered_map>
#include <vector>

#include "DataMgr/ChunkMetadata.h"
#include "Logger/Logger.h"
#include "QueryEngine/CompilationOptions.h"
#include "QueryEngine/enums.h"
#include "Shared/DbObjectKeys.h"

namespace Fragmenter_Namespace {
class FragmentInfo;
}

namespace Buffer_Namespace {
struct MemoryInfo;
}

class Executor;
class InputDescriptor;
struct InputTableInfo;
struct RelAlgExecutionUnit;

struct FragmentsPerTable {
  shared::TableKey table_key;
  std::vector<size_t> fragment_ids;
};

using FragmentsList = std::vector<FragmentsPerTable>;
using TableFragments = std::vector<Fragmenter_Namespace::FragmentInfo>;

struct ExecutionKernelDescriptor {
  int device_id;
  FragmentsList fragments;
  std::optional<size_t> outer_tuple_count;  // only for fragments with an exact tuple
                                            // count available in metadata
};

class QueryFragmentDescriptor {
 public:
  QueryFragmentDescriptor(const RelAlgExecutionUnit& ra_exe_unit,
                          const std::vector<InputTableInfo>& query_infos,
                          const std::vector<Buffer_Namespace::MemoryInfo>& gpu_mem_infos,
                          const double gpu_input_mem_limit_percent,
                          const std::vector<size_t> allowed_outer_fragment_indices);

  static void computeAllTablesFragments(
      std::map<shared::TableKey, const TableFragments*>& all_tables_fragments,
      const RelAlgExecutionUnit& ra_exe_unit,
      const std::vector<InputTableInfo>& query_infos);

  void buildFragmentKernelMap(const RelAlgExecutionUnit& ra_exe_unit,
                              const std::vector<uint64_t>& frag_offsets,
                              const std::set<int>& device_ids,
                              const ExecutorDeviceType& device_type,
                              const heavyai::QueryDescriptionType query_description_type,
                              const size_t max_kernel_input_rows,
                              const bool uses_lazy_fetch,
                              const bool enable_multifrag_kernels,
                              const bool enable_inner_join_fragment_skipping,
                              Executor* executor);

  /**
   * Dispatch multi-fragment kernels. Currently GPU only. Each GPU should have only one
   * kernel, with multiple fragments in its fragments list.
   */
  template <typename DISPATCH_FCN>
  void assignFragsToMultiDispatch(DISPATCH_FCN f) const {
    for (const auto& device_itr : execution_kernels_per_device_) {
      const auto& execution_kernels = device_itr.second;
      CHECK_EQ(execution_kernels.size(), size_t(1));

      const auto& fragments_list = execution_kernels.front().fragments;
      f(device_itr.first, fragments_list, rowid_lookup_key_);
    }
  }

  /**
   * Dispatch one fragment for each device. Iterate the device map and dispatch one kernel
   * for each device per iteration. This allows balanced dispatch as well as early
   * termination if the number of rows passing the kernel can be computed at dispatch time
   * and the scan limit is reached.
   */
  template <typename DISPATCH_FCN>
  void assignFragsToKernelDispatch(DISPATCH_FCN f,
                                   const RelAlgExecutionUnit& ra_exe_unit) const {
    if (execution_kernels_per_device_.empty()) {
      return;
    }

    size_t tuple_count = 0;

    std::unordered_map<int, size_t> execution_kernel_index;
    for (const auto& device_itr : execution_kernels_per_device_) {
      CHECK(execution_kernel_index.insert(std::make_pair(device_itr.first, size_t(0)))
                .second);
    }

    bool dispatch_finished = false;
    while (!dispatch_finished) {
      dispatch_finished = true;
      for (const auto& device_itr : execution_kernels_per_device_) {
        auto& kernel_idx = execution_kernel_index[device_itr.first];
        if (kernel_idx < device_itr.second.size()) {
          dispatch_finished = false;
          const auto& execution_kernel = device_itr.second[kernel_idx++];
          f(device_itr.first, execution_kernel.fragments, rowid_lookup_key_);
          if (terminateDispatchMaybe(tuple_count, ra_exe_unit, execution_kernel)) {
            return;
          }
        }
      }
    }
  }

  std::optional<size_t> getMaxKernelOutputRowCountEstimate(
      const RelAlgExecutionUnit& ra_exe_unit) const;

  bool shouldCheckWorkUnitWatchdog() const {
    return rowid_lookup_key_ < 0 && !execution_kernels_per_device_.empty();
  }

 protected:
  std::vector<size_t> allowed_outer_fragment_indices_;
  size_t outer_fragments_size_ = 0;
  int64_t rowid_lookup_key_ = -1;

  std::map<shared::TableKey, const TableFragments*> selected_tables_fragments_;

  std::map<int, std::vector<ExecutionKernelDescriptor>> execution_kernels_per_device_;

  double gpu_input_mem_limit_percent_;
  std::map<size_t, size_t> tuple_count_per_device_;
  std::map<size_t, size_t> available_gpu_mem_bytes_;

  void buildFragmentPerKernelMapForUnion(
      const RelAlgExecutionUnit& ra_exe_unit,
      const std::vector<uint64_t>& frag_offsets,
      const std::set<int>& device_ids,
      const size_t num_bytes_for_row,
      const ExecutorDeviceType& device_type,
      const heavyai::QueryDescriptionType query_description_type,
      const size_t max_kernel_input_rows,
      Executor* executor);

  void buildFragmentPerKernelMap(
      const RelAlgExecutionUnit& ra_exe_unit,
      const std::vector<uint64_t>& frag_offsets,
      const std::set<int>& device_ids,
      const size_t num_bytes_for_row,
      const ExecutorDeviceType& device_type,
      const heavyai::QueryDescriptionType query_description_type,
      const size_t max_kernel_input_rows,
      const bool uses_lazy_fetch,
      Executor* executor);

  void buildMultifragKernelMap(const RelAlgExecutionUnit& ra_exe_unit,
                               const std::vector<uint64_t>& frag_offsets,
                               const std::set<int>& device_ids,
                               const size_t num_bytes_for_row,
                               const ExecutorDeviceType& device_type,
                               const heavyai::QueryDescriptionType query_description_type,
                               const bool enable_inner_join_fragment_skipping,
                               Executor* executor);

  void buildFragmentPerKernelForTable(
      const TableFragments* fragments,
      const RelAlgExecutionUnit& ra_exe_unit,
      const InputDescriptor& table_desc,
      const bool is_temporary_table,
      const std::vector<uint64_t>& frag_offsets,
      const std::set<int>& device_ids,
      const size_t num_bytes_for_row,
      const ChunkMetadataVector& deleted_chunk_metadata_vec,
      const std::optional<size_t> table_desc_offset,
      const ExecutorDeviceType& device_type,
      const heavyai::QueryDescriptionType query_description_type,
      const size_t max_kernel_input_rows,
      const bool uses_lazy_fetch,
      Executor* executor);

  bool terminateDispatchMaybe(size_t& tuple_count,
                              const RelAlgExecutionUnit& ra_exe_unit,
                              const ExecutionKernelDescriptor& kernel) const;

  void checkDeviceMemoryUsage(const Fragmenter_Namespace::FragmentInfo& fragment,
                              const int device_id,
                              const size_t num_bytes_for_row,
                              const heavyai::QueryDescriptionType query_description_type,
                              const bool is_multifrag_kernel);
};

std::ostream& operator<<(std::ostream&, FragmentsPerTable const&);
