/*
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef COLUMNAR_RESULTS_H
#define COLUMNAR_RESULTS_H
#include "ResultSet.h"
#include "Shared/SqlTypesLayout.h"

#include "../Shared/checked_alloc.h"

#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>

class ColumnarConversionNotSupported : public std::runtime_error {
 public:
  ColumnarConversionNotSupported()
      : std::runtime_error(
            "Columnar conversion not supported for variable length types") {}
};

/**
 * A helper data structure to track non-empty entries in the input buffer
 * Currently only used for direct columnarization with columnar outputs.
 * Each bank is assigned to a thread so that concurrent updates of the
 * data structure is non-blocking.
 */
class ColumnBitmap {
 public:
  ColumnBitmap(const size_t num_elements_per_bank, size_t num_banks)
      : bitmaps_(num_banks, std::vector<bool>(num_elements_per_bank, false)) {}

  inline bool get(const size_t index, const size_t bank_index) const {
    CHECK_LT(bank_index, bitmaps_.size());
    CHECK_LT(index, bitmaps_[bank_index].size());
    return bitmaps_[bank_index][index];
  }

  inline void set(const size_t index, const size_t bank_index, const bool val) {
    CHECK_LT(bank_index, bitmaps_.size());
    CHECK_LT(index, bitmaps_[bank_index].size());
    bitmaps_[bank_index][index] = val;
  }

 private:
  std::vector<std::vector<bool>> bitmaps_;
};

class ColumnarResults {
 public:
  enum class RowOrderMode { Preserve, Unordered };

  ColumnarResults(const std::shared_ptr<RowSetMemoryOwner> row_set_mem_owner,
                  const ResultSet& rows,
                  const size_t num_columns,
                  const std::vector<SQLTypeInfo>& target_types,
                  const size_t executor_id,
                  const size_t thread_idx,
                  const bool is_parallel_execution_enforced = false,
                  const RowOrderMode row_order_mode = RowOrderMode::Preserve,
                  const std::optional<size_t> selected_column_idx = std::nullopt,
                  const std::vector<size_t>& selected_column_indices = {});

  ColumnarResults(const std::shared_ptr<RowSetMemoryOwner> row_set_mem_owner,
                  const int8_t* one_col_buffer,
                  const size_t num_rows,
                  const SQLTypeInfo& target_type,
                  const size_t executor_id,
                  const size_t thread_idx);

  static std::unique_ptr<ColumnarResults> mergeResults(
      const std::shared_ptr<RowSetMemoryOwner> row_set_mem_owner,
      const std::vector<std::unique_ptr<ColumnarResults>>& sub_results);

  static std::unique_ptr<ColumnarResults> mergeColumnBuffers(
      const std::shared_ptr<RowSetMemoryOwner> row_set_mem_owner,
      const std::vector<const int8_t*>& column_buffers,
      const std::vector<size_t>& row_counts,
      const SQLTypeInfo& target_type,
      const size_t thread_idx);

  const std::vector<int8_t*>& getColumnBuffers() const { return column_buffers_; }

  const size_t size() const { return num_rows_; }

  const SQLTypeInfo& getColumnType(const int col_id) const {
    CHECK_GE(col_id, 0);
    CHECK_LT(static_cast<size_t>(col_id), target_types_.size());
    return target_types_[col_id];
  }

  bool isParallelConversion() const { return parallel_conversion_; }
  bool isDirectColumnarConversionPossible() const { return direct_columnar_conversion_; }

  // functions used to read content from the result set (direct columnarization, group by
  // queries)
  using ReadFunction =
      std::function<int64_t(const ResultSet&, const size_t, const size_t, const size_t)>;

  // functions used to write back contents into output column buffers (direct
  // columnarization, group by queries)
  using WriteFunction = std::function<void(const ResultSet&,
                                           const size_t,
                                           const size_t,
                                           const size_t,
                                           const size_t,
                                           const ReadFunction&)>;

 protected:
  std::vector<int8_t*> column_buffers_;
  bool direct_columnar_conversion_;  // whether columnar conversion might happen directly
                                     // with minimal usage of result set's iterator access
  size_t num_rows_;

  // Varlen/flatbuffer columnarization cost scales with total value volume,
  // not row count: a few thousand rows of large arrays can be gigabytes of
  // per-cell work. Parallelize at a much lower row threshold when flatbuffer
  // targets exist.
  static bool use_parallel_varlen_conversion(
      const ResultSet& rows,
      const std::vector<SQLTypeInfo>& target_types);

 private:
  ColumnarResults(const size_t num_rows,
                  const std::vector<SQLTypeInfo>& target_types,
                  const std::vector<size_t>& padded_target_sizes)
      : num_rows_(num_rows)
      , target_types_(target_types)
      , padded_target_sizes_(padded_target_sizes) {}
  inline void writeBackCell(const TargetValue& col_val,
                            const size_t row_idx,
                            const SQLTypeInfo& type_info,
                            int8_t* column_buf,
                            std::mutex* write_mutex = nullptr);
  void materializeAllColumnsDirectly(const ResultSet& rows, const size_t num_columns);
  void materializeAllColumnsThroughIteration(const ResultSet& rows,
                                             const size_t num_columns);
  void materializeSelectedColumnsThroughIteration(const ResultSet& rows,
                                                  const size_t num_columns);

  // Direct columnarization for group by queries (perfect hash or baseline hash)
  void materializeAllColumnsGroupBy(const ResultSet& rows, const size_t num_columns);

  // Direct columnarization for Projections (only output is columnar)
  void materializeAllColumnsProjection(const ResultSet& rows, const size_t num_columns);

  void materializeAllColumnsTableFunction(const ResultSet& rows,
                                          const size_t num_columns);

  void copyAllNonLazyColumns(const std::vector<ColumnLazyFetchInfo>& lazy_fetch_info,
                             const ResultSet& rows,
                             const size_t num_columns);

  void materializeAllLazyColumns(const std::vector<ColumnLazyFetchInfo>& lazy_fetch_info,
                                 const ResultSet& rows,
                                 const size_t num_columns);

  void locateAndCountEntries(const ResultSet& rows,
                             ColumnBitmap& bitmap,
                             std::vector<size_t>& non_empty_per_thread,
                             const size_t entry_count,
                             const size_t num_threads,
                             const size_t size_per_thread) const;
  void compactAndCopyEntries(const ResultSet& rows,
                             const ColumnBitmap& bitmap,
                             const std::vector<size_t>& non_empty_per_thread,
                             const size_t num_columns,
                             const size_t entry_count,
                             const size_t num_threads,
                             const size_t size_per_thread);
  void compactAndCopyEntriesWithTargetSkipping(
      const ResultSet& rows,
      const ColumnBitmap& bitmap,
      const std::vector<size_t>& non_empty_per_thread,
      const std::vector<size_t>& global_offsets,
      const std::vector<bool>& targets_to_skip,
      const std::vector<size_t>& slot_idx_per_target_idx,
      const size_t num_columns,
      const size_t entry_count,
      const size_t num_threads,
      const size_t size_per_thread);
  void compactAndCopyEntriesWithoutTargetSkipping(
      const ResultSet& rows,
      const ColumnBitmap& bitmap,
      const std::vector<size_t>& non_empty_per_thread,
      const std::vector<size_t>& global_offsets,
      const std::vector<size_t>& slot_idx_per_target_idx,
      const size_t num_columns,
      const size_t entry_count,
      const size_t num_threads,
      const size_t size_per_thread);

  template <typename DATA_TYPE>
  void writeBackCellDirect(const ResultSet& rows,
                           const size_t input_buffer_entry_idx,
                           const size_t output_buffer_entry_idx,
                           const size_t target_idx,
                           const size_t slot_idx,
                           const ReadFunction& read_function);

  std::vector<WriteFunction> initWriteFunctions(
      const ResultSet& rows,
      const std::vector<bool>& targets_to_skip = {});

  template <QueryDescriptionType QUERY_TYPE, bool COLUMNAR_OUTPUT>
  std::vector<ReadFunction> initReadFunctions(
      const ResultSet& rows,
      const std::vector<size_t>& slot_idx_per_target_idx,
      const std::vector<bool>& targets_to_skip = {});

  std::tuple<std::vector<WriteFunction>, std::vector<ReadFunction>>
  initAllConversionFunctions(const ResultSet& rows,
                             const std::vector<size_t>& slot_idx_per_target_idx,
                             const std::vector<bool>& targets_to_skip = {});

  void checkInterruption(size_t row_idx) const;

  template <typename T>
  void fetchAndCheckInterruption(const size_t start,
                                 const size_t end,
                                 const size_t col_idx,
                                 const size_t col_width,
                                 int8_t* col_buffer,
                                 const ResultSet& rows);

  const std::vector<SQLTypeInfo> target_types_;
  // Inclusive lowest transient and exclusive stored end for finished result columns.
  std::vector<std::pair<int64_t, int64_t>> direct_dictionary_bounds_;
  bool parallel_conversion_;  // multi-threaded execution of columnar conversion
  size_t thread_idx_;
  std::shared_ptr<Executor> executor_;
  std::vector<size_t> padded_target_sizes_;
  RowOrderMode row_order_mode_{RowOrderMode::Preserve};
  std::optional<size_t> selected_column_idx_;
  std::vector<bool> selected_columns_;
};

class ColumnCacheMap {
 public:
  using Entries =
      std::unordered_map<shared::TableKey,
                         std::unordered_map<int, std::shared_ptr<const ColumnarResults>>>;

  void clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    entries_.clear();
  }

 private:
  friend class ColumnFetcher;
  // The same cache can serve multiple fetchers and the static join/window fetch path.
  std::mutex mutex_;
  Entries entries_;
};

#endif  // COLUMNAR_RESULTS_H
