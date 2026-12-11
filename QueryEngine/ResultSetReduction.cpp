/*
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file    ResultSetReduction.cpp
 * @brief   Reduction part of the row set interface.
 *
 */

#include "DynamicWatchdog.h"
#include "ErrorHandling.h"
#include "Execute.h"
#include "MurmurHash.h"
#include "ResultSet.h"
#include "ResultSetReductionHelpers.h"
#include "ResultSetReductionInterpreter.h"
#include "ResultSetReductionJIT.h"
#include "RuntimeFunctions.h"
#include "Shared/SqlTypesLayout.h"
#include "Shared/likely.h"
#include "Shared/thread_count.h"
#include "WideDecimalAggregate.h"

#include <llvm/ExecutionEngine/GenericValue.h>
#if ENABLE_TBB && !DISABLE_CONCURRENCY
#include <tbb/parallel_reduce.h>
#include <tbb/task_arena.h>
#endif

#include <algorithm>
#include <cstring>
#include <future>
#include <numeric>
#include <optional>

extern bool g_enable_dynamic_watchdog;
extern bool g_enable_result_reduction_pipeline;
extern bool g_enable_partitioned_baseline_gpu_reduction;

namespace {

// The compiled loop is shared between executors. Bind the owner when invoking it,
// not when generating it, including on asynchronous reduction workers.
struct ReductionOwner {
  const Executor* assigned;
  const std::atomic_bool* unitary_submission;
};
thread_local ReductionOwner reduction_owner{};

bool reduction_interrupted() {
  return (reduction_owner.unitary_submission &&
          reduction_owner.unitary_submission->load()) ||
         (reduction_owner.assigned &&
          reduction_owner.assigned->checkNonKernelTimeInterrupted());
}

class ReductionInterruptScope {
 public:
  explicit ReductionInterruptScope(size_t executor_id,
                                   const std::atomic_bool* unitary_interrupt = nullptr)
      : owner_((g_enable_non_kernel_time_query_interrupt || g_enable_dynamic_watchdog) &&
                       executor_id != Executor::UNITARY_EXECUTOR_ID &&
                       executor_id != Executor::INVALID_EXECUTOR_ID
                   ? Executor::getExecutor(executor_id)
                   : nullptr)
      , previous_(reduction_owner) {
    // With the watchdog enabled, keep routing a named unitary cancellation
    // through the watchdog poll. Never use executor zero's shared flag.
    reduction_owner = {
        g_enable_non_kernel_time_query_interrupt ? owner_.get() : nullptr,
        g_enable_non_kernel_time_query_interrupt && !g_enable_dynamic_watchdog
            ? unitary_interrupt
            : nullptr};
    if (owner_ && g_enable_dynamic_watchdog) {
      watchdog_scope_.emplace(owner_->reductionWatchdogBinding());
    } else if (g_enable_dynamic_watchdog) {
      // An unowned merge can run inline on an already-bound worker.
      auto binding = CpuKernelInterruptScope::current();
      binding.watchdog = unitary_interrupt;
      watchdog_scope_.emplace(binding);
    }
  }
  ~ReductionInterruptScope() { reduction_owner = previous_; }

 private:
  const std::shared_ptr<Executor> owner_;
  ReductionOwner previous_;
  std::optional<CpuKernelInterruptScope> watchdog_scope_;
};

std::shared_ptr<const std::atomic_bool> unitary_reduction_interrupt(
    size_t executor_id,
    const RowSetMemoryOwner* owner) {
  return executor_id == Executor::UNITARY_EXECUTOR_ID && owner &&
                 (g_enable_non_kernel_time_query_interrupt || g_enable_dynamic_watchdog)
             ? owner->getUnitaryReductionInterrupt()
             : nullptr;
}

bool use_multithreaded_reduction(const size_t entry_count) {
  return entry_count > 100000;
}

size_t baseline_reduction_hash(const int64_t* key,
                               const uint32_t count,
                               const size_t width) {
  if (!g_enable_result_reduction_pipeline &&
      !g_enable_partitioned_baseline_gpu_reduction) {
    return key_hash(key, count, width);
  }
  return MurmurHash64A(key, count * width, 0);
}

size_t get_row_qw_count(const QueryMemoryDescriptor& query_mem_desc) {
  const auto row_bytes = get_row_bytes(query_mem_desc);
  CHECK_EQ(size_t(0), row_bytes % 8);
  return row_bytes / 8;
}

size_t baseline_overlap_limit(const size_t capacity) {
  return capacity - (capacity / 8 + (capacity % 8 != 0));
}

// Scan both completed row-wise kernel tables together. Equal complete keys
// at the same occupied slot are distinct witnesses; displaced keys need not
// match. Counting occupancy and these witnesses takes one pass, not three.
template <typename Key>
size_t rowwise_baseline_upper_bound(const ResultSetStorage& a,
                                    const ResultSetStorage& b,
                                    const size_t executor_id,
                                    const std::atomic_bool* unitary_interrupt) {
  const auto capacity = a.getEntryCount();
  const auto& desc = a.getQueryMemDesc();
  const auto stride = desc.getRowSize();
  const auto tail = get_key_bytes_rowwise(desc) - sizeof(Key);
  struct Counts {
    size_t lhs, rhs, equal;
  };
  constexpr size_t block_size = 65536;
  const size_t blocks = capacity / block_size + (capacity % block_size != 0);
  const auto scan = [&](size_t begin, size_t end, Counts counts) {
    ReductionInterruptScope scope(executor_id, unitary_interrupt);
    for (size_t block = begin; block < end; ++block) {
      if (reduction_interrupted()) {
        throw QueryExecutionError(ErrorCode::INTERRUPTED);
      }
      const auto start = block * block_size;
      const auto n = std::min(block_size, capacity - start);
      const auto* lhs = a.getUnderlyingBuffer() + start * stride;
      const auto* rhs = b.getUnderlyingBuffer() + start * stride;
      for (size_t j = 0; j < n; ++j, lhs += stride, rhs += stride) {
        Key x, y;
        std::memcpy(&x, lhs, sizeof(x));
        std::memcpy(&y, rhs, sizeof(y));
        counts.lhs += x != get_empty_key<Key>();
        counts.rhs += y != get_empty_key<Key>();
        if (x != get_empty_key<Key>() && x == y) {
          const auto* l = lhs + sizeof(Key);
          const auto* r = rhs + sizeof(Key);
          counts.equal += !tail || (tail == sizeof(Key) ? !std::memcmp(l, r, sizeof(Key))
                                                        : !std::memcmp(l, r, tail));
        }
      }
    }
    return counts;
  };
  const auto counts = [&] {
#if ENABLE_TBB && !DISABLE_CONCURRENCY
    const auto workers = std::min({blocks,
                                   static_cast<size_t>(std::clamp(cpu_threads(), 1, 32)),
                                   desc.getAvailableCpuThreads(),
                                   b.getQueryMemDesc().getAvailableCpuThreads()});
    if (workers > 1) {
      using Range = tbb::blocked_range<size_t>;
      tbb::task_arena arena(static_cast<int>(workers));
      return arena.execute([&] {
        return tbb::parallel_reduce(
            Range(0, blocks),
            Counts{},
            [&](const Range& range, Counts acc) {
              return scan(range.begin(), range.end(), acc);
            },
            [](Counts l, Counts r) {
              return Counts{l.lhs + r.lhs, l.rhs + r.rhs, l.equal + r.equal};
            });
      });
    }
#endif
    return scan(0, blocks, Counts{});
  }();
  if (counts.lhs > std::numeric_limits<size_t>::max() - counts.rhs) {
    throw std::overflow_error("Baseline reduction row count overflow");
  }
  const auto sum = counts.lhs + counts.rhs;
  const auto upper = sum - counts.equal;
  // Preserve old admissions and the old growth size if the proof cannot
  // guarantee headroom for an otherwise-growing merge.
  return sum > capacity && upper <= baseline_overlap_limit(capacity) ? upper : sum;
}

template <typename BothOccupied>
size_t prove_columnar_baseline_overlap(const ResultSetStorage& a,
                                       const ResultSetStorage& b,
                                       const size_t needed,
                                       const size_t executor_id,
                                       const std::atomic_bool* unitary_interrupt,
                                       const BothOccupied& both_occupied) {
  const auto& desc = a.getQueryMemDesc();
  const auto capacity = a.getEntryCount();
  const auto keys = desc.getGroupbyColCount();
  if (!desc.didOutputColumnar() || !capacity || capacity != b.getEntryCount() ||
      !(desc == b.getQueryMemDesc()) ||
      !result_set_reduction::has_comparable_baseline_keys(desc) || needed > capacity) {
    return 0;
  }
  // The parallel columnar inserter publishes the first key word separately
  // from its tail. Do not extend its in-place use to a new class of merges.
  if (use_multithreaded_reduction(capacity)) {
    return 0;
  }
  const auto* lhs = a.getUnderlyingBuffer();
  const auto* rhs = b.getUnderlyingBuffer();
  const auto equal = [&](size_t i) {
    if (!both_occupied(i)) {
      return false;
    }
    for (size_t k = 0; k < keys; ++k) {
      const auto off = key_offset_colwise(i, k, capacity);
      if (reinterpret_cast<const int64_t*>(lhs)[off] !=
          reinterpret_cast<const int64_t*>(rhs)[off]) {
        return false;
      }
    }
    return true;
  };
  ReductionInterruptScope scope(executor_id, unitary_interrupt);
  size_t matches = 0;
  for (size_t i = 0; i < capacity; ++i) {
    // Bound the extra work on disjoint tables. A missed overlap still grows
    // the destination; the prefix is never extrapolated to unexamined slots.
    if ((!matches && i == 256) || capacity - i < needed - matches) {
      break;
    }
    if ((i & 0xffff) == 0 && reduction_interrupted()) {
      throw QueryExecutionError(ErrorCode::INTERRUPTED);
    }
    if (equal(i) && ++matches == needed) {
      return matches;
    }
  }
  return 0;
}

std::vector<int64_t> make_key(const int64_t* buff,
                              const size_t entry_count,
                              const size_t key_count) {
  std::vector<int64_t> key;
  size_t off = 0;
  for (size_t i = 0; i < key_count; ++i) {
    key.push_back(buff[off]);
    off += entry_count;
  }
  return key;
}

void fill_slots(int64_t* dst_entry,
                const size_t dst_entry_count,
                const int64_t* src_buff,
                const size_t src_entry_idx,
                const size_t src_entry_count,
                const QueryMemoryDescriptor& query_mem_desc) {
  const auto slot_count = query_mem_desc.getBufferColSlotCount();
  const auto key_count = query_mem_desc.getGroupbyColCount();
  if (query_mem_desc.didOutputColumnar()) {
    for (size_t i = 0, dst_slot_off = 0; i < slot_count;
         ++i, dst_slot_off += dst_entry_count) {
      dst_entry[dst_slot_off] =
          src_buff[slot_offset_colwise(src_entry_idx, i, key_count, src_entry_count)];
    }
  } else {
    const auto row_ptr = src_buff + get_row_qw_count(query_mem_desc) * src_entry_idx;
    const auto slot_off_quad = get_slot_off_quad(query_mem_desc);
    for (size_t i = 0; i < slot_count; ++i) {
      dst_entry[i] = row_ptr[slot_off_quad + i];
    }
  }
}

ALWAYS_INLINE
void fill_empty_key_32(int32_t* key_ptr_i32, const size_t key_count) {
  for (size_t i = 0; i < key_count; ++i) {
    key_ptr_i32[i] = EMPTY_KEY_32;
  }
}

ALWAYS_INLINE
void fill_empty_key_64(int64_t* key_ptr_i64, const size_t key_count) {
  for (size_t i = 0; i < key_count; ++i) {
    key_ptr_i64[i] = EMPTY_KEY_64;
  }
}

inline int64_t get_component(const int8_t* group_by_buffer,
                             const size_t comp_sz,
                             const size_t index = 0) {
  int64_t ret = std::numeric_limits<int64_t>::min();
  switch (comp_sz) {
    case 1: {
      ret = group_by_buffer[index];
      break;
    }
    case 2: {
      const int16_t* buffer_ptr = reinterpret_cast<const int16_t*>(group_by_buffer);
      ret = buffer_ptr[index];
      break;
    }
    case 4: {
      const int32_t* buffer_ptr = reinterpret_cast<const int32_t*>(group_by_buffer);
      ret = buffer_ptr[index];
      break;
    }
    case 8: {
      const int64_t* buffer_ptr = reinterpret_cast<const int64_t*>(group_by_buffer);
      ret = buffer_ptr[index];
      break;
    }
    default:
      CHECK(false);
  }
  return ret;
}

void run_reduction_code(const size_t executor_id,
                        const std::atomic_bool* unitary_interrupt,
                        const ReductionCode& reduction_code,
                        int8_t* this_buff,
                        const int8_t* that_buff,
                        const size_t start_entry_index,
                        const size_t end_entry_index,
                        const size_t that_entry_count,
                        const void* this_qmd,
                        const void* that_qmd,
                        const void* serialized_varlen_buffer) {
  ReductionInterruptScope scope(executor_id, unitary_interrupt);
  int err = 0;
  if (reduction_code.func_ptr) {
    err = reduction_code.func_ptr(this_buff,
                                  that_buff,
                                  static_cast<int64_t>(start_entry_index),
                                  static_cast<int64_t>(end_entry_index),
                                  static_cast<int64_t>(that_entry_count),
                                  this_qmd,
                                  that_qmd,
                                  serialized_varlen_buffer);
  } else {
    auto ret = ReductionInterpreter::run(
        executor_id,
        reduction_code.ir_reduce_loop.get(),
        {ReductionInterpreter::MakeEvalValue(this_buff),
         ReductionInterpreter::MakeEvalValue(that_buff),
         ReductionInterpreter::MakeEvalValue(start_entry_index),
         ReductionInterpreter::MakeEvalValue(end_entry_index),
         ReductionInterpreter::MakeEvalValue(that_entry_count),
         ReductionInterpreter::MakeEvalValue(this_qmd),
         ReductionInterpreter::MakeEvalValue(that_qmd),
         ReductionInterpreter::MakeEvalValue(serialized_varlen_buffer)});
    err = ret.int_val;
  }
  if (err) {
    if (err == int32_t(heavyai::ErrorCode::SINGLE_VALUE_FOUND_MULTIPLE_VALUES)) {
      throw std::runtime_error(
          "SINGLE_VALUE_FOUND_MULTIPLE_VALUES: Multiple distinct values encountered");
    } else if (err == int32_t(heavyai::ErrorCode::INTERRUPTED)) {
      throw std::runtime_error(
          "Query execution has interrupted during result set reduction");
    }
    throw std::runtime_error(
        "Query execution has exceeded the time limit or was interrupted during result "
        "set reduction");
  }
}

}  // namespace

extern "C" uint8_t check_interrupt_rt(const size_t sample_seed) {
  return (sample_seed & 0xFFFF) == 0 && reduction_interrupted();
}

void result_set::fill_empty_key(void* key_ptr,
                                const size_t key_count,
                                const size_t key_width) {
  switch (key_width) {
    case 4: {
      auto key_ptr_i32 = reinterpret_cast<int32_t*>(key_ptr);
      fill_empty_key_32(key_ptr_i32, key_count);
      break;
    }
    case 8: {
      auto key_ptr_i64 = reinterpret_cast<int64_t*>(key_ptr);
      fill_empty_key_64(key_ptr_i64, key_count);
      break;
    }
    default:
      CHECK(false);
  }
}

// Driver method for various buffer layouts, actual work is done by reduceOne* methods.
// Reduces the entries of `that` into the buffer of this ResultSetStorage object.
void ResultSetStorage::reduce(const ResultSetStorage& that,
                              const std::vector<std::string>& serialized_varlen_buffer,
                              const ReductionCode& reduction_code,
                              const size_t executor_id,
                              const RowSetMemoryOwner* query_owner) const {
  const auto flag = unitary_reduction_interrupt(executor_id, query_owner);
  const auto* unitary_interrupt = flag.get();
  auto entry_count = query_mem_desc_.getEntryCount();
  CHECK_GT(entry_count, size_t(0));
  if (query_mem_desc_.didOutputColumnar()) {
    CHECK(query_mem_desc_.getQueryDescriptionType() ==
              QueryDescriptionType::GroupByPerfectHash ||
          query_mem_desc_.getQueryDescriptionType() ==
              QueryDescriptionType::GroupByBaselineHash ||
          query_mem_desc_.getQueryDescriptionType() ==
              QueryDescriptionType::NonGroupedAggregate);
  }
  const auto that_entry_count = that.query_mem_desc_.getEntryCount();
  switch (query_mem_desc_.getQueryDescriptionType()) {
    case QueryDescriptionType::GroupByBaselineHash:
      CHECK_GE(entry_count, that_entry_count);
      break;
    default:
      CHECK_EQ(entry_count, that_entry_count);
  }
  auto this_buff = buff_;
  CHECK(this_buff);
  auto that_buff = that.buff_;
  CHECK(that_buff);
  if (query_mem_desc_.getQueryDescriptionType() ==
      QueryDescriptionType::GroupByBaselineHash) {
    const auto reduce_columnar_range = [&](const size_t begin, const size_t end) {
      ReductionInterruptScope scope(executor_id, unitary_interrupt);
      for (size_t i = begin; i < end; ++i) {
        if (((i - begin) & 0xFFFF) == 0 && reduction_interrupted()) {
          throw QueryExecutionError(ErrorCode::INTERRUPTED);
        }
        reduceOneEntryBaseline(this_buff, that_buff, i, that_entry_count, that);
      }
    };
    if (use_multithreaded_reduction(that_entry_count)) {
      const size_t thread_count = cpu_threads();
      std::vector<std::future<void>> reduction_threads;
      for (size_t thread_idx = 0; thread_idx < thread_count; ++thread_idx) {
        const auto thread_entry_count =
            (that_entry_count + thread_count - 1) / thread_count;
        const auto start_index = thread_idx * thread_entry_count;
        const auto end_index =
            std::min(start_index + thread_entry_count, that_entry_count);
        reduction_threads.emplace_back(
            std::async(std::launch::async,
                       [this,
                        this_buff,
                        that_buff,
                        start_index,
                        end_index,
                        that_entry_count,
                        executor_id,
                        unitary_interrupt,
                        &reduce_columnar_range,
                        &reduction_code,
                        &that] {
                         if (reduction_code.ir_reduce_loop) {
                           run_reduction_code(executor_id,
                                              unitary_interrupt,
                                              reduction_code,
                                              this_buff,
                                              that_buff,
                                              start_index,
                                              end_index,
                                              that_entry_count,
                                              &query_mem_desc_,
                                              &that.query_mem_desc_,
                                              nullptr);
                         } else {
                           reduce_columnar_range(start_index, end_index);
                         }
                       }));
      }
      for (auto& reduction_thread : reduction_threads) {
        reduction_thread.wait();
      }
      for (auto& reduction_thread : reduction_threads) {
        reduction_thread.get();
      }
    } else {
      if (reduction_code.ir_reduce_loop) {
        run_reduction_code(executor_id,
                           unitary_interrupt,
                           reduction_code,
                           this_buff,
                           that_buff,
                           0,
                           that_entry_count,
                           that_entry_count,
                           &query_mem_desc_,
                           &that.query_mem_desc_,
                           nullptr);
      } else {
        reduce_columnar_range(0, that_entry_count);
      }
    }
    return;
  }
  if (use_multithreaded_reduction(entry_count)) {
    const size_t thread_count = cpu_threads();
    std::vector<std::future<void>> reduction_threads;
    for (size_t thread_idx = 0; thread_idx < thread_count; ++thread_idx) {
      const auto thread_entry_count = (entry_count + thread_count - 1) / thread_count;
      const auto start_index = thread_idx * thread_entry_count;
      const auto end_index = std::min(start_index + thread_entry_count, entry_count);
      if (query_mem_desc_.didOutputColumnar()) {
        reduction_threads.emplace_back(std::async(std::launch::async,
                                                  [this,
                                                   this_buff,
                                                   that_buff,
                                                   start_index,
                                                   end_index,
                                                   &that,
                                                   &serialized_varlen_buffer,
                                                   unitary_interrupt,
                                                   &executor_id] {
                                                    reduceEntriesNoCollisionsColWise(
                                                        this_buff,
                                                        that_buff,
                                                        that,
                                                        start_index,
                                                        end_index,
                                                        serialized_varlen_buffer,
                                                        executor_id,
                                                        unitary_interrupt);
                                                  }));
      } else {
        reduction_threads.emplace_back(std::async(std::launch::async,
                                                  [this,
                                                   this_buff,
                                                   that_buff,
                                                   start_index,
                                                   end_index,
                                                   that_entry_count,
                                                   executor_id,
                                                   unitary_interrupt,
                                                   &reduction_code,
                                                   &that,
                                                   &serialized_varlen_buffer] {
                                                    CHECK(reduction_code.ir_reduce_loop);
                                                    run_reduction_code(
                                                        executor_id,
                                                        unitary_interrupt,
                                                        reduction_code,
                                                        this_buff,
                                                        that_buff,
                                                        start_index,
                                                        end_index,
                                                        that_entry_count,
                                                        &query_mem_desc_,
                                                        &that.query_mem_desc_,
                                                        &serialized_varlen_buffer);
                                                  }));
      }
    }
    for (auto& reduction_thread : reduction_threads) {
      reduction_thread.wait();
    }
    for (auto& reduction_thread : reduction_threads) {
      reduction_thread.get();
    }
  } else {
    if (query_mem_desc_.didOutputColumnar()) {
      reduceEntriesNoCollisionsColWise(this_buff,
                                       that_buff,
                                       that,
                                       0,
                                       query_mem_desc_.getEntryCount(),
                                       serialized_varlen_buffer,
                                       executor_id,
                                       unitary_interrupt);
    } else {
      CHECK(reduction_code.ir_reduce_loop);
      run_reduction_code(executor_id,
                         unitary_interrupt,
                         reduction_code,
                         this_buff,
                         that_buff,
                         0,
                         entry_count,
                         that_entry_count,
                         &query_mem_desc_,
                         &that.query_mem_desc_,
                         &serialized_varlen_buffer);
    }
  }
}

namespace {

ALWAYS_INLINE void check_watchdog() {
  if (UNLIKELY(dynamic_watchdog())) {
    // TODO(alex): distinguish between the deadline and interrupt
    throw std::runtime_error(
        "Query execution has exceeded the time limit or was interrupted during result "
        "set reduction");
  }
}

ALWAYS_INLINE void check_watchdog_with_seed(const size_t sample_seed) {
  if (UNLIKELY((sample_seed & 0x3F) == 0 && dynamic_watchdog())) {
    // TODO(alex): distinguish between the deadline and interrupt
    throw std::runtime_error(
        "Query execution has exceeded the time limit or was interrupted during result "
        "set reduction");
  }
}

}  // namespace

void ResultSetStorage::reduceEntriesNoCollisionsColWise(
    int8_t* this_buff,
    const int8_t* that_buff,
    const ResultSetStorage& that,
    const size_t start_index,
    const size_t end_index,
    const std::vector<std::string>& serialized_varlen_buffer,
    const size_t executor_id,
    const std::atomic_bool* unitary_interrupt) const {
  // TODO(adb / saman): Support column wise output when serializing distributed agg
  // functions
  CHECK(serialized_varlen_buffer.empty());

  const auto& col_slot_context = query_mem_desc_.getColSlotContext();

  auto this_crt_col_ptr = get_cols_ptr(this_buff, query_mem_desc_);
  auto that_crt_col_ptr = get_cols_ptr(that_buff, query_mem_desc_);
  ReductionInterruptScope scope(executor_id, unitary_interrupt);
  size_t init_agg_val_idx = 0;
  for (size_t target_idx = 0; target_idx < targets_.size(); ++target_idx) {
    const auto& agg_info = targets_[target_idx];
    const auto& slots_for_col = col_slot_context.getSlotsForCol(target_idx);
    const bool target_is_groupby = query_mem_desc_.targetGroupbyIndicesSize() > 0 &&
                                   query_mem_desc_.getTargetGroupbyIndex(target_idx) >= 0;
    const auto target_init_base_idx = init_agg_val_idx;

    bool two_slot_target{false};
    if (agg_info.is_agg &&
        (agg_info.agg_kind == kAVG ||
         (agg_info.agg_kind == kSAMPLE && agg_info.sql_type.is_varlen()))) {
      // Note that this assumes if one of the slot pairs in a given target is an array,
      // all slot pairs are arrays. Currently this is true for all geo targets, but we
      // should better codify and store this information in the future
      two_slot_target = true;
    }
    if (UNLIKELY(reduction_interrupted())) {
      throw std::runtime_error(
          "Query execution was interrupted during result set reduction");
    }
    if (g_enable_dynamic_watchdog) {
      check_watchdog();
    }
    if (is_wide_decimal_aggregate(agg_info.wide_decimal_layout)) {
      const auto n = wide_decimal_slot_count(agg_info.wide_decimal_layout);
      CHECK_EQ(n, slots_for_col.size());
      CHECK(!target_is_groupby);
      for (const auto slot : slots_for_col) {
        CHECK_EQ(query_mem_desc_.getPaddedSlotWidthBytes(slot), sizeof(uint64_t));
      }
      const auto stride = query_mem_desc_.getEntryCount();
      auto* dst = reinterpret_cast<uint64_t*>(this_crt_col_ptr);
      const auto* src = reinterpret_cast<const uint64_t*>(that_crt_col_ptr);
      for (size_t i = start_index; i < end_index; ++i) {
        if (!isEmptyEntryColumnar(i, that_buff)) {
          if (!query_mem_desc_.hasKeylessHash()) {
            copyKeyColWise(i, this_buff, that_buff);
          }
          wide_decimal_aggregate::merge_strided_shared(
              agg_info.wide_decimal_layout, dst + i, stride, src + i, stride);
        }
      }
      this_crt_col_ptr += n * stride * sizeof(uint64_t);
      that_crt_col_ptr += n * stride * sizeof(uint64_t);
      init_agg_val_idx += n;
      continue;
    }
    for (size_t target_slot_idx = slots_for_col.front();
         target_slot_idx < slots_for_col.back() + 1;
         target_slot_idx += 2) {
      const auto this_next_col_ptr = advance_to_next_columnar_target_buff(
          this_crt_col_ptr, query_mem_desc_, target_slot_idx);
      const auto that_next_col_ptr = advance_to_next_columnar_target_buff(
          that_crt_col_ptr, query_mem_desc_, target_slot_idx);
      for (size_t entry_idx = start_index; entry_idx < end_index; ++entry_idx) {
        if (isEmptyEntryColumnar(entry_idx, that_buff)) {
          continue;
        }
        if (LIKELY(!query_mem_desc_.hasKeylessHash())) {
          // copy the key from right hand side
          copyKeyColWise(entry_idx, this_buff, that_buff);
        }
        auto this_ptr1 =
            this_crt_col_ptr +
            entry_idx * query_mem_desc_.getPaddedSlotWidthBytes(target_slot_idx);
        auto that_ptr1 =
            that_crt_col_ptr +
            entry_idx * query_mem_desc_.getPaddedSlotWidthBytes(target_slot_idx);
        int8_t* this_ptr2{nullptr};
        const int8_t* that_ptr2{nullptr};
        if (UNLIKELY(two_slot_target)) {
          this_ptr2 =
              this_next_col_ptr +
              entry_idx * query_mem_desc_.getPaddedSlotWidthBytes(target_slot_idx + 1);
          that_ptr2 =
              that_next_col_ptr +
              entry_idx * query_mem_desc_.getPaddedSlotWidthBytes(target_slot_idx + 1);
        }
        reduceOneSlot(this_ptr1,
                      this_ptr2,
                      that_ptr1,
                      that_ptr2,
                      agg_info,
                      target_idx,
                      target_slot_idx,
                      target_init_base_idx + target_slot_idx - slots_for_col.front(),
                      that,
                      slots_for_col.front(),
                      serialized_varlen_buffer);
      }

      this_crt_col_ptr = this_next_col_ptr;
      that_crt_col_ptr = that_next_col_ptr;
      if (UNLIKELY(two_slot_target)) {
        this_crt_col_ptr = advance_to_next_columnar_target_buff(
            this_crt_col_ptr, query_mem_desc_, target_slot_idx + 1);
        that_crt_col_ptr = advance_to_next_columnar_target_buff(
            that_crt_col_ptr, query_mem_desc_, target_slot_idx + 1);
      }
    }
    if (!target_is_groupby) {
      init_agg_val_idx = advance_slot(init_agg_val_idx, agg_info, false);
    }
  }
}

/*
 * copy all keys from the columnar prepended group buffer of "that_buff" into
 * "this_buff"
 */
void ResultSetStorage::copyKeyColWise(const size_t entry_idx,
                                      int8_t* this_buff,
                                      const int8_t* that_buff) const {
  CHECK(query_mem_desc_.didOutputColumnar());
  for (size_t group_idx = 0; group_idx < query_mem_desc_.getGroupbyColCount();
       group_idx++) {
    // if the column corresponds to a group key
    const auto column_offset_bytes =
        query_mem_desc_.getPrependedGroupColOffInBytes(group_idx);
    auto lhs_key_ptr = this_buff + column_offset_bytes;
    auto rhs_key_ptr = that_buff + column_offset_bytes;
    switch (query_mem_desc_.groupColWidth(group_idx)) {
      case 8:
        *(reinterpret_cast<int64_t*>(lhs_key_ptr) + entry_idx) =
            *(reinterpret_cast<const int64_t*>(rhs_key_ptr) + entry_idx);
        break;
      case 4:
        *(reinterpret_cast<int32_t*>(lhs_key_ptr) + entry_idx) =
            *(reinterpret_cast<const int32_t*>(rhs_key_ptr) + entry_idx);
        break;
      case 2:
        *(reinterpret_cast<int16_t*>(lhs_key_ptr) + entry_idx) =
            *(reinterpret_cast<const int16_t*>(rhs_key_ptr) + entry_idx);
        break;
      case 1:
        *(reinterpret_cast<int8_t*>(lhs_key_ptr) + entry_idx) =
            *(reinterpret_cast<const int8_t*>(rhs_key_ptr) + entry_idx);
        break;
      default:
        CHECK(false);
        break;
    }
  }
}

// Rewrites the entries of this ResultSetStorage object to point directly into the
// serialized_varlen_buffer rather than using offsets.
void ResultSetStorage::rewriteAggregateBufferOffsets(
    const std::vector<std::string>& serialized_varlen_buffer) const {
  if (serialized_varlen_buffer.empty()) {
    return;
  }

  CHECK(!query_mem_desc_.didOutputColumnar());
  auto entry_count = query_mem_desc_.getEntryCount();
  CHECK_GT(entry_count, size_t(0));
  CHECK(buff_);

  // Row-wise iteration, consider moving to separate function
  for (size_t i = 0; i < entry_count; ++i) {
    if (isEmptyEntry(i, buff_)) {
      continue;
    }
    const auto key_bytes = get_key_bytes_rowwise(query_mem_desc_);
    const auto key_bytes_with_padding = align_to_int64(key_bytes);
    auto rowwise_targets_ptr =
        row_ptr_rowwise(buff_, query_mem_desc_, i) + key_bytes_with_padding;
    size_t target_slot_idx = 0;
    for (size_t target_logical_idx = 0; target_logical_idx < targets_.size();
         ++target_logical_idx) {
      const auto& target_info = targets_[target_logical_idx];
      if (target_info.sql_type.is_varlen() && target_info.is_agg) {
        CHECK(target_info.agg_kind == kSAMPLE);
        auto ptr1 = rowwise_targets_ptr;
        auto slot_idx = target_slot_idx;
        auto ptr2 = ptr1 + query_mem_desc_.getPaddedSlotWidthBytes(slot_idx);
        auto offset = *reinterpret_cast<const int64_t*>(ptr1);

        const auto& elem_ti = target_info.sql_type.get_elem_type();
        size_t length_to_elems =
            target_info.sql_type.is_string() || target_info.sql_type.is_geometry()
                ? 1
                : elem_ti.get_size();
        if (target_info.sql_type.is_geometry()) {
          for (int j = 0; j < target_info.sql_type.get_physical_coord_cols(); j++) {
            if (j > 0) {
              ptr1 = ptr2 + query_mem_desc_.getPaddedSlotWidthBytes(slot_idx + 1);
              ptr2 = ptr1 + query_mem_desc_.getPaddedSlotWidthBytes(slot_idx + 2);
              slot_idx += 2;
              length_to_elems = 4;
            }
            if (offset == -1) {
              *reinterpret_cast<int64_t*>(ptr1) = 0;
              *reinterpret_cast<int64_t*>(ptr2) = 0;
              continue;
            }
            if (offset < 0 ||
                static_cast<uint64_t>(offset) >= serialized_varlen_buffer.size()) {
              throw std::runtime_error(
                  "Serialized ResultSet aggregate varlen index is out of range");
            }
            const auto& varlen_bytes_str = serialized_varlen_buffer[offset++];
            const auto str_ptr =
                reinterpret_cast<const int8_t*>(varlen_bytes_str.c_str());
            CHECK(ptr1);
            *reinterpret_cast<int64_t*>(ptr1) = reinterpret_cast<const int64_t>(str_ptr);
            CHECK(ptr2);
            *reinterpret_cast<int64_t*>(ptr2) =
                static_cast<int64_t>(varlen_bytes_str.size() / length_to_elems);
          }
        } else {
          if (offset == -1) {
            *reinterpret_cast<int64_t*>(ptr1) = 0;
            *reinterpret_cast<int64_t*>(ptr2) = 0;
          } else {
            if (offset < 0 ||
                static_cast<uint64_t>(offset) >= serialized_varlen_buffer.size()) {
              throw std::runtime_error(
                  "Serialized ResultSet aggregate varlen index is out of range");
            }
            const auto& varlen_bytes_str = serialized_varlen_buffer[offset];
            const auto str_ptr =
                reinterpret_cast<const int8_t*>(varlen_bytes_str.c_str());
            CHECK(ptr1);
            *reinterpret_cast<int64_t*>(ptr1) = reinterpret_cast<const int64_t>(str_ptr);
            CHECK(ptr2);
            *reinterpret_cast<int64_t*>(ptr2) =
                static_cast<int64_t>(varlen_bytes_str.size() / length_to_elems);
          }
        }
      }

      rowwise_targets_ptr = advance_target_ptr_row_wise(
          rowwise_targets_ptr, target_info, target_slot_idx, query_mem_desc_, false);
      target_slot_idx = advance_slot(target_slot_idx, target_info, false);
    }
  }

  return;
}

namespace {

#define mapd_cas(address, compare, val) __sync_val_compare_and_swap(address, compare, val)

GroupValueInfo get_matching_group_value_columnar_reduction(int64_t* groups_buffer,
                                                           const size_t h,
                                                           const int64_t* key,
                                                           const uint32_t key_qw_count,
                                                           const size_t entry_count) {
  auto off = h;
  const auto old_key = mapd_cas(&groups_buffer[off], EMPTY_KEY_64, *key);
  if (old_key == EMPTY_KEY_64) {
    for (size_t i = 0; i < key_qw_count; ++i) {
      groups_buffer[off] = key[i];
      off += entry_count;
    }
    return {&groups_buffer[off], true};
  }
  off = h;
  for (size_t i = 0; i < key_qw_count; ++i) {
    if (groups_buffer[off] != key[i]) {
      return {nullptr, true};
    }
    off += entry_count;
  }
  return {&groups_buffer[off], false};
}

#undef mapd_cas

// TODO(alex): fix synchronization when we enable it
GroupValueInfo get_group_value_columnar_reduction(int64_t* groups_buffer,
                                                  const size_t groups_buffer_entry_count,
                                                  const int64_t* key,
                                                  const uint32_t key_qw_count) {
  size_t h = baseline_reduction_hash(key, key_qw_count, sizeof(int64_t)) %
             groups_buffer_entry_count;
  auto matching_gvi = get_matching_group_value_columnar_reduction(
      groups_buffer, h, key, key_qw_count, groups_buffer_entry_count);
  if (matching_gvi.first) {
    return matching_gvi;
  }
  size_t h_probe = (h + 1) % groups_buffer_entry_count;
  while (h_probe != h) {
    matching_gvi = get_matching_group_value_columnar_reduction(
        groups_buffer, h_probe, key, key_qw_count, groups_buffer_entry_count);
    if (matching_gvi.first) {
      return matching_gvi;
    }
    h_probe = (h_probe + 1) % groups_buffer_entry_count;
  }
  return {nullptr, true};
}

#define cas_cst(ptr, expected, desired) \
  __atomic_compare_exchange_n(          \
      ptr, expected, desired, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)
#define store_cst(ptr, val) __atomic_store_n(ptr, val, __ATOMIC_RELEASE)
#define load_cst(ptr) __atomic_load_n(ptr, __ATOMIC_ACQUIRE)

template <typename T = int64_t>
GroupValueInfo get_matching_group_value_reduction(
    int64_t* groups_buffer,
    const size_t h,
    const T* key,
    const uint32_t key_count,
    const QueryMemoryDescriptor& query_mem_desc,
    const int64_t* that_buff_i64,
    const size_t that_entry_idx,
    const size_t that_entry_count,
    const size_t row_size_quad) {
  auto off = h * row_size_quad;
  T empty_key = get_empty_key<T>();
  T write_pending = get_empty_key<T>() - 1;
  auto row_ptr = reinterpret_cast<T*>(groups_buffer + off);
  const auto slot_off_quad = get_slot_off_quad(query_mem_desc);
  const bool success = cas_cst(row_ptr, &empty_key, write_pending);
  if (success) {
    fill_slots(groups_buffer + off + slot_off_quad,
               query_mem_desc.getEntryCount(),
               that_buff_i64,
               that_entry_idx,
               that_entry_count,
               query_mem_desc);
    if (key_count > 1) {
      memcpy(row_ptr + 1, key + 1, (key_count - 1) * sizeof(T));
    }
    store_cst(row_ptr, *key);
    return {groups_buffer + off + slot_off_quad, true};
  }
  while (load_cst(row_ptr) == write_pending) {
    if (UNLIKELY(reduction_interrupted())) {
      throw QueryExecutionError(ErrorCode::INTERRUPTED);
    }
    // spin until the winning thread has finished writing the entire key and the init
    // value
  }
  for (size_t i = 0; i < key_count; ++i) {
    if (load_cst(row_ptr + i) != key[i]) {
      return {nullptr, true};
    }
  }
  return {groups_buffer + off + slot_off_quad, false};
}

#undef load_cst
#undef store_cst
#undef cas_cst

inline GroupValueInfo get_matching_group_value_reduction(
    int64_t* groups_buffer,
    const size_t h,
    const int64_t* key,
    const uint32_t key_count,
    const size_t key_width,
    const QueryMemoryDescriptor& query_mem_desc,
    const int64_t* that_buff_i64,
    const size_t that_entry_idx,
    const size_t that_entry_count,
    const size_t row_size_quad) {
  switch (key_width) {
    case 4:
      return get_matching_group_value_reduction(groups_buffer,
                                                h,
                                                reinterpret_cast<const int32_t*>(key),
                                                key_count,
                                                query_mem_desc,
                                                that_buff_i64,
                                                that_entry_idx,
                                                that_entry_count,
                                                row_size_quad);
    case 8:
      return get_matching_group_value_reduction(groups_buffer,
                                                h,
                                                key,
                                                key_count,
                                                query_mem_desc,
                                                that_buff_i64,
                                                that_entry_idx,
                                                that_entry_count,
                                                row_size_quad);
    default:
      CHECK(false);
      return {nullptr, true};
  }
}

}  // namespace

GroupValueInfo result_set::get_group_value_reduction(
    int64_t* groups_buffer,
    const size_t groups_buffer_entry_count,
    const int64_t* key,
    const uint32_t key_count,
    const size_t key_width,
    const QueryMemoryDescriptor& query_mem_desc,
    const int64_t* that_buff_i64,
    const size_t that_entry_idx,
    const size_t that_entry_count,
    const size_t row_size_quad) {
  size_t h =
      baseline_reduction_hash(key, key_count, key_width) % groups_buffer_entry_count;
  auto matching_gvi = get_matching_group_value_reduction(groups_buffer,
                                                         h,
                                                         key,
                                                         key_count,
                                                         key_width,
                                                         query_mem_desc,
                                                         that_buff_i64,
                                                         that_entry_idx,
                                                         that_entry_count,
                                                         row_size_quad);
  if (matching_gvi.first) {
    return matching_gvi;
  }
  size_t h_probe = (h + 1) % groups_buffer_entry_count;
  size_t probe_count = 1;
  while (h_probe != h) {
    if (UNLIKELY((++probe_count & 0xFFFF) == 0 && reduction_interrupted())) {
      throw QueryExecutionError(ErrorCode::INTERRUPTED);
    }
    matching_gvi = get_matching_group_value_reduction(groups_buffer,
                                                      h_probe,
                                                      key,
                                                      key_count,
                                                      key_width,
                                                      query_mem_desc,
                                                      that_buff_i64,
                                                      that_entry_idx,
                                                      that_entry_count,
                                                      row_size_quad);
    if (matching_gvi.first) {
      return matching_gvi;
    }
    h_probe = (h_probe + 1) % groups_buffer_entry_count;
  }
  return {nullptr, true};
}

// Reduces entry at position that_entry_idx in that_buff into this_buff. This is
// the baseline layout, so the position in this_buff isn't known to be that_entry_idx.
void ResultSetStorage::reduceOneEntryBaseline(int8_t* this_buff,
                                              const int8_t* that_buff,
                                              const size_t that_entry_idx,
                                              const size_t that_entry_count,
                                              const ResultSetStorage& that) const {
  if (g_enable_dynamic_watchdog) {
    check_watchdog_with_seed(that_entry_idx);
  }
  const auto key_count = query_mem_desc_.getGroupbyColCount();
  CHECK(query_mem_desc_.getQueryDescriptionType() ==
        QueryDescriptionType::GroupByBaselineHash);
  CHECK(!query_mem_desc_.hasKeylessHash());
  CHECK(query_mem_desc_.didOutputColumnar());
  const auto key_off = key_offset_colwise(that_entry_idx, 0, that_entry_count);
  if (that.isEmptyEntry(that_entry_idx, that_buff)) {
    return;
  }
  auto this_buff_i64 = reinterpret_cast<int64_t*>(this_buff);
  auto that_buff_i64 = reinterpret_cast<const int64_t*>(that_buff);
  const auto key = make_key(&that_buff_i64[key_off], that_entry_count, key_count);
  auto [this_entry_slots, empty_entry] = get_group_value_columnar_reduction(
      this_buff_i64, query_mem_desc_.getEntryCount(), &key[0], key_count);
  CHECK(this_entry_slots);
  if (empty_entry) {
    fill_slots(this_entry_slots,
               query_mem_desc_.getEntryCount(),
               that_buff_i64,
               that_entry_idx,
               that_entry_count,
               query_mem_desc_);
    return;
  }
  reduceOneEntrySlotsBaseline(
      this_entry_slots, that_buff_i64, that_entry_idx, that_entry_count, that);
}

void ResultSetStorage::reduceOneEntrySlotsBaseline(int64_t* this_entry_slots,
                                                   const int64_t* that_buff,
                                                   const size_t that_entry_idx,
                                                   const size_t that_entry_count,
                                                   const ResultSetStorage& that) const {
  CHECK(query_mem_desc_.didOutputColumnar());
  const auto key_count = query_mem_desc_.getGroupbyColCount();
  size_t j = 0;
  size_t init_agg_val_idx = 0;
  for (size_t target_logical_idx = 0; target_logical_idx < targets_.size();
       ++target_logical_idx) {
    const auto& target_info = targets_[target_logical_idx];
    const auto that_slot_off = slot_offset_colwise(
        that_entry_idx, init_agg_val_idx, key_count, that_entry_count);
    const auto this_slot_off = init_agg_val_idx * query_mem_desc_.getEntryCount();
    reduceOneSlotBaseline(this_entry_slots,
                          this_slot_off,
                          that_buff,
                          that_entry_count,
                          that_slot_off,
                          target_info,
                          target_logical_idx,
                          j,
                          init_agg_val_idx,
                          that);
    if (query_mem_desc_.targetGroupbyIndicesSize() == 0) {
      init_agg_val_idx = advance_slot(init_agg_val_idx, target_info, false);
    } else {
      if (query_mem_desc_.getTargetGroupbyIndex(target_logical_idx) < 0) {
        init_agg_val_idx = advance_slot(init_agg_val_idx, target_info, false);
      }
    }
    j = advance_slot(j, target_info, false);
  }
}

void ResultSetStorage::reduceOneSlotBaseline(int64_t* this_buff,
                                             const size_t this_slot,
                                             const int64_t* that_buff,
                                             const size_t that_entry_count,
                                             const size_t that_slot,
                                             const TargetInfo& target_info,
                                             const size_t target_logical_idx,
                                             const size_t target_slot_idx,
                                             const size_t init_agg_val_idx,
                                             const ResultSetStorage& that) const {
  CHECK(query_mem_desc_.didOutputColumnar());
  if (is_wide_decimal_aggregate(target_info.wide_decimal_layout)) {
    wide_decimal_aggregate::merge_strided_shared(
        target_info.wide_decimal_layout,
        reinterpret_cast<uint64_t*>(this_buff + this_slot),
        query_mem_desc_.getEntryCount(),
        reinterpret_cast<const uint64_t*>(that_buff + that_slot),
        that_entry_count);
    return;
  }
  int8_t* this_ptr2{nullptr};
  const int8_t* that_ptr2{nullptr};
  if (target_info.is_agg &&
      (target_info.agg_kind == kAVG ||
       (target_info.agg_kind == kSAMPLE && target_info.sql_type.is_varlen()))) {
    const auto this_count_off = query_mem_desc_.getEntryCount();
    const auto that_count_off = that_entry_count;
    this_ptr2 = reinterpret_cast<int8_t*>(&this_buff[this_slot + this_count_off]);
    that_ptr2 = reinterpret_cast<const int8_t*>(&that_buff[that_slot + that_count_off]);
  }
  reduceOneSlot(reinterpret_cast<int8_t*>(&this_buff[this_slot]),
                this_ptr2,
                reinterpret_cast<const int8_t*>(&that_buff[that_slot]),
                that_ptr2,
                target_info,
                target_logical_idx,
                target_slot_idx,
                init_agg_val_idx,
                that,
                target_slot_idx,  // dummy, for now
                {});
}

// During the reduction of two result sets using the baseline strategy, we first create a
// big enough buffer to hold the entries for both and we move the entries from the first
// into it before doing the reduction as usual (into the first buffer).
template <class KeyType>
void ResultSetStorage::moveEntriesToBuffer(int8_t* new_buff,
                                           const size_t new_entry_count) const {
  CHECK(!query_mem_desc_.hasKeylessHash());
  CHECK_GT(new_entry_count, query_mem_desc_.getEntryCount());
  auto new_buff_i64 = reinterpret_cast<int64_t*>(new_buff);
  const auto key_count = query_mem_desc_.getGroupbyColCount();
  CHECK(QueryDescriptionType::GroupByBaselineHash ==
        query_mem_desc_.getQueryDescriptionType());
  const auto src_buff = reinterpret_cast<const int64_t*>(buff_);
  const auto row_qw_count = get_row_qw_count(query_mem_desc_);
  const auto key_byte_width = query_mem_desc_.getEffectiveKeyWidth();

  if (use_multithreaded_reduction(query_mem_desc_.getEntryCount())) {
    const size_t thread_count = cpu_threads();
    std::vector<std::future<void>> move_threads;

    for (size_t thread_idx = 0; thread_idx < thread_count; ++thread_idx) {
      const auto thread_entry_count =
          (query_mem_desc_.getEntryCount() + thread_count - 1) / thread_count;
      const auto start_index = thread_idx * thread_entry_count;
      const auto end_index =
          std::min(start_index + thread_entry_count, query_mem_desc_.getEntryCount());
      move_threads.emplace_back(std::async(
          std::launch::async,
          [this,
           src_buff,
           new_buff_i64,
           new_entry_count,
           start_index,
           end_index,
           key_count,
           row_qw_count,
           key_byte_width] {
            for (size_t entry_idx = start_index; entry_idx < end_index; ++entry_idx) {
              moveOneEntryToBuffer<KeyType>(entry_idx,
                                            new_buff_i64,
                                            new_entry_count,
                                            key_count,
                                            row_qw_count,
                                            src_buff,
                                            key_byte_width);
            }
          }));
    }
    for (auto& move_thread : move_threads) {
      move_thread.wait();
    }
    for (auto& move_thread : move_threads) {
      move_thread.get();
    }
  } else {
    for (size_t entry_idx = 0; entry_idx < query_mem_desc_.getEntryCount(); ++entry_idx) {
      moveOneEntryToBuffer<KeyType>(entry_idx,
                                    new_buff_i64,
                                    new_entry_count,
                                    key_count,
                                    row_qw_count,
                                    src_buff,
                                    key_byte_width);
    }
  }
}

template <class KeyType>
void ResultSetStorage::moveOneEntryToBuffer(const size_t entry_index,
                                            int64_t* new_buff_i64,
                                            const size_t new_entry_count,
                                            const size_t key_count,
                                            const size_t row_qw_count,
                                            const int64_t* src_buff,
                                            const size_t key_byte_width) const {
  const auto key_off =
      query_mem_desc_.didOutputColumnar()
          ? key_offset_colwise(entry_index, 0, query_mem_desc_.getEntryCount())
          : row_qw_count * entry_index;
  const auto key_ptr = reinterpret_cast<const KeyType*>(&src_buff[key_off]);
  if (*key_ptr == get_empty_key<KeyType>()) {
    return;
  }
  int64_t* new_entries_ptr{nullptr};
  if (query_mem_desc_.didOutputColumnar()) {
    const auto key =
        make_key(&src_buff[key_off], query_mem_desc_.getEntryCount(), key_count);
    new_entries_ptr =
        get_group_value_columnar(new_buff_i64, new_entry_count, &key[0], key_count);
  } else {
    new_entries_ptr = get_group_value(new_buff_i64,
                                      new_entry_count,
                                      &src_buff[key_off],
                                      key_count,
                                      key_byte_width,
                                      row_qw_count);
  }
  CHECK(new_entries_ptr);
  fill_slots(new_entries_ptr,
             new_entry_count,
             src_buff,
             entry_index,
             query_mem_desc_.getEntryCount(),
             query_mem_desc_);
}

void ResultSet::initializeStorage() const {
  auto timer = DEBUG_TIMER(__func__);
  if (query_mem_desc_.didOutputColumnar()) {
    storage_->initializeColWise();
  } else {
    storage_->initializeRowWise();
  }
}

ResultSet* ResultSetManager::reduce(std::vector<ResultSet*>& result_sets,
                                    const size_t executor_id) {
  return reduce(result_sets, executor_id, BaselineDestination::NewTable);
}

// Own a fresh destination when a kernel baseline table cannot be reused.
ResultSet* ResultSetManager::reduce(std::vector<ResultSet*>& result_sets,
                                    const size_t executor_id,
                                    const BaselineDestination baseline_destination) {
  CHECK(!result_sets.empty());
  auto result_rs = result_sets.front();
  // A GPU result may deliberately defer its host copy. CPU reduction must never use
  // the placeholder storage as its destination.
  result_rs->materializeDeviceColumnarCpuStorageIfNeeded();
  CHECK(result_rs->storage_);
  auto& first_result = *result_rs->storage_;
  auto result = &first_result;
  const auto row_set_mem_owner = result_rs->row_set_mem_owner_;
  size_t first_result_set_to_reduce = 1;
  for (const auto result_set : result_sets) {
    CHECK_EQ(row_set_mem_owner, result_set->row_set_mem_owner_);
  }
  if (first_result.query_mem_desc_.getQueryDescriptionType() ==
      QueryDescriptionType::GroupByBaselineHash) {
    const auto token = unitary_reduction_interrupt(executor_id, row_set_mem_owner.get());
    size_t occupied = 0;
    size_t max_source_capacity = 1;
    const bool default_reduction = !g_enable_result_reduction_pipeline &&
                                   !g_enable_partitioned_baseline_gpu_reduction;
    bool reusable = default_reduction &&
                    baseline_destination == BaselineDestination::ReuseKernelTableIfItFits;
    const auto has_kernel_slots = [](const ResultSet* source) {
      return !source->hasMultipleStorages() && !source->isTruncated() &&
             source->isPermutationBufferEmpty() &&
             !source->isBaselineHashDenseForReduction();
    };
    const auto first_capacity = first_result.getEntryCount();
    for (const auto source : result_sets) {
      const auto* storage = source->getStorage();
      CHECK(storage);
      max_source_capacity = std::max(max_source_capacity, storage->getEntryCount());
      reusable = reusable && has_kernel_slots(source);
    }
    const auto& desc = first_result.getQueryMemDesc();
    const auto* second_storage =
        reusable && result_sets.size() == 2 ? result_sets[1]->getStorage() : nullptr;
    if (second_storage && first_capacity && !desc.didOutputColumnar() &&
        first_capacity == second_storage->getEntryCount() &&
        desc == second_storage->getQueryMemDesc() &&
        result_set_reduction::has_comparable_baseline_keys(desc)) {
      occupied = desc.getEffectiveKeyWidth() == 4
                     ? rowwise_baseline_upper_bound<int32_t>(
                           first_result, *second_storage, executor_id, token.get())
                     : rowwise_baseline_upper_bound<int64_t>(
                           first_result, *second_storage, executor_id, token.get());
    } else {
      // Count physical entries, never a LIMIT/OFFSET-truncated logical row count.
      for (const auto source : result_sets) {
        const auto* storage = source->getStorage();
        size_t rows = storage->getEntryCount();
        if (default_reduction && has_kernel_slots(source)) {
          rows = 0;
          for (size_t i = 0; i < storage->getEntryCount(); ++i) {
            rows += !storage->isEmptyEntry(i);
          }
        }
        if (rows > std::numeric_limits<size_t>::max() - occupied) {
          throw std::overflow_error("Baseline reduction row count overflow");
        }
        occupied += rows;
      }
    }
    if (second_storage && desc.didOutputColumnar() && first_capacity &&
        first_capacity == max_source_capacity && occupied > first_capacity) {
      // Bound probe pressure: unlike already-admitted merges, a decision based
      // on overlap must leave at least one eighth of the destination vacant.
      occupied -= prove_columnar_baseline_overlap(
          first_result,
          *second_storage,
          occupied - baseline_overlap_limit(first_capacity),
          executor_id,
          token.get(),
          [&](size_t i) {
            return !first_result.isEmptyEntry(i) && !second_storage->isEmptyEntry(i);
          });
    }
    if (!reusable || max_source_capacity > first_result.getEntryCount() ||
        occupied > first_result.getEntryCount()) {
      if (occupied > std::numeric_limits<size_t>::max() / 2) {
        throw std::overflow_error("Baseline reduction capacity overflow");
      }
      auto query_mem_desc = first_result.query_mem_desc_;
      query_mem_desc.setEntryCount(std::max(max_source_capacity, occupied * 2));
      rs_.reset(new ResultSet(first_result.targets_,
                              ExecutorDeviceType::CPU,
                              query_mem_desc,
                              row_set_mem_owner,
                              0,
                              0));
      rs_->allocateStorage(first_result.target_init_vals_);
      rs_->initializeStorage();
      result = rs_->storage_.get();
      result_rs = rs_.get();
      first_result_set_to_reduce = 0;
    }
    VLOG(1) << "CPU baseline reduction: destination="
            << (result == &first_result ? "in_place" : "new_table")
            << " capacity=" << result->getEntryCount()
            << " first_capacity=" << first_result.getEntryCount()
            << " union_upper_bound=" << occupied << " sources=" << result_sets.size();
  }

  auto& serialized_varlen_buffer = result_sets.front()->serialized_varlen_buffer_;
  if (!serialized_varlen_buffer.empty()) {
    CHECK_EQ(first_result_set_to_reduce, size_t(1));
    result->rewriteAggregateBufferOffsets(serialized_varlen_buffer.front());
    for (auto result_it = result_sets.begin() + 1; result_it != result_sets.end();
         ++result_it) {
      auto& result_serialized_varlen_buffer = (*result_it)->serialized_varlen_buffer_;
      CHECK_EQ(result_serialized_varlen_buffer.size(), size_t(1));
      serialized_varlen_buffer.emplace_back(
          std::move(result_serialized_varlen_buffer.front()));
    }
  }

  ResultSetReductionJIT reduction_jit(result_rs->getQueryMemDesc(),
                                      result_rs->getTargetInfos(),
                                      result_rs->getTargetInitVals(),
                                      executor_id);
  auto reduction_code = reduction_jit.codegen();
  size_t ctr = first_result_set_to_reduce;
  for (auto result_it = result_sets.begin() + first_result_set_to_reduce;
       result_it != result_sets.end();
       ++result_it) {
    const auto* source_storage = (*result_it)->getStorage();
    CHECK(source_storage);
    if (!serialized_varlen_buffer.empty()) {
      result->reduce(*source_storage,
                     serialized_varlen_buffer[ctr++],
                     reduction_code,
                     executor_id,
                     row_set_mem_owner.get());
    } else {
      result->reduce(
          *source_storage, {}, reduction_code, executor_id, row_set_mem_owner.get());
    }
  }
  // CPU reduction mutates the returned storage. Any retained device representation
  // describes the pre-reduction rows and must not be exposed to a downstream GPU step.
  result_rs->clearDeviceColumnarBufferFragments();
  result_rs->clearDeviceRowwiseBufferFragments();
  result_rs->markDeviceColumnarCpuStorageValid();
  result_rs->invalidateCachedRowCount();
  return result_rs;
}

std::shared_ptr<ResultSet> ResultSetManager::getOwnResultSet() {
  return rs_;
}

void ResultSetManager::rewriteVarlenAggregates(ResultSet* result_rs) {
  auto& result_storage = result_rs->storage_;
  result_storage->rewriteAggregateBufferOffsets(
      result_rs->serialized_varlen_buffer_.front());
}

void ResultSetStorage::fillOneEntryRowWise(const std::vector<int64_t>& entry) {
  const auto slot_count = query_mem_desc_.getBufferColSlotCount();
  const auto key_count = query_mem_desc_.getGroupbyColCount();
  CHECK_EQ(slot_count + key_count, entry.size());
  auto this_buff = reinterpret_cast<int64_t*>(buff_);
  CHECK(!query_mem_desc_.didOutputColumnar());
  CHECK_EQ(size_t(1), query_mem_desc_.getEntryCount());
  const auto key_off = key_offset_rowwise(0, key_count, slot_count);
  CHECK_EQ(query_mem_desc_.getEffectiveKeyWidth(), sizeof(int64_t));
  for (size_t i = 0; i < key_count; ++i) {
    this_buff[key_off + i] = entry[i];
  }
  const auto first_slot_off = slot_offset_rowwise(0, 0, key_count, slot_count);
  for (size_t i = 0; i < target_init_vals_.size(); ++i) {
    this_buff[first_slot_off + i] = entry[key_count + i];
  }
}

void ResultSetStorage::initializeRowWise() const {
  auto timer = DEBUG_TIMER(__func__);
  const auto key_count = query_mem_desc_.getGroupbyColCount();
  const auto row_size = get_row_bytes(query_mem_desc_);
  CHECK_EQ(row_size % 8, 0u);
  const auto key_bytes_with_padding =
      align_to_int64(get_key_bytes_rowwise(query_mem_desc_));
  CHECK(!query_mem_desc_.hasKeylessHash());

  const auto entry_count = query_mem_desc_.getEntryCount();

  // Grain size dictates the minimum unit of parallelism for a tbb loop
  // This calculation is based on the rule of thumb that tbb units of parallelism
  // should take on the order of 100 microseconds, and we've measured initialization
  // to take roughly take 2-3 nanoseconds per row
  const size_t grain_size = size_t(30000);

  switch (query_mem_desc_.getEffectiveKeyWidth()) {
    case 4: {
      tbb::parallel_for(
          tbb::blocked_range<size_t>(0, entry_count, grain_size),
          [&](const tbb::blocked_range<size_t>& range) {
            for (size_t i = range.begin(); i != range.end(); ++i) {
              auto row_ptr = buff_ + i * row_size;
              fill_empty_key_32(reinterpret_cast<int32_t*>(row_ptr), key_count);
              auto slot_ptr =
                  reinterpret_cast<int64_t*>(row_ptr + key_bytes_with_padding);
              for (size_t j = 0; j < target_init_vals_.size(); ++j) {
                slot_ptr[j] = target_init_vals_[j];
              }
            }
          });
      break;
    }
    case 8: {
      tbb::parallel_for(
          tbb::blocked_range<size_t>(0, entry_count, grain_size),
          [&](const tbb::blocked_range<size_t>& range) {
            for (size_t i = range.begin(); i != range.end(); ++i) {
              auto row_ptr = buff_ + i * row_size;
              fill_empty_key_64(reinterpret_cast<int64_t*>(row_ptr), key_count);
              auto slot_ptr =
                  reinterpret_cast<int64_t*>(row_ptr + key_bytes_with_padding);
              for (size_t j = 0; j < target_init_vals_.size(); ++j) {
                slot_ptr[j] = target_init_vals_[j];
              }
            }
          });
      break;
    }
    default:
      CHECK(false);
  }
}

void ResultSetStorage::fillOneEntryColWise(const std::vector<int64_t>& entry) {
  CHECK(query_mem_desc_.didOutputColumnar());
  CHECK_EQ(size_t(1), query_mem_desc_.getEntryCount());
  const auto slot_count = query_mem_desc_.getBufferColSlotCount();
  const auto key_count = query_mem_desc_.getGroupbyColCount();
  CHECK_EQ(slot_count + key_count, entry.size());
  auto this_buff = reinterpret_cast<int64_t*>(buff_);

  for (size_t i = 0; i < key_count; i++) {
    const auto key_offset = key_offset_colwise(0, i, 1);
    this_buff[key_offset] = entry[i];
  }

  for (size_t i = 0; i < target_init_vals_.size(); i++) {
    const auto slot_offset = slot_offset_colwise(0, i, key_count, 1);
    this_buff[slot_offset] = entry[key_count + i];
  }
}

void ResultSetStorage::initializeColWise() const {
  auto timer = DEBUG_TIMER(__func__);
  const auto key_count = query_mem_desc_.getGroupbyColCount();
  auto this_buff = reinterpret_cast<int64_t*>(buff_);
  CHECK(!query_mem_desc_.hasKeylessHash());

  const size_t entry_count = query_mem_desc_.getEntryCount();
  const size_t num_targets = target_init_vals_.size();

  // Grain size dictates the minimum unit of parallelism for a tbb loop
  // This calculation is based on the rule of thumb that tbb units of parallelism
  // should take on the order of 100 microseconds, and we've measured initialization
  // to take roughly take 2-3 nanoseconds per row
  const size_t grain_size = size_t(30000);

  // Key initialization
  for (size_t key_idx = 0; key_idx < key_count; ++key_idx) {
    const auto first_key_off = key_offset_colwise(0, key_idx, entry_count);
    tbb::parallel_for(tbb::blocked_range<size_t>(0, entry_count, grain_size),
                      [&](const tbb::blocked_range<size_t>& range) {
                        for (size_t row_idx = range.begin(); row_idx != range.end();
                             ++row_idx) {
                          this_buff[first_key_off + row_idx] = EMPTY_KEY_64;
                        }
                      });
  }

  for (size_t target_idx = 0; target_idx < num_targets; ++target_idx) {
    const auto first_val_off = slot_offset_colwise(0, target_idx, key_count, entry_count);
    tbb::parallel_for(
        tbb::blocked_range<size_t>(0, entry_count, grain_size),
        [&](const tbb::blocked_range<size_t>& range) {
          for (size_t row_idx = range.begin(); row_idx != range.end(); ++row_idx) {
            this_buff[first_val_off + row_idx] = target_init_vals_[target_idx];
          }
        });
  }
}

void ResultSetStorage::initializeBaselineValueSlots(int64_t* entry_slots) const {
  CHECK(entry_slots);
  if (query_mem_desc_.didOutputColumnar()) {
    size_t slot_off = 0;
    for (size_t j = 0; j < target_init_vals_.size(); ++j) {
      entry_slots[slot_off] = target_init_vals_[j];
      slot_off += query_mem_desc_.getEntryCount();
    }
  } else {
    for (size_t j = 0; j < target_init_vals_.size(); ++j) {
      entry_slots[j] = target_init_vals_[j];
    }
  }
}

#define AGGREGATE_ONE_VALUE(                                                      \
    agg_kind__, val_ptr__, other_ptr__, chosen_bytes__, agg_info__)               \
  do {                                                                            \
    const auto sql_type = get_compact_type(agg_info__);                           \
    if (sql_type.is_fp()) {                                                       \
      if (chosen_bytes__ == sizeof(float)) {                                      \
        agg_##agg_kind__##_float(reinterpret_cast<int32_t*>(val_ptr__),           \
                                 *reinterpret_cast<const float*>(other_ptr__));   \
      } else {                                                                    \
        agg_##agg_kind__##_double(reinterpret_cast<int64_t*>(val_ptr__),          \
                                  *reinterpret_cast<const double*>(other_ptr__)); \
      }                                                                           \
    } else {                                                                      \
      if (chosen_bytes__ == sizeof(int32_t)) {                                    \
        auto val_ptr = reinterpret_cast<int32_t*>(val_ptr__);                     \
        auto other_ptr = reinterpret_cast<const int32_t*>(other_ptr__);           \
        agg_##agg_kind__##_int32(val_ptr, *other_ptr);                            \
      } else {                                                                    \
        auto val_ptr = reinterpret_cast<int64_t*>(val_ptr__);                     \
        auto other_ptr = reinterpret_cast<const int64_t*>(other_ptr__);           \
        agg_##agg_kind__(val_ptr, *other_ptr);                                    \
      }                                                                           \
    }                                                                             \
  } while (0)

#define AGGREGATE_ONE_NULLABLE_VALUE(                                               \
    agg_kind__, val_ptr__, other_ptr__, init_val__, chosen_bytes__, agg_info__)     \
  do {                                                                              \
    if (agg_info__.skip_null_val) {                                                 \
      const auto sql_type = get_compact_type(agg_info__);                           \
      if (sql_type.is_fp()) {                                                       \
        if (chosen_bytes__ == sizeof(float)) {                                      \
          agg_##agg_kind__##_float_skip_val(                                        \
              reinterpret_cast<int32_t*>(val_ptr__),                                \
              *reinterpret_cast<const float*>(other_ptr__),                         \
              *reinterpret_cast<const float*>(may_alias_ptr(&init_val__)));         \
        } else {                                                                    \
          agg_##agg_kind__##_double_skip_val(                                       \
              reinterpret_cast<int64_t*>(val_ptr__),                                \
              *reinterpret_cast<const double*>(other_ptr__),                        \
              *reinterpret_cast<const double*>(may_alias_ptr(&init_val__)));        \
        }                                                                           \
      } else {                                                                      \
        if (chosen_bytes__ == sizeof(int32_t)) {                                    \
          int32_t* val_ptr = reinterpret_cast<int32_t*>(val_ptr__);                 \
          const int32_t* other_ptr = reinterpret_cast<const int32_t*>(other_ptr__); \
          const auto null_val = static_cast<int32_t>(init_val__);                   \
          agg_##agg_kind__##_int32_skip_val(val_ptr, *other_ptr, null_val);         \
        } else {                                                                    \
          int64_t* val_ptr = reinterpret_cast<int64_t*>(val_ptr__);                 \
          const int64_t* other_ptr = reinterpret_cast<const int64_t*>(other_ptr__); \
          const auto null_val = static_cast<int64_t>(init_val__);                   \
          agg_##agg_kind__##_skip_val(val_ptr, *other_ptr, null_val);               \
        }                                                                           \
      }                                                                             \
    } else {                                                                        \
      AGGREGATE_ONE_VALUE(                                                          \
          agg_kind__, val_ptr__, other_ptr__, chosen_bytes__, agg_info__);          \
    }                                                                               \
  } while (0)

#define AGGREGATE_ONE_COUNT(val_ptr__, other_ptr__, chosen_bytes__)   \
  do {                                                                \
    if (chosen_bytes__ == sizeof(int32_t)) {                          \
      auto val_ptr = reinterpret_cast<int32_t*>(val_ptr__);           \
      auto other_ptr = reinterpret_cast<const int32_t*>(other_ptr__); \
      agg_sum_int32(val_ptr, *other_ptr);                             \
    } else {                                                          \
      auto val_ptr = reinterpret_cast<int64_t*>(val_ptr__);           \
      auto other_ptr = reinterpret_cast<const int64_t*>(other_ptr__); \
      agg_sum(val_ptr, *other_ptr);                                   \
    }                                                                 \
  } while (0)

#define AGGREGATE_ONE_NULLABLE_COUNT(                                        \
    val_ptr__, other_ptr__, init_val__, chosen_bytes__, agg_info__)          \
  {                                                                          \
    if (agg_info__.skip_null_val) {                                          \
      const auto sql_type = get_compact_type(agg_info__);                    \
      if (sql_type.is_fp()) {                                                \
        if (chosen_bytes__ == sizeof(float)) {                               \
          agg_sum_float_skip_val(                                            \
              reinterpret_cast<int32_t*>(val_ptr__),                         \
              *reinterpret_cast<const float*>(other_ptr__),                  \
              *reinterpret_cast<const float*>(may_alias_ptr(&init_val__)));  \
        } else {                                                             \
          agg_sum_double_skip_val(                                           \
              reinterpret_cast<int64_t*>(val_ptr__),                         \
              *reinterpret_cast<const double*>(other_ptr__),                 \
              *reinterpret_cast<const double*>(may_alias_ptr(&init_val__))); \
        }                                                                    \
      } else {                                                               \
        if (chosen_bytes__ == sizeof(int32_t)) {                             \
          auto val_ptr = reinterpret_cast<int32_t*>(val_ptr__);              \
          auto other_ptr = reinterpret_cast<const int32_t*>(other_ptr__);    \
          const auto null_val = static_cast<int32_t>(init_val__);            \
          agg_sum_int32_skip_val(val_ptr, *other_ptr, null_val);             \
        } else {                                                             \
          auto val_ptr = reinterpret_cast<int64_t*>(val_ptr__);              \
          auto other_ptr = reinterpret_cast<const int64_t*>(other_ptr__);    \
          const auto null_val = static_cast<int64_t>(init_val__);            \
          agg_sum_skip_val(val_ptr, *other_ptr, null_val);                   \
        }                                                                    \
      }                                                                      \
    } else {                                                                 \
      AGGREGATE_ONE_COUNT(val_ptr__, other_ptr__, chosen_bytes__);           \
    }                                                                        \
  }

// to be used for 8/16-bit kMIN and kMAX only
#define AGGREGATE_ONE_VALUE_SMALL(                                    \
    agg_kind__, val_ptr__, other_ptr__, chosen_bytes__, agg_info__)   \
  do {                                                                \
    if (chosen_bytes__ == sizeof(int16_t)) {                          \
      auto val_ptr = reinterpret_cast<int16_t*>(val_ptr__);           \
      auto other_ptr = reinterpret_cast<const int16_t*>(other_ptr__); \
      agg_##agg_kind__##_int16(val_ptr, *other_ptr);                  \
    } else if (chosen_bytes__ == sizeof(int8_t)) {                    \
      auto val_ptr = reinterpret_cast<int8_t*>(val_ptr__);            \
      auto other_ptr = reinterpret_cast<const int8_t*>(other_ptr__);  \
      agg_##agg_kind__##_int8(val_ptr, *other_ptr);                   \
    } else {                                                          \
      UNREACHABLE();                                                  \
    }                                                                 \
  } while (0)

// to be used for 8/16-bit kMIN and kMAX only
#define AGGREGATE_ONE_NULLABLE_VALUE_SMALL(                                       \
    agg_kind__, val_ptr__, other_ptr__, init_val__, chosen_bytes__, agg_info__)   \
  do {                                                                            \
    if (agg_info__.skip_null_val) {                                               \
      if (chosen_bytes__ == sizeof(int16_t)) {                                    \
        int16_t* val_ptr = reinterpret_cast<int16_t*>(val_ptr__);                 \
        const int16_t* other_ptr = reinterpret_cast<const int16_t*>(other_ptr__); \
        const auto null_val = static_cast<int16_t>(init_val__);                   \
        agg_##agg_kind__##_int16_skip_val(val_ptr, *other_ptr, null_val);         \
      } else if (chosen_bytes == sizeof(int8_t)) {                                \
        int8_t* val_ptr = reinterpret_cast<int8_t*>(val_ptr__);                   \
        const int8_t* other_ptr = reinterpret_cast<const int8_t*>(other_ptr__);   \
        const auto null_val = static_cast<int8_t>(init_val__);                    \
        agg_##agg_kind__##_int8_skip_val(val_ptr, *other_ptr, null_val);          \
      }                                                                           \
    } else {                                                                      \
      AGGREGATE_ONE_VALUE_SMALL(                                                  \
          agg_kind__, val_ptr__, other_ptr__, chosen_bytes__, agg_info__);        \
    }                                                                             \
  } while (0)

int8_t result_set::get_width_for_slot(const size_t target_slot_idx,
                                      const bool float_argument_input,
                                      const QueryMemoryDescriptor& query_mem_desc) {
  if (float_argument_input) {
    return sizeof(float);
  }
  return query_mem_desc.getPaddedSlotWidthBytes(target_slot_idx);
}

void ResultSetStorage::reduceOneSlotSingleValue(int8_t* this_ptr1,
                                                const TargetInfo& target_info,
                                                const size_t target_slot_idx,
                                                const size_t init_agg_val_idx,
                                                const int8_t* that_ptr1) const {
  const bool float_argument_input = takes_float_argument(target_info);
  const auto chosen_bytes = result_set::get_width_for_slot(
      target_slot_idx, float_argument_input, query_mem_desc_);
  auto init_val = target_init_vals_[init_agg_val_idx];

  auto reduce = [&](auto const& size_tag) {
    using CastTarget = std::decay_t<decltype(size_tag)>;
    const auto lhs_proj_col = *reinterpret_cast<const CastTarget*>(this_ptr1);
    const auto rhs_proj_col = *reinterpret_cast<const CastTarget*>(that_ptr1);
    if (rhs_proj_col == init_val) {
      // ignore
    } else if (lhs_proj_col == init_val) {
      *reinterpret_cast<CastTarget*>(this_ptr1) = rhs_proj_col;
    } else if (lhs_proj_col != rhs_proj_col) {
      throw std::runtime_error(
          "SINGLE_VALUE_FOUND_MULTIPLE_VALUES: Multiple distinct values encountered");
    }
  };

  switch (chosen_bytes) {
    case 1: {
      CHECK(query_mem_desc_.isLogicalSizedColumnsAllowed());
      reduce(int8_t());
      break;
    }
    case 2: {
      CHECK(query_mem_desc_.isLogicalSizedColumnsAllowed());
      reduce(int16_t());
      break;
    }
    case 4: {
      reduce(int32_t());
      break;
    }
    case 8: {
      CHECK(!target_info.sql_type.is_varlen());
      reduce(int64_t());
      break;
    }
    default:
      LOG(FATAL) << "Invalid slot width: " << chosen_bytes;
  }
}

void ResultSetStorage::reduceOneSlot(
    int8_t* this_ptr1,
    int8_t* this_ptr2,
    const int8_t* that_ptr1,
    const int8_t* that_ptr2,
    const TargetInfo& target_info,
    const size_t target_logical_idx,
    const size_t target_slot_idx,
    const size_t init_agg_val_idx,
    const ResultSetStorage& that,
    const size_t first_slot_idx_for_target,
    const std::vector<std::string>& serialized_varlen_buffer) const {
  if (query_mem_desc_.targetGroupbyIndicesSize() > 0) {
    if (query_mem_desc_.getTargetGroupbyIndex(target_logical_idx) >= 0) {
      return;
    }
  }
  CHECK_LT(init_agg_val_idx, target_init_vals_.size());
  const bool float_argument_input = takes_float_argument(target_info);
  const auto chosen_bytes = result_set::get_width_for_slot(
      target_slot_idx, float_argument_input, query_mem_desc_);
  int64_t init_val = target_init_vals_[init_agg_val_idx];  // skip_val for nullable types

  if (target_info.is_agg && target_info.agg_kind == kSINGLE_VALUE) {
    reduceOneSlotSingleValue(
        this_ptr1, target_info, target_logical_idx, init_agg_val_idx, that_ptr1);
  } else if (target_info.is_agg && target_info.agg_kind != kSAMPLE) {
    switch (target_info.agg_kind) {
      case kCOUNT:
      case kCOUNT_IF:
      case kAPPROX_COUNT_DISTINCT: {
        if (is_distinct_target(target_info)) {
          CHECK_EQ(static_cast<size_t>(chosen_bytes), sizeof(int64_t));
          reduceOneCountDistinctSlot(this_ptr1, that_ptr1, target_logical_idx, that);
          break;
        }
        CHECK_EQ(int64_t(0), init_val);
        AGGREGATE_ONE_COUNT(this_ptr1, that_ptr1, chosen_bytes);
        break;
      }
      case kAVG: {
        // Ignore float argument compaction for count component for fear of its overflow
        AGGREGATE_ONE_COUNT(this_ptr2,
                            that_ptr2,
                            query_mem_desc_.getPaddedSlotWidthBytes(target_slot_idx));
      }
      // fall thru
      case kSUM:
      case kSUM_IF: {
        AGGREGATE_ONE_NULLABLE_VALUE(
            sum, this_ptr1, that_ptr1, init_val, chosen_bytes, target_info);
        break;
      }
      case kMIN: {
        if (static_cast<size_t>(chosen_bytes) <= sizeof(int16_t)) {
          AGGREGATE_ONE_NULLABLE_VALUE_SMALL(
              min, this_ptr1, that_ptr1, init_val, chosen_bytes, target_info);
        } else {
          AGGREGATE_ONE_NULLABLE_VALUE(
              min, this_ptr1, that_ptr1, init_val, chosen_bytes, target_info);
        }
        break;
      }
      case kMAX: {
        if (static_cast<size_t>(chosen_bytes) <= sizeof(int16_t)) {
          AGGREGATE_ONE_NULLABLE_VALUE_SMALL(
              max, this_ptr1, that_ptr1, init_val, chosen_bytes, target_info);
        } else {
          AGGREGATE_ONE_NULLABLE_VALUE(
              max, this_ptr1, that_ptr1, init_val, chosen_bytes, target_info);
        }
        break;
      }
      case kAPPROX_QUANTILE:
        CHECK_EQ(static_cast<int8_t>(sizeof(int64_t)), chosen_bytes);
        reduceOneApproxQuantileSlot(this_ptr1, that_ptr1, target_logical_idx, that);
        break;
      default:
        UNREACHABLE() << toString(target_info.agg_kind);
    }
  } else {
    switch (chosen_bytes) {
      case 1: {
        CHECK(query_mem_desc_.isLogicalSizedColumnsAllowed());
        const auto rhs_proj_col = *reinterpret_cast<const int8_t*>(that_ptr1);
        if (rhs_proj_col != init_val) {
          *reinterpret_cast<int8_t*>(this_ptr1) = rhs_proj_col;
        }
        break;
      }
      case 2: {
        CHECK(query_mem_desc_.isLogicalSizedColumnsAllowed());
        const auto rhs_proj_col = *reinterpret_cast<const int16_t*>(that_ptr1);
        if (rhs_proj_col != init_val) {
          *reinterpret_cast<int16_t*>(this_ptr1) = rhs_proj_col;
        }
        break;
      }
      case 4: {
        CHECK(target_info.agg_kind != kSAMPLE ||
              query_mem_desc_.isLogicalSizedColumnsAllowed());
        const auto rhs_proj_col = *reinterpret_cast<const int32_t*>(that_ptr1);
        if (rhs_proj_col != init_val) {
          *reinterpret_cast<int32_t*>(this_ptr1) = rhs_proj_col;
        }
        break;
      }
      case 8: {
        auto rhs_proj_col = *reinterpret_cast<const int64_t*>(that_ptr1);
        if ((target_info.agg_kind == kSAMPLE && target_info.sql_type.is_varlen()) &&
            !serialized_varlen_buffer.empty()) {
          if (rhs_proj_col == -1) {
            break;
          }
          if (rhs_proj_col < 0 ||
              static_cast<uint64_t>(rhs_proj_col) >= serialized_varlen_buffer.size()) {
            throw std::runtime_error(
                "Serialized ResultSet aggregate varlen index is out of range");
          }
          size_t length_to_elems{0};
          if (target_info.sql_type.is_geometry()) {
            // TODO: Assumes hard-coded sizes for geometry targets
            length_to_elems = target_slot_idx == first_slot_idx_for_target ? 1 : 4;
          } else {
            const auto& elem_ti = target_info.sql_type.get_elem_type();
            length_to_elems = target_info.sql_type.is_string() ? 1 : elem_ti.get_size();
          }
          const auto& varlen_bytes_str = serialized_varlen_buffer[rhs_proj_col];
          const auto str_ptr = reinterpret_cast<const int8_t*>(varlen_bytes_str.c_str());
          *reinterpret_cast<int64_t*>(this_ptr1) =
              reinterpret_cast<const int64_t>(str_ptr);
          *reinterpret_cast<int64_t*>(this_ptr2) =
              static_cast<int64_t>(varlen_bytes_str.size() / length_to_elems);
        } else {
          if (rhs_proj_col != init_val) {
            *reinterpret_cast<int64_t*>(this_ptr1) = rhs_proj_col;
          }
          if ((target_info.agg_kind == kSAMPLE && target_info.sql_type.is_varlen())) {
            CHECK(this_ptr2 && that_ptr2);
            *reinterpret_cast<int64_t*>(this_ptr2) =
                *reinterpret_cast<const int64_t*>(that_ptr2);
          }
        }

        break;
      }
      default:
        LOG(FATAL) << "Invalid slot width: " << chosen_bytes;
    }
  }
}

void ResultSetStorage::reduceOneApproxQuantileSlot(int8_t* this_ptr1,
                                                   const int8_t* that_ptr1,
                                                   const size_t target_logical_idx,
                                                   const ResultSetStorage& that) const {
  CHECK_LT(target_logical_idx, query_mem_desc_.getCountDistinctDescriptorsSize());
  static_assert(sizeof(int64_t) == sizeof(quantile::TDigest*));
  auto* incoming = *reinterpret_cast<quantile::TDigest* const*>(that_ptr1);
  CHECK(incoming) << "this_ptr1=" << (void*)this_ptr1
                  << ", that_ptr1=" << (void const*)that_ptr1
                  << ", target_logical_idx=" << target_logical_idx;
  if (incoming->centroids().capacity()) {
    auto* accumulator = *reinterpret_cast<quantile::TDigest**>(this_ptr1);
    CHECK(accumulator) << "this_ptr1=" << (void*)this_ptr1
                       << ", that_ptr1=" << (void const*)that_ptr1
                       << ", target_logical_idx=" << target_logical_idx;
    accumulator->allocate();
    accumulator->mergeTDigest(*incoming);
  }
}

void ResultSetStorage::reduceOneCountDistinctSlot(int8_t* this_ptr1,
                                                  const int8_t* that_ptr1,
                                                  const size_t target_logical_idx,
                                                  const ResultSetStorage& that) const {
  CHECK_LT(target_logical_idx, query_mem_desc_.getCountDistinctDescriptorsSize());
  const auto& old_count_distinct_desc =
      query_mem_desc_.getCountDistinctDescriptor(target_logical_idx);
  CHECK(old_count_distinct_desc.impl_type_ != CountDistinctImplType::Invalid);
  const auto& new_count_distinct_desc =
      that.query_mem_desc_.getCountDistinctDescriptor(target_logical_idx);
  CHECK(old_count_distinct_desc.impl_type_ == new_count_distinct_desc.impl_type_);
  CHECK(this_ptr1 && that_ptr1);
  auto old_set_ptr = reinterpret_cast<const int64_t*>(this_ptr1);
  auto new_set_ptr = reinterpret_cast<const int64_t*>(that_ptr1);
  count_distinct_set_union(
      *new_set_ptr, *old_set_ptr, new_count_distinct_desc, old_count_distinct_desc);
}

bool ResultSetStorage::reduceSingleRow(const int8_t* row_ptr,
                                       const int8_t warp_count,
                                       const bool is_columnar,
                                       const bool replace_bitmap_ptr_with_bitmap_sz,
                                       std::vector<int64_t>& agg_vals,
                                       const QueryMemoryDescriptor& query_mem_desc,
                                       const std::vector<TargetInfo>& targets,
                                       const std::vector<int64_t>& agg_init_vals) {
  const size_t agg_col_count{agg_vals.size()};
  const auto row_size = query_mem_desc.getRowSize();
  CHECK_EQ(agg_col_count, query_mem_desc.getSlotCount());
  CHECK_GE(agg_col_count, targets.size());
  CHECK_EQ(is_columnar, query_mem_desc.didOutputColumnar());
  CHECK(query_mem_desc.hasKeylessHash());
  std::vector<int64_t> partial_agg_vals(agg_col_count, 0);
  bool discard_row = true;
  for (int8_t warp_idx = 0; warp_idx < warp_count; ++warp_idx) {
    bool discard_partial_result = true;
    for (size_t target_idx = 0, agg_col_idx = 0;
         target_idx < targets.size() && agg_col_idx < agg_col_count;
         ++target_idx, ++agg_col_idx) {
      const auto& agg_info = targets[target_idx];
      const bool float_argument_input = takes_float_argument(agg_info);
      const auto chosen_bytes = float_argument_input
                                    ? sizeof(float)
                                    : query_mem_desc.getPaddedSlotWidthBytes(agg_col_idx);
      auto partial_bin_val = get_component(
          row_ptr + query_mem_desc.getColOnlyOffInBytes(agg_col_idx), chosen_bytes);
      partial_agg_vals[agg_col_idx] = partial_bin_val;
      if (is_distinct_target(agg_info)) {
        CHECK_EQ(int8_t(1), warp_count);
        CHECK(agg_info.is_agg &&
              (agg_info.agg_kind == kCOUNT || agg_info.agg_kind == kCOUNT_IF ||
               agg_info.agg_kind == kAPPROX_COUNT_DISTINCT));
        partial_bin_val = count_distinct_set_size(
            partial_bin_val, query_mem_desc.getCountDistinctDescriptor(target_idx));
        if (replace_bitmap_ptr_with_bitmap_sz) {
          partial_agg_vals[agg_col_idx] = partial_bin_val;
        }
      }
      if (kAVG == agg_info.agg_kind) {
        CHECK(agg_info.is_agg && !agg_info.is_distinct);
        ++agg_col_idx;
        partial_bin_val = partial_agg_vals[agg_col_idx] =
            get_component(row_ptr + query_mem_desc.getColOnlyOffInBytes(agg_col_idx),
                          query_mem_desc.getPaddedSlotWidthBytes(agg_col_idx));
      }
      if (agg_col_idx == static_cast<size_t>(query_mem_desc.getTargetIdxForKey()) &&
          partial_bin_val != agg_init_vals[query_mem_desc.getTargetIdxForKey()]) {
        CHECK(agg_info.is_agg);
        discard_partial_result = false;
      }
    }
    row_ptr += row_size;
    if (discard_partial_result) {
      continue;
    }
    discard_row = false;
    for (size_t target_idx = 0, agg_col_idx = 0;
         target_idx < targets.size() && agg_col_idx < agg_col_count;
         ++target_idx, ++agg_col_idx) {
      auto partial_bin_val = partial_agg_vals[agg_col_idx];
      const auto& agg_info = targets[target_idx];
      const bool float_argument_input = takes_float_argument(agg_info);
      const auto chosen_bytes = float_argument_input
                                    ? sizeof(float)
                                    : query_mem_desc.getPaddedSlotWidthBytes(agg_col_idx);
      const auto& chosen_type = get_compact_type(agg_info);
      if (agg_info.is_agg && agg_info.agg_kind != kSAMPLE) {
        try {
          switch (agg_info.agg_kind) {
            case kCOUNT:
            case kCOUNT_IF:
            case kAPPROX_COUNT_DISTINCT:
              AGGREGATE_ONE_NULLABLE_COUNT(
                  reinterpret_cast<int8_t*>(&agg_vals[agg_col_idx]),
                  reinterpret_cast<int8_t*>(&partial_agg_vals[agg_col_idx]),
                  agg_init_vals[agg_col_idx],
                  chosen_bytes,
                  agg_info);
              break;
            case kAVG:
              // Ignore float argument compaction for count component for fear of its
              // overflow
              AGGREGATE_ONE_COUNT(
                  reinterpret_cast<int8_t*>(&agg_vals[agg_col_idx + 1]),
                  reinterpret_cast<int8_t*>(&partial_agg_vals[agg_col_idx + 1]),
                  query_mem_desc.getPaddedSlotWidthBytes(agg_col_idx));
            // fall thru
            case kSUM:
            case kSUM_IF:
              AGGREGATE_ONE_NULLABLE_VALUE(
                  sum,
                  reinterpret_cast<int8_t*>(&agg_vals[agg_col_idx]),
                  reinterpret_cast<int8_t*>(&partial_agg_vals[agg_col_idx]),
                  agg_init_vals[agg_col_idx],
                  chosen_bytes,
                  agg_info);
              break;
            case kMIN:
              if (static_cast<size_t>(chosen_bytes) <= sizeof(int16_t)) {
                AGGREGATE_ONE_NULLABLE_VALUE_SMALL(
                    min,
                    reinterpret_cast<int8_t*>(&agg_vals[agg_col_idx]),
                    reinterpret_cast<int8_t*>(&partial_agg_vals[agg_col_idx]),
                    agg_init_vals[agg_col_idx],
                    chosen_bytes,
                    agg_info);
              } else {
                AGGREGATE_ONE_NULLABLE_VALUE(
                    min,
                    reinterpret_cast<int8_t*>(&agg_vals[agg_col_idx]),
                    reinterpret_cast<int8_t*>(&partial_agg_vals[agg_col_idx]),
                    agg_init_vals[agg_col_idx],
                    chosen_bytes,
                    agg_info);
              }
              break;
            case kMAX:
              if (static_cast<size_t>(chosen_bytes) <= sizeof(int16_t)) {
                AGGREGATE_ONE_NULLABLE_VALUE_SMALL(
                    max,
                    reinterpret_cast<int8_t*>(&agg_vals[agg_col_idx]),
                    reinterpret_cast<int8_t*>(&partial_agg_vals[agg_col_idx]),
                    agg_init_vals[agg_col_idx],
                    chosen_bytes,
                    agg_info);
              } else {
                AGGREGATE_ONE_NULLABLE_VALUE(
                    max,
                    reinterpret_cast<int8_t*>(&agg_vals[agg_col_idx]),
                    reinterpret_cast<int8_t*>(&partial_agg_vals[agg_col_idx]),
                    agg_init_vals[agg_col_idx],
                    chosen_bytes,
                    agg_info);
              }
              break;
            default:
              CHECK(false);
              break;
          }
        } catch (std::runtime_error& e) {
          // TODO(miyu): handle the case where chosen_bytes < 8
          LOG(ERROR) << e.what();
        }
        if (chosen_type.is_integer() || chosen_type.is_decimal()) {
          switch (chosen_bytes) {
            case 8:
              break;
            case 4: {
              int32_t ret = *reinterpret_cast<const int32_t*>(&agg_vals[agg_col_idx]);
              if (!(shared::is_any<kCOUNT, kCOUNT_IF>(agg_info.agg_kind) &&
                    ret != agg_init_vals[agg_col_idx])) {
                agg_vals[agg_col_idx] = static_cast<int64_t>(ret);
              }
              break;
            }
            default:
              CHECK(false);
          }
        }
        if (kAVG == agg_info.agg_kind) {
          ++agg_col_idx;
        }
      } else {
        if (agg_info.agg_kind == kSAMPLE) {
          CHECK(!agg_info.sql_type.is_varlen())
              << "Interleaved bins reduction not supported for variable length "
                 "arguments "
                 "to SAMPLE";
        }
        if (agg_vals[agg_col_idx]) {
          if (agg_info.agg_kind == kSAMPLE) {
            continue;
          }
          CHECK_EQ(agg_vals[agg_col_idx], partial_bin_val);
        } else {
          agg_vals[agg_col_idx] = partial_bin_val;
        }
      }
    }
  }
  return discard_row;
}
