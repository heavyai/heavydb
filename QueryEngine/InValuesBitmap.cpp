/*
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "InValuesBitmap.h"
#include "CodeGenerator.h"
#include "Execute.h"
#ifdef HAVE_CUDA
#include "GpuMemUtils.h"
#endif  // HAVE_CUDA
#include "../Parser/ParserNode.h"
#include "../Shared/checked_alloc.h"
#include "GroupByAndAggregate.h"
#include "Logger/Logger.h"
#include "QueryEngine/CodegenHelper.h"
#include "QueryEngine/QueryEngine.h"
#include "RuntimeFunctions.h"

#include <tbb/parallel_for.h>
#include <tbb/parallel_reduce.h>
#include <tbb/task_group.h>

#include <algorithm>
#include <future>
#include <limits>
#include <memory>

extern int64_t g_bitmap_memory_limit;
bool g_enable_parallel_in_values_bitmap{false};
bool g_enable_parallel_in_bitmap_uploads{false};

namespace {
constexpr size_t bitmap_grain_size = 16 * 1024;

// Schedule by total fan-out bytes. Each copy still makes its own staging decision.
constexpr bool large_bitmap_upload(size_t bytes, size_t devices, size_t threshold) {
  return devices > 1 && bytes >= threshold / devices + (threshold % devices != 0);
}
static_assert(!large_bitmap_upload(4, 0, 0));
static_assert(!large_bitmap_upload(4, 1, 0));
static_assert(large_bitmap_upload(1, 2, 0));
static_assert(!large_bitmap_upload(3, 3, 10));
static_assert(large_bitmap_upload(4, 3, 10));
static_assert(large_bitmap_upload(4, 2, 8));
static_assert(large_bitmap_upload(SIZE_MAX / 2 + 1, 2, SIZE_MAX));

struct ValueBounds {
  int64_t min{std::numeric_limits<int64_t>::max()};
  int64_t max{std::numeric_limits<int64_t>::min()};
  bool has_null{false};
};
}  // namespace

bool InValuesBitmap::shouldBuildInParallel(size_t count) {
  return g_enable_parallel_in_values_bitmap && count > bitmap_grain_size;
}

InValuesBitmap::InValuesBitmap(const std::vector<int64_t>& values,
                               const int64_t null_val,
                               const Data_Namespace::MemoryLevel memory_level,
                               Executor* executor,
                               CompilationOptions const& co,
                               std::optional<int64_t> alternate_null_val,
                               std::optional<int64_t> dict_entry_count)
    : rhs_has_null_(false)
    , alternate_null_val_(alternate_null_val)
    , dict_entry_count_(dict_entry_count)
    , null_val_(null_val)
    , memory_level_(memory_level)
    , co_(co) {
#ifdef HAVE_CUDA
  CHECK(memory_level_ == Data_Namespace::CPU_LEVEL ||
        memory_level == Data_Namespace::GPU_LEVEL);
#else
  CHECK_EQ(Data_Namespace::CPU_LEVEL, memory_level_);
#endif  // HAVE_CUDA
  if (values.empty()) {
    return;
  }
  const auto is_null = [&](int64_t value) {
    return value == null_val || (alternate_null_val_ && value == *alternate_null_val_);
  };
  // Keep short lists serial. The grain controls scheduling, not the bitmap budget.
  const tbb::blocked_range<size_t> all(0, values.size(), bitmap_grain_size);
  const bool parallel = shouldBuildInParallel(values.size());
  const auto scan = [&](const auto& range, ValueBounds bounds) {
    for (size_t i = range.begin(); i < range.end(); ++i) {
      const auto value = values[i];
      if (is_null(value)) {
        bounds.has_null = true;
      } else {
        bounds.min = std::min(bounds.min, value);
        bounds.max = std::max(bounds.max, value);
      }
    }
    return bounds;
  };
  const auto merge = [](const ValueBounds& a, const ValueBounds& b) {
    return ValueBounds{
        std::min(a.min, b.min), std::max(a.max, b.max), a.has_null || b.has_null};
  };
  // An incomplete bounds pass cannot be used to size the allocation for the fill.
  const auto bounds = [&] {
    if (!parallel) {
      return scan(all, ValueBounds{});
    }
    tbb::task_group_context context(tbb::task_group_context::isolated);
    return tbb::parallel_reduce(all, ValueBounds{}, scan, merge, context);
  }();
  min_val_ = bounds.min;
  max_val_ = bounds.max;
  rhs_has_null_ = bounds.has_null;
  if (max_val_ < min_val_) {
    CHECK_EQ(std::numeric_limits<int64_t>::max(), min_val_);
    CHECK_EQ(std::numeric_limits<int64_t>::min(), max_val_);
    CHECK(rhs_has_null_);
    return;
  }
  uint64_t const bitmap_sz_bits_minus_one =
      static_cast<uint64_t>(max_val_) - static_cast<uint64_t>(min_val_);
  if (static_cast<uint64_t>(g_bitmap_memory_limit) <= bitmap_sz_bits_minus_one) {
    throw FailedToCreateBitmap();
  }
  // bitmap_sz_bytes = ceil(bitmap_sz_bits / 8.0) = (bitmap_sz_bits-1) / 8 + 1
  uint64_t const bitmap_sz_bytes = bitmap_sz_bits_minus_one / 8 + 1;
  std::unique_ptr<int8_t, decltype(&free)> host_bitmap(
      static_cast<int8_t*>(checked_calloc(bitmap_sz_bytes, 1)), &free);
  auto cpu_bitset = host_bitmap.get();
  if (parallel) {
    tbb::task_group_context context(tbb::task_group_context::isolated);
    tbb::parallel_for(
        all,
        [&](const auto& range) {
          for (size_t i = range.begin(); i < range.end(); ++i) {
            const auto value = values[i];
            if (is_null(value)) {
              continue;
            }
            const auto bit =
                static_cast<uint64_t>(value) - static_cast<uint64_t>(min_val_);
            auto* byte = reinterpret_cast<uint8_t*>(cpu_bitset) + (bit >> 3);
            const auto mask = static_cast<uint8_t>(1u << (bit & 7));
            // Distinct IDs can share a byte. Bits only transition from zero to one;
            // skip the read-modify-write on duplicates. Readers wait for the join.
            if (!(__atomic_load_n(byte, __ATOMIC_RELAXED) & mask)) {
              __atomic_fetch_or(byte, mask, __ATOMIC_RELAXED);
            }
          }
        },
        context);
  } else {
    for (const auto value : values) {
      if (!is_null(value)) {
        agg_count_distinct_bitmap(
            reinterpret_cast<int64_t*>(&cpu_bitset), value, min_val_, 0);
      }
    }
  }
  constexpr int cpu_device_id = 0;
#ifdef HAVE_CUDA
  if (memory_level_ == Data_Namespace::GPU_LEVEL) {
    const auto& devices = executor->getAvailableDevicesToProcessQuery();
    const bool parallel_upload =
        g_enable_parallel_in_bitmap_uploads &&
        large_bitmap_upload(
            bitmap_sz_bytes, devices.size(), g_jump_buffer_min_h2d_transfer_threshold);
    // Allocation and map updates stay on the calling thread. Even on an
    // exception, the async futures join before host_bitmap goes out of scope.
    std::vector<std::future<void>> uploads;
    if (parallel_upload) {
      uploads.reserve(devices.size());
    }
    for (const auto device_id : devices) {
      auto device_allocator = executor->getCudaAllocator(device_id);
      CHECK(device_allocator);
      auto gpu_bitset = device_allocator->alloc(bitmap_sz_bytes);
      const auto copy = [=] {
        device_allocator->copyToDevice(
            gpu_bitset, cpu_bitset, bitmap_sz_bytes, "In-value bitset");
      };
      if (parallel_upload) {
        uploads.emplace_back(std::async(std::launch::async, copy));
      } else {
        copy();
      }
      bitsets_per_devices_.emplace(device_id, gpu_bitset);
    }
    for (auto& upload : uploads) {
      upload.get();
    }
    return;
  }
#else
  CHECK_EQ(1u, executor->getAvailableDevicesToProcessQuery().size());
#endif  // HAVE_CUDA
  bitsets_per_devices_.emplace(cpu_device_id, cpu_bitset);
  host_bitmap.release();
}

InValuesBitmap::~InValuesBitmap() {
  if (bitsets_per_devices_.empty()) {
    return;
  }
  if (memory_level_ == Data_Namespace::CPU_LEVEL) {
    CHECK_EQ(size_t(1), bitsets_per_devices_.size());
    free(bitsets_per_devices_.begin()->second);
  }
}

InValuesBitmap::BitIsSetParams InValuesBitmap::prepareBitIsSetParams(
    Executor* executor,
    std::unordered_map<int, std::shared_ptr<const Analyzer::Constant>> const&
        constant_owned) const {
  BitIsSetParams params;
  auto pi8_ty =
      llvm::PointerType::get(get_int_type(8, executor->cgen_state_->context_), 0);
  CodeGenerator code_generator(executor);
  params.null_val_lv =
      CodegenUtil::hoistLiteral(&code_generator,
                                co_,
                                make_datum<int64_t>(null_val_),
                                kBIGINT,
                                executor->getAvailableDevicesToProcessQuery())
          .begin()
          ->second;
  if (bitsets_per_devices_.empty()) {
    auto const zero_lvs =
        CodegenUtil::hoistLiteral(&code_generator,
                                  co_,
                                  make_datum<int64_t>(0),
                                  kBIGINT,
                                  executor->getAvailableDevicesToProcessQuery());
    params.min_val_lv = zero_lvs.begin()->second;
    params.max_val_lv = zero_lvs.begin()->second;
    params.bitmap_ptr_lv = executor->cgen_state_->ir_builder_.CreateIntToPtr(
        zero_lvs.begin()->second, pi8_ty);
  } else {
    params.min_val_lv =
        CodegenUtil::hoistLiteral(&code_generator,
                                  co_,
                                  make_datum<int64_t>(min_val_),
                                  kBIGINT,
                                  executor->getAvailableDevicesToProcessQuery())
            .begin()
            ->second;
    params.max_val_lv =
        CodegenUtil::hoistLiteral(&code_generator,
                                  co_,
                                  make_datum<int64_t>(max_val_),
                                  kBIGINT,
                                  executor->getAvailableDevicesToProcessQuery())
            .begin()
            ->second;
    std::unordered_map<int, const Analyzer::Constant*> bitmap_constants;
    for (auto& kv : constant_owned) {
      bitmap_constants.emplace(kv.first, kv.second.get());
    }
    const auto bitset_handle_lvs =
        code_generator.codegenHoistedConstants(bitmap_constants, kENCODING_NONE, {});
    CHECK_EQ(size_t(1), bitset_handle_lvs.size());
    params.bitmap_ptr_lv = executor->cgen_state_->ir_builder_.CreateIntToPtr(
        bitset_handle_lvs.front(), pi8_ty);
  }
  return params;
}

llvm::Value* InValuesBitmap::codegen(llvm::Value* needle, Executor* executor) const {
  auto cgen_state = executor->getCgenStatePtr();
  AUTOMATIC_IR_METADATA(cgen_state);
  std::unordered_map<int, std::shared_ptr<const Analyzer::Constant>> constants_owned;
  for (const auto kv : bitsets_per_devices_) {
    const int64_t bitset_handle = reinterpret_cast<int64_t>(kv.second);
    const auto bitset_handle_literal = std::dynamic_pointer_cast<Analyzer::Constant>(
        Parser::IntLiteral::analyzeValue(bitset_handle));
    CHECK(bitset_handle_literal);
    CHECK_EQ(kENCODING_NONE, bitset_handle_literal->get_type_info().get_compression());
    constants_owned.emplace(kv.first, bitset_handle_literal);
  }
  const auto needle_i64 = cgen_state->castToTypeIn(needle, 64);
  const auto null_bool_val =
      static_cast<int8_t>(inline_int_null_val(SQLTypeInfo(kBOOLEAN, false)));
  auto const func_params = prepareBitIsSetParams(executor, constants_owned);
  auto* bit_is_set = cgen_state->emitCall("bit_is_set",
                                          {func_params.bitmap_ptr_lv,
                                           needle_i64,
                                           func_params.min_val_lv,
                                           func_params.max_val_lv,
                                           func_params.null_val_lv,
                                           cgen_state->llInt(null_bool_val)});
  if (alternate_null_val_) {
    auto* is_alternate_null = cgen_state->ir_builder_.CreateICmpEQ(
        needle_i64, cgen_state->llInt(*alternate_null_val_));
    bit_is_set = cgen_state->ir_builder_.CreateSelect(
        is_alternate_null, cgen_state->llInt(null_bool_val), bit_is_set);
  }
  if (dict_entry_count_) {
    // Dictionary null group keys can be encoded as the first id outside the persisted
    // dictionary domain. Transient dictionary ids are negative below INVALID_STR_ID and
    // remain valid probe values.
    CodeGenerator code_generator(executor);
    auto generation =
        CodegenUtil::hoistLiteral(&code_generator,
                                  co_,
                                  make_datum<int64_t>(*dict_entry_count_),
                                  kBIGINT,
                                  executor->getAvailableDevicesToProcessQuery());
    auto* const is_past_generation =
        cgen_state->ir_builder_.CreateICmpSGE(needle_i64, generation.begin()->second);
    bit_is_set = cgen_state->ir_builder_.CreateSelect(
        is_past_generation, cgen_state->llInt(null_bool_val), bit_is_set);
  }
  if (!rhs_has_null_) {
    return bit_is_set;
  }
  return cgen_state->emitCall(
      "logical_or",
      {bit_is_set, cgen_state->llInt(null_bool_val), cgen_state->llInt(null_bool_val)});
}

bool InValuesBitmap::isEmpty() const {
  return bitsets_per_devices_.empty();
}

bool InValuesBitmap::hasNull() const {
  return rhs_has_null_;
}
