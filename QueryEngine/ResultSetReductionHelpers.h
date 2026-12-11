/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "GpuInitGroups.h"
#include "ResultSetBufferAccessors.h"
#include "ResultSetEntryFilter.h"

#include <limits>
#include <optional>

namespace result_set_reduction {

inline bool has_comparable_baseline_keys(const QueryMemoryDescriptor& desc) {
  if (desc.getQueryDescriptionType() != QueryDescriptionType::GroupByBaselineHash ||
      desc.hasKeylessHash() || !desc.getGroupbyColCount()) {
    return false;
  }
  const auto width = desc.getEffectiveKeyWidth();
  if (!desc.didOutputColumnar()) {
    return (width == 4 || width == 8) && get_row_bytes(desc) == desc.getRowSize();
  }
  // Columnar occupancy reads the first key at its declared width; kernel
  // hashing compares a full word from each physically word-strided column.
  return width == 8 && desc.groupColWidth(0) == 8 &&
         std::none_of(desc.groupColWidthsBegin(), desc.groupColWidthsEnd(), [](auto w) {
           return w > 8;
         });
}

inline std::optional<DeviceBaselineHashReductionSlot::Op> baseline_gpu_reduction_op(
    const TargetInfo& target_info) {
  if (target_info.wide_decimal_layout != WideDecimalLayout::None ||
      target_info.is_distinct || target_info.sql_type.is_array() ||
      target_info.sql_type.is_geometry() || target_info.sql_type.is_varlen()) {
    return std::nullopt;
  }
  if (!target_info.is_agg) {
    return std::nullopt;
  }
  switch (target_info.agg_kind) {
    case kCOUNT:
    case kCOUNT_IF:
    case kSUM:
    case kSUM_IF:
    case kAVG:
      return DeviceBaselineHashReductionSlot::Sum;
    case kMIN:
      if (target_info.sql_type.is_fp() || takes_float_argument(target_info)) {
        return std::nullopt;
      }
      return DeviceBaselineHashReductionSlot::Min;
    case kMAX:
      if (target_info.sql_type.is_fp() || takes_float_argument(target_info)) {
        return std::nullopt;
      }
      return DeviceBaselineHashReductionSlot::Max;
    default:
      return std::nullopt;
  }
}

inline std::optional<int64_t> checked_scale_decimal_value(const int64_t value,
                                                          const unsigned scale) {
  if (scale > 18) {
    return std::nullopt;
  }
  const auto unsigned_factor = exp_to_scale(scale);
  if (unsigned_factor > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    return std::nullopt;
  }
  int64_t scaled_value{0};
  if (__builtin_mul_overflow(
          value, static_cast<int64_t>(unsigned_factor), &scaled_value)) {
    return std::nullopt;
  }
  return scaled_value;
}

inline std::optional<int64_t> entry_filter_literal_as_integral_value(
    const ResultSetEntryLiteral& literal,
    const SQLTypeInfo& target_type) {
  if (literal.is_null || literal.type_info.is_fp() || target_type.is_fp()) {
    return std::nullopt;
  }
  if (literal.type_info.is_decimal()) {
    if (target_type.is_decimal()) {
      const int delta = target_type.get_scale() - literal.type_info.get_scale();
      // Rounding the literal to the target scale can change an inequality.
      return delta < 0 ? std::nullopt
                       : checked_scale_decimal_value(literal.int_val, delta);
    }
    return literal.type_info.get_scale() == 0 ? std::optional<int64_t>(literal.int_val)
                                              : std::nullopt;
  }
  if (target_type.is_decimal()) {
    return checked_scale_decimal_value(literal.int_val, target_type.get_scale());
  }
  if (literal.type_info.get_type() == kBOOLEAN) {
    return literal.bool_val ? 1 : 0;
  }
  return literal.int_val;
}

inline double entry_filter_literal_as_fp_value(const ResultSetEntryLiteral& literal) {
  if (literal.type_info.is_fp()) {
    return literal.double_val;
  }
  if (literal.type_info.is_decimal()) {
    return literal.int_val /
           static_cast<double>(exp_to_scale(literal.type_info.get_scale()));
  }
  if (literal.type_info.get_type() == kBOOLEAN) {
    return literal.bool_val ? 1.0 : 0.0;
  }
  return static_cast<double>(literal.int_val);
}

inline std::optional<ResultSetEntryComparison> prepare_comparison(
    const ResultSetEntryComparison& comparison,
    const TargetInfo& target) {
  const auto numeric = [](const SQLTypeInfo& ti) {
    return ti.is_integer() || ti.is_fp() || ti.is_decimal() || ti.is_boolean();
  };
  if (target.wide_decimal_layout != WideDecimalLayout::None ||
      !numeric(target.sql_type) || !numeric(comparison.literal.type_info) ||
      comparison.literal.is_null || target.agg_kind == kAVG ||
      is_distinct_target(target) || target.agg_kind == kAPPROX_QUANTILE ||
      target.agg_kind == kMODE) {
    return std::nullopt;
  }
  auto result = comparison;
  if (target.sql_type.is_fp()) {
    result.literal.double_val = entry_filter_literal_as_fp_value(comparison.literal);
  } else {
    auto value =
        entry_filter_literal_as_integral_value(comparison.literal, target.sql_type);
    if (!value) {
      return std::nullopt;
    }
    result.literal.int_val = *value;
  }
  return result;
}

inline std::optional<DeviceResultSetEntryComparison> make_device_entry_comparison(
    const ResultSetEntryComparison& comparison,
    const QueryMemoryDescriptor& query_mem_desc,
    const std::vector<TargetInfo>& targets) {
  if (comparison.target_idx >= targets.size()) {
    return std::nullopt;
  }
  const auto& target_info = targets[comparison.target_idx];
  const auto prepared = prepare_comparison(comparison, target_info);
  if (!prepared) {
    return std::nullopt;
  }

  DeviceResultSetEntryComparison device_comparison;
  if (query_mem_desc.targetGroupbyIndicesSize() > 0) {
    const auto groupby_idx = query_mem_desc.getTargetGroupbyIndex(comparison.target_idx);
    if (groupby_idx >= 0) {
      // Fast perfect-hash group keys are derived from the source bin index and are not
      // physically present in the row payload.
      if ((query_mem_desc.usesGetGroupValueFast() &&
           !query_mem_desc.mustUseBaselineSort()) ||
          query_mem_desc.hasKeylessHash()) {
        return std::nullopt;
      }
      device_comparison.target_width =
          static_cast<uint8_t>(query_mem_desc.getEffectiveKeyWidth());
      device_comparison.target_offset =
          static_cast<uint64_t>(groupby_idx) * device_comparison.target_width;
    }
  }
  if (!device_comparison.target_width) {
    const auto& slots =
        query_mem_desc.getColSlotContext().getSlotsForCol(comparison.target_idx);
    if (slots.size() != size_t(1)) {
      return std::nullopt;
    }
    const auto slot_idx = slots.front();
    if (query_mem_desc.checkSlotUsesFlatBufferFormat(slot_idx)) {
      return std::nullopt;
    }
    const auto slot_width = query_mem_desc.getPaddedSlotWidthBytes(slot_idx);
    if (slot_width <= 0) {
      return std::nullopt;
    }
    const auto payload_width =
        get_rowwise_agg_payload_width(target_info, static_cast<size_t>(slot_width));
    if (payload_width != sizeof(int8_t) && payload_width != sizeof(int16_t) &&
        payload_width != sizeof(int32_t) && payload_width != sizeof(int64_t)) {
      return std::nullopt;
    }
    const auto target_offset = query_mem_desc.getColOffInBytes(slot_idx);
    if (target_offset > query_mem_desc.getRowSize() ||
        payload_width > query_mem_desc.getRowSize() - target_offset) {
      return std::nullopt;
    }
    device_comparison.target_width = static_cast<uint8_t>(payload_width);
    device_comparison.target_offset = target_offset;
  }

  const auto& target_type = target_info.sql_type;
  device_comparison.op = comparison.op;
  device_comparison.nullable = !target_type.get_notnull();
  device_comparison.is_fp = target_type.is_fp();
  device_comparison.is_float =
      device_comparison.is_fp && device_comparison.target_width == sizeof(float);
  device_comparison.null_bits =
      null_val_bit_pattern(target_type, device_comparison.is_float);
  device_comparison.fp_literal = prepared->literal.double_val;
  device_comparison.int_literal = prepared->literal.int_val;
  return device_comparison;
}

inline std::optional<std::vector<DeviceResultSetEntryComparison>>
make_device_entry_filter(const ResultSetEntryFilter& entry_filter,
                         const QueryMemoryDescriptor& query_mem_desc,
                         const std::vector<TargetInfo>& targets) {
  if (entry_filter.empty()) {
    return std::nullopt;
  }
  std::vector<DeviceResultSetEntryComparison> comparisons;
  comparisons.reserve(entry_filter.size());
  for (const auto& comparison : entry_filter) {
    auto device_comparison =
        make_device_entry_comparison(comparison, query_mem_desc, targets);
    if (!device_comparison) {
      return std::nullopt;
    }
    comparisons.push_back(*device_comparison);
  }
  return comparisons;
}

inline std::optional<size_t> target_init_val_index_for_slot(
    const QueryMemoryDescriptor& query_mem_desc,
    const size_t slot_idx) {
  if (slot_idx >= query_mem_desc.getSlotCount() ||
      query_mem_desc.getPaddedSlotWidthBytes(slot_idx) <= 0) {
    return std::nullopt;
  }
  size_t init_val_idx = 0;
  for (size_t previous_slot_idx = 0; previous_slot_idx < slot_idx; ++previous_slot_idx) {
    if (query_mem_desc.getPaddedSlotWidthBytes(previous_slot_idx) > 0) {
      ++init_val_idx;
    }
  }
  return init_val_idx;
}

// A wide additive target is one operation on a contiguous canonical partial,
// not five scalar sums. Ordinary targets still use the scalar slot validator.
inline std::optional<DeviceBaselineHashReductionSlot> wide_additive_gpu_reduction_slot(
    const TargetInfo& target,
    const size_t target_idx,
    const QueryMemoryDescriptor& desc,
    const std::vector<int64_t>& init_vals) {
  const auto kind = desc.getQueryDescriptionType();
  const bool avg = target.wide_decimal_layout == WideDecimalLayout::Avg256;
  if ((kind != QueryDescriptionType::GroupByPerfectHash &&
       kind != QueryDescriptionType::GroupByBaselineHash) ||
      (!avg && target.wide_decimal_layout != WideDecimalLayout::Sum256) ||
      !target.is_agg || target.is_distinct || target.agg_kind != (avg ? kAVG : kSUM) ||
      !target.agg_arg_type.is_decimal() ||
      (avg ? target.sql_type.get_type() != kDOUBLE : !target.sql_type.is_decimal()) ||
      desc.didOutputColumnar() || desc.hasKeylessHash()) {
    return std::nullopt;
  }
  const auto& slots = desc.getColSlotContext().getSlotsForCol(target_idx);
  constexpr size_t words = 5;
  if (slots.size() != words || slots.front() >= desc.getSlotCount()) {
    return std::nullopt;
  }
  const auto start = desc.getColOffInBytes(slots.front());
  if (start > std::numeric_limits<uint32_t>::max() || start % sizeof(int64_t) ||
      start > desc.getRowSize() || words * sizeof(int64_t) > desc.getRowSize() - start) {
    return std::nullopt;
  }
  for (size_t i = 0; i < words; ++i) {
    const auto s = slots[i];
    if (s >= desc.getSlotCount() || desc.checkSlotUsesFlatBufferFormat(s) ||
        desc.getLogicalSlotWidthBytes(s) != sizeof(int64_t) ||
        desc.getPaddedSlotWidthBytes(s) != sizeof(int64_t) ||
        desc.getColOffInBytes(s) != start + i * sizeof(int64_t)) {
      return std::nullopt;
    }
    const auto init_idx = target_init_val_index_for_slot(desc, s);
    if (!init_idx || *init_idx >= init_vals.size() || init_vals[*init_idx] != 0) {
      return std::nullopt;
    }
  }
  return DeviceBaselineHashReductionSlot{static_cast<uint32_t>(start),
                                         0,
                                         sizeof(int64_t),
                                         avg ? DeviceBaselineHashReductionSlot::WideAvg
                                             : DeviceBaselineHashReductionSlot::WideSum,
                                         false,
                                         false};
}

}  // namespace result_set_reduction
