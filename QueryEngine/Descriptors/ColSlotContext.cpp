/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file    ColSlotContext.cpp
 * @brief   Provides column and slot info for the output buffer and some metadata helpers
 *
 */

#include "ColSlotContext.h"

#include "../BufferCompaction.h"

#include <Analyzer/Analyzer.h>
#include <Shared/SqlTypesLayout.h>

#include "../ThriftSerializers.h"

#include <limits>
#include <numeric>
#include <stdexcept>

extern bool g_bigint_count;

namespace {

size_t checked_size_add(const size_t lhs,
                        const size_t rhs,
                        const char* const description) {
  if (rhs > std::numeric_limits<size_t>::max() - lhs) {
    throw std::overflow_error(description);
  }
  return lhs + rhs;
}

size_t checked_size_multiply(const size_t lhs,
                             const size_t rhs,
                             const char* const description) {
  if (lhs != 0 && rhs > std::numeric_limits<size_t>::max() / lhs) {
    throw std::overflow_error(description);
  }
  return lhs * rhs;
}

size_t checked_align_to_int64(const size_t value, const char* const description) {
  return checked_size_add(value, sizeof(int64_t) - 1, description) &
         ~(sizeof(int64_t) - 1);
}

}  // namespace

ColSlotContext::ColSlotContext(const std::vector<Analyzer::Expr*>& col_expr_list,
                               const std::vector<int64_t>& col_exprs_to_not_project) {
  // Note that non-projected col exprs could be projected cols that we can lazy fetch or
  // grouped cols with keyless hash
  if (!col_exprs_to_not_project.empty()) {
    CHECK_EQ(col_expr_list.size(), col_exprs_to_not_project.size());
  }
  size_t col_expr_idx = 0;
  col_to_slot_map_.resize(col_expr_list.size());
  for (const auto col_expr : col_expr_list) {
    if (!col_exprs_to_not_project.empty() &&
        col_exprs_to_not_project[col_expr_idx] != -1) {
      addSlotForColumn(0, 0, col_expr_idx);
      ++col_expr_idx;
      continue;
    }
    if (!col_expr) {
      // row index
      addSlotForColumn(sizeof(int64_t), col_expr_idx);
    } else {
      const auto agg_info = get_target_info(col_expr, g_bigint_count);
      if (const auto slots = wide_decimal_slot_count(agg_info.wide_decimal_layout)) {
        for (size_t i = 0; i < slots; ++i) {
          addSlotForColumn(sizeof(int64_t), col_expr_idx);
        }
        ++col_expr_idx;
        continue;
      }
      const auto chosen_type = get_compact_type(agg_info);

      if ((chosen_type.is_string() && chosen_type.get_compression() == kENCODING_NONE) ||
          chosen_type.is_array()) {
        addSlotForColumn(sizeof(int64_t), col_expr_idx);
        addSlotForColumn(sizeof(int64_t), col_expr_idx);
        ++col_expr_idx;
        continue;
      }
      if (chosen_type.is_geometry()) {
        if (dynamic_cast<const Analyzer::GeoExpr*>(col_expr)) {
          CHECK_EQ(chosen_type.get_type(), kPOINT);
          // Pointer/offset into varlen buffer
          addSlotForColumn(sizeof(int64_t), col_expr_idx);
          const int64_t arr_size =
              chosen_type.get_compression() == kENCODING_GEOINT ? 8 : 16;
          CHECK(varlen_output_slot_map_
                    .insert(std::make_pair(slot_sizes_.size() - 1, arr_size))
                    .second);
        } else {
          for (auto i = 0; i < chosen_type.get_physical_coord_cols(); ++i) {
            addSlotForColumn(sizeof(int64_t), col_expr_idx);
            addSlotForColumn(sizeof(int64_t), col_expr_idx);
          }
        }
        ++col_expr_idx;
        continue;
      }

      const auto col_expr_bitwidth = get_bit_width(chosen_type);

      CHECK_EQ(size_t(0), col_expr_bitwidth % 8);
      addSlotForColumn(static_cast<int8_t>(col_expr_bitwidth >> 3), col_expr_idx);
      // for average, we'll need to keep the count as well
      if (agg_info.agg_kind == kAVG) {
        CHECK(agg_info.is_agg);
        addSlotForColumn(sizeof(int64_t), col_expr_idx);
      }
    }
    ++col_expr_idx;
  }
}

ColSlotContext::ColSlotContext(const TColSlotContext& thrift_col_slot_context) {
  for (const auto& slot_size : thrift_col_slot_context.slot_sizes) {
    slot_sizes_.emplace_back(SlotSize{static_cast<int8_t>(slot_size.padded),
                                      static_cast<int8_t>(slot_size.logical)});
  }
  for (const auto& slots_for_col : thrift_col_slot_context.col_to_slot_map) {
    col_to_slot_map_.emplace_back();
    for (const auto& slot_idx : slots_for_col) {
      col_to_slot_map_.back().push_back(slot_idx);
    }
  }
}

TColSlotContext ColSlotContext::toThrift(const ColSlotContext& col_slot_context) {
  TColSlotContext thrift_col_slot_context;
  for (const auto& slot_size : col_slot_context.slot_sizes_) {
    TSlotSize thrift_slot_size;
    thrift_slot_size.padded = slot_size.padded_size;
    thrift_slot_size.logical = slot_size.logical_size;
    thrift_col_slot_context.slot_sizes.push_back(thrift_slot_size);
  }
  for (const auto& slots_for_col : col_slot_context.col_to_slot_map_) {
    std::vector<int32_t> thrift_slots_for_col;
    for (const auto& slot_idx : slots_for_col) {
      thrift_slots_for_col.push_back(slot_idx);
    }
    thrift_col_slot_context.col_to_slot_map.push_back(thrift_slots_for_col);
  }
  return thrift_col_slot_context;
}

void ColSlotContext::setAllSlotsSize(const int8_t slot_width_size) {
  const SlotSize ss{slot_width_size, slot_width_size};
  std::fill(slot_sizes_.begin(), slot_sizes_.end(), ss);
}

void ColSlotContext::setAllSlotsPaddedSize(const int8_t padded_size) {
  for (auto& slot_size : slot_sizes_) {
    slot_size.padded_size = padded_size;
  }
}

void ColSlotContext::setAllUnsetSlotsPaddedSize(const int8_t padded_size) {
  for (auto& slot_size : slot_sizes_) {
    if (slot_size.padded_size < 0) {
      slot_size.padded_size = padded_size;
    }
  }
}

void ColSlotContext::setAllSlotsPaddedSizeToLogicalSize() {
  for (auto& slot_size : slot_sizes_) {
    slot_size.padded_size = slot_size.logical_size;
  }
}

void ColSlotContext::validate() const {
  for (const auto& slot_size : slot_sizes_) {
    CHECK_GE(slot_size.logical_size, 0);
    CHECK_LE(slot_size.logical_size, slot_size.padded_size);
  }
}

size_t ColSlotContext::getColCount() const {
  return col_to_slot_map_.size();
}
size_t ColSlotContext::getSlotCount() const {
  return slot_sizes_.size();
}

size_t ColSlotContext::getAllSlotsPaddedSize() const {
  size_t total_size{0};
  for (const auto& slot_size : slot_sizes_) {
    if (slot_size.padded_size < 0) {
      throw std::invalid_argument("Negative ResultSet slot size");
    }
    total_size = checked_size_add(total_size,
                                  static_cast<size_t>(slot_size.padded_size),
                                  "ResultSet row width overflow");
  }
  return total_size;
}

size_t ColSlotContext::getAllSlotsAlignedPaddedSize() const {
  return getAlignedPaddedSizeForRange(slot_sizes_.size());
}

size_t ColSlotContext::getAlignedPaddedSizeForRange(const size_t end) const {
  if (end > slot_sizes_.size()) {
    throw std::out_of_range("ResultSet slot range exceeds its descriptor");
  }
  size_t total_size{0};
  for (size_t slot_idx = 0; slot_idx < end; ++slot_idx) {
    const auto padded_size = slot_sizes_[slot_idx].padded_size;
    if (padded_size < 0) {
      throw std::invalid_argument("Negative ResultSet slot size");
    }
    const auto chosen_bytes = static_cast<size_t>(padded_size);
    if (chosen_bytes == sizeof(int64_t)) {
      total_size =
          checked_align_to_int64(total_size, "ResultSet slot alignment overflow");
    }
    total_size =
        checked_size_add(total_size, chosen_bytes, "ResultSet row width overflow");
  }
  return total_size;
}

size_t ColSlotContext::getTotalBytesOfColumnarBuffers(const size_t entry_count) const {
  size_t total_bytes{0};
  for (const auto& slot_size : slot_sizes_) {
    if (slot_size.padded_size < 0) {
      throw std::invalid_argument("Negative ResultSet slot size");
    }
    const auto slot_bytes =
        checked_size_multiply(static_cast<size_t>(slot_size.padded_size),
                              entry_count,
                              "Columnar ResultSet slot size overflow");
    total_bytes = checked_size_add(
        total_bytes,
        checked_align_to_int64(slot_bytes, "Columnar ResultSet slot alignment overflow"),
        "Columnar ResultSet buffer size overflow");
  }
  return checked_align_to_int64(total_bytes,
                                "Columnar ResultSet buffer alignment overflow");
}

int8_t ColSlotContext::getMinPaddedByteSize(const int8_t actual_min_byte_width) const {
  if (slot_sizes_.empty()) {
    return actual_min_byte_width;
  }
  const auto min_padded_size = std::min_element(
      slot_sizes_.cbegin(), slot_sizes_.cend(), [](const auto& lhs, const auto& rhs) {
        return lhs.padded_size < rhs.padded_size;
      });
  return std::min(min_padded_size->padded_size, actual_min_byte_width);
}

size_t ColSlotContext::getCompactByteWidth() const {
  if (slot_sizes_.empty()) {
    return 8;
  }
  size_t compact_width{0};
  for (const auto& slot_size : slot_sizes_) {
    if (slot_size.padded_size != 0) {
      compact_width = slot_size.padded_size;
      break;
    }
  }
  if (!compact_width) {
    return 0;
  }
  CHECK_GT(compact_width, size_t(0));
  for (const auto& slot_size : slot_sizes_) {
    if (slot_size.padded_size == 0) {
      continue;
    }
    CHECK_EQ(static_cast<size_t>(slot_size.padded_size), compact_width);
  }
  return compact_width;
}

size_t ColSlotContext::getColOnlyOffInBytes(const size_t slot_idx) const {
  if (slot_idx >= slot_sizes_.size()) {
    throw std::out_of_range("ResultSet slot index exceeds its descriptor");
  }
  auto offset_bytes = getAlignedPaddedSizeForRange(slot_idx);
  if (slot_sizes_[slot_idx].padded_size == sizeof(int64_t)) {
    offset_bytes = checked_align_to_int64(offset_bytes, "ResultSet slot offset overflow");
  }
  return offset_bytes;
}

bool ColSlotContext::empty() {
  return slot_sizes_.empty();
}

void ColSlotContext::clear() {
  slot_sizes_.clear();
  col_to_slot_map_.clear();
}

void ColSlotContext::alignPaddedSlots(const bool sort_on_gpu) {
  if (slot_sizes_.empty()) {
    return;
  }
  size_t total_bytes{0};
  for (size_t slot_idx = 0; slot_idx < slot_sizes_.size(); slot_idx++) {
    auto chosen_bytes = slot_sizes_[slot_idx].padded_size;
    if (chosen_bytes == sizeof(int64_t)) {
      const auto aligned_total_bytes = align_to_int64(total_bytes);
      CHECK_GE(aligned_total_bytes, total_bytes);
      if (slot_idx >= 1) {
        const auto padding = aligned_total_bytes - total_bytes;
        CHECK(padding == 0 || padding == 4);
        slot_sizes_[slot_idx - 1].padded_size += padding;
      }
      total_bytes = aligned_total_bytes;
    }
    total_bytes += chosen_bytes;
  }
  if (!sort_on_gpu) {
    const auto aligned_total_bytes = align_to_int64(total_bytes);
    CHECK_GE(aligned_total_bytes, total_bytes);
    const auto padding = aligned_total_bytes - total_bytes;
    CHECK(padding == 0 || padding == 4);
    slot_sizes_.back().padded_size += padding;
  }
}

void ColSlotContext::addColumn(
    const std::vector<std::tuple<int8_t, int8_t>>& slots_for_col) {
  const auto col_idx = col_to_slot_map_.size();
  col_to_slot_map_.emplace_back();
  for (const auto& slot_info : slots_for_col) {
    addSlotForColumn(std::get<1>(slot_info), std::get<0>(slot_info), col_idx);
  }
}

void ColSlotContext::addColumnFlatBuffer(const int64_t flatbuffer_size) {
  const auto col_idx = col_to_slot_map_.size();
  col_to_slot_map_.emplace_back();
  addSlotForColumn(0, 0, col_idx);
  // reusing varlenOutput infrastructure for storing the size of a flatbuffer:
  varlen_output_slot_map_.insert(std::make_pair(col_idx, flatbuffer_size));
}

int64_t ColSlotContext::getFlatBufferSize(const size_t slot_idx) const {
  const auto varlen_map_it = varlen_output_slot_map_.find(slot_idx);
  if (varlen_map_it == varlen_output_slot_map_.end()) {
    throw std::runtime_error("Failed to find FlatBuffer map entry for slot " +
                             std::to_string(slot_idx));
  }
  return varlen_map_it->second;
}

bool ColSlotContext::checkSlotUsesFlatBufferFormat(const size_t slot_idx) const {
  const auto varlen_map_it = varlen_output_slot_map_.find(slot_idx);
  if (varlen_map_it != varlen_output_slot_map_.end() &&
      slot_idx < col_to_slot_map_.size() && col_to_slot_map_[slot_idx].size() == 1) {
    const auto& slot_size = slot_sizes_[col_to_slot_map_[slot_idx][0]];
    return slot_size.padded_size == 0 &&
           slot_size.logical_size == 0;  // as per addColumnFlatBuffer
  }
  return false;
}

void ColSlotContext::addSlotForColumn(const int8_t logical_size,
                                      const size_t column_idx) {
  addSlotForColumn(-1, logical_size, column_idx);
}

void ColSlotContext::addSlotForColumn(const int8_t padded_size,
                                      const int8_t logical_size,
                                      const size_t column_idx) {
  CHECK_LT(column_idx, col_to_slot_map_.size());
  col_to_slot_map_[column_idx].push_back(slot_sizes_.size());
  slot_sizes_.emplace_back(SlotSize{padded_size, logical_size});
}

int64_t ColSlotContext::varlenOutputElementSize(const size_t slot_idx) const {
  const auto varlen_map_it = varlen_output_slot_map_.find(slot_idx);
  if (varlen_map_it == varlen_output_slot_map_.end()) {
    throw std::runtime_error("Failed to find varlen map entry for slot " +
                             std::to_string(slot_idx));
  }
  return varlen_map_it->second;
}
