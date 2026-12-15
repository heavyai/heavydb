/*
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file    ResultSetIteration.cpp
 * @brief   Iteration part of the row set interface.
 *
 */

#include "Execute.h"
#include "Geospatial/Compression.h"
#include "Geospatial/Types.h"
#include "ParserNode.h"
#include "QueryEngine/AggregateUtils.h"
#include "QueryEngine/ArrowDecimalTarget.h"
#include "QueryEngine/ErrorHandling.h"
#include "QueryEngine/QueryEngine.h"
#include "QueryEngine/TableFunctions/SystemFunctions/CuGeoPackedColumn.h"
#include "QueryEngine/TargetValue.h"
#include "QueryEngine/Utils/FlatBuffer.h"
#include "QueryEngine/WideDecimalAverage.h"
#include "ResultSet.h"
#include "ResultSetDictionaryKey.h"
#include "ResultSetGeoSerialization.h"
#include "RuntimeFunctions.h"
#include "Shared/SqlTypesLayout.h"
#include "Shared/likely.h"
#include "Shared/sqltypes.h"
#include "Shared/thread_count.h"
#include "Shared/threading.h"
#include "TypePunning.h"

#include <boost/math/special_functions/fpclassify.hpp>

#include <cstring>
#include <memory>
#include <optional>
#include <utility>

namespace {

std::optional<std::string_view> kSkipMemoryActivityLog{std::nullopt};

const std::vector<size_t>& wide_decimal_result_slots(const QueryMemoryDescriptor& desc,
                                                     const TargetInfo& target,
                                                     const size_t target_idx) {
  const auto& slots = desc.getColSlotContext().getSlotsForCol(target_idx);
  const auto count = wide_decimal_slot_count(target.wide_decimal_layout);
  if (!count || slots.size() != count) {
    throw std::runtime_error("Unexpected slot count for wide DECIMAL result");
  }
  for (size_t i = 0; i < count; ++i) {
    if (slots[i] != slots.front() + i || slots[i] >= desc.getSlotCount() ||
        desc.getPaddedSlotWidthBytes(slots[i]) != 8) {
      throw std::runtime_error("Unexpected slot layout for wide DECIMAL result");
    }
  }
  return slots;
}

result_set::FinalizedDecimalTarget read_wide_decimal(
    const QueryMemoryDescriptor& desc,
    const TargetInfo& target,
    const std::vector<size_t>& slots,
    const int8_t* base,
    const size_t row_offset,
    const SQLTypeInfo* destination = nullptr) {
  const auto read_word = [&](const size_t i) {
    uint64_t word;
    std::memcpy(&word, base + desc.getColOffInBytes(slots[i]) + row_offset, sizeof(word));
    return word;
  };
  const auto& ti = destination ? *destination : target.sql_type;
  const auto scale = ti.get_scale();
  const auto precision = ti.get_precision();
  const auto source_scale = target.wide_decimal_source_scale == -1
                                ? target.sql_type.get_scale()
                                : target.wide_decimal_source_scale;
  const auto valid = read_word(slots.size() - 1);
  if (target.wide_decimal_layout == WideDecimalLayout::Avg256 || !ti.is_decimal() ||
      scale < 0 || precision < 1 || precision > 38 || scale > precision ||
      source_scale < 0 || source_scale > 76 || valid > 1) {
    throw std::runtime_error("Invalid wide DECIMAL result metadata");
  }
  if (!valid) {
    return {std::nullopt, scale};
  }
  const auto value = target.wide_decimal_layout == WideDecimalLayout::Value128
                         ? wide_decimal::extend({{read_word(0), read_word(1)}})
                         : wide_decimal::Int256{
                               {read_word(0), read_word(1), read_word(2), read_word(3)}};
  wide_decimal::Int128 coefficient;
  if (wide_decimal::finalize(value, source_scale, precision, scale, coefficient) !=
      wide_decimal::Status::Ok) {
    throw std::overflow_error("Wide DECIMAL result exceeds declared precision");
  }
  return {coefficient, scale};
}

TargetValue present_wide_decimal(const result_set::FinalizedDecimalTarget& value,
                                 const bool decimal_to_double) {
  if (!decimal_to_double) {
    return value;
  }
  if (!value.coefficient) {
    return ScalarTargetValue(NULL_DOUBLE);
  }
  return ScalarTargetValue(
      result_set::presentDecimalAsDouble(*value.coefficient, value.scale));
}

int64_t normalize_translated_group_key_null(const QueryMemoryDescriptor& query_mem_desc,
                                            const TargetInfo& target_info,
                                            const size_t target_idx,
                                            const int64_t value) {
  if (target_info.is_agg) {
    return value;
  }
  const auto translated_null_key =
      query_mem_desc.getTranslatedGroupbyNullForTarget(target_idx);
  if (translated_null_key && value == *translated_null_key) {
    return inline_int_null_val(target_info.sql_type);
  }
  return value;
}

const int8_t* columnar_group_key_ptr(const int8_t* buff,
                                     const QueryMemoryDescriptor& query_mem_desc,
                                     const size_t key_idx) {
  return buff + query_mem_desc.getPrependedGroupColOffInBytes(key_idx);
}

size_t columnar_group_key_stride(const QueryMemoryDescriptor& query_mem_desc,
                                 const size_t key_idx) {
  return std::max(static_cast<size_t>(query_mem_desc.groupColWidth(key_idx)),
                  sizeof(int64_t));
}

std::optional<size_t> target_init_val_index_for_slot(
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

bool stores_float_aggregate_in_float_slot(const TargetInfo& target_info) {
  if (!target_info.is_agg) {
    return false;
  }
  switch (target_info.agg_kind) {
    case kAVG:
    case kSUM:
    case kSUM_IF:
    case kMIN:
    case kMAX:
    case kSINGLE_VALUE:
      return true;
    default:
      return false;
  }
}

SQLTypeInfo compact_type_for_result_set_read(const TargetInfo& target_info) {
  // Reduced SAMPLE targets may only retain the output type; that is the stored value
  // type for ResultSet iteration.
  if (target_info.is_agg && target_info.agg_kind == kSAMPLE &&
      target_info.agg_arg_type.get_type() == kNULLT) {
    return target_info.sql_type;
  }
  return get_compact_type(target_info);
}

size_t target_value_read_width(const QueryMemoryDescriptor& query_mem_desc,
                               const TargetInfo& target_info,
                               const size_t slot_idx) {
  auto read_width = static_cast<size_t>(query_mem_desc.getPaddedSlotWidthBytes(slot_idx));
  CHECK_GT(read_width, size_t(0));

  const auto& type_info = target_info.sql_type;
  if (type_info.get_type() == kFLOAT && !query_mem_desc.forceFourByteFloat()) {
    read_width =
        query_mem_desc.isLogicalSizedColumnsAllowed() ? sizeof(float) : sizeof(double);
    if (stores_float_aggregate_in_float_slot(target_info)) {
      read_width = sizeof(float);
    }
  }
  if (compact_type_for_result_set_read(target_info).is_date_in_days()) {
    read_width = sizeof(int64_t);
  }
  if (type_info.is_string() && type_info.get_compression() == kENCODING_DICT &&
      type_info.getStringDictKey().dict_id) {
    read_width = target_info.agg_kind == kMODE ? sizeof(int64_t) : sizeof(int32_t);
  }
  return read_width;
}

struct TargetSlotOwner {
  size_t target_idx;
  size_t first_slot_idx;
};

std::optional<TargetSlotOwner> find_target_slot_owner(
    const std::vector<TargetInfo>& targets,
    const size_t slot_idx,
    const bool separate_varlen_storage) {
  size_t first_slot_idx = 0;
  for (size_t target_idx = 0; target_idx < targets.size(); ++target_idx) {
    const auto next_slot_idx =
        advance_slot(first_slot_idx, targets[target_idx], separate_varlen_storage);
    if (slot_idx >= first_slot_idx && slot_idx < next_slot_idx) {
      return TargetSlotOwner{target_idx, first_slot_idx};
    }
    first_slot_idx = next_slot_idx;
  }
  return std::nullopt;
}

size_t keyless_marker_read_width(const QueryMemoryDescriptor& query_mem_desc,
                                 const std::vector<TargetInfo>& targets,
                                 const size_t marker_slot_idx) {
  auto read_width =
      static_cast<size_t>(query_mem_desc.getPaddedSlotWidthBytes(marker_slot_idx));
  CHECK_GT(read_width, size_t(0));
  const auto owner =
      find_target_slot_owner(targets, marker_slot_idx, /*separate_varlen_storage=*/false);
  if (!owner || owner->first_slot_idx != marker_slot_idx) {
    return read_width;
  }
  return target_value_read_width(
      query_mem_desc, targets[owner->target_idx], marker_slot_idx);
}

int64_t init_value_for_read_width(const int64_t init_val, const size_t read_width) {
  CHECK(read_width == sizeof(int64_t) || read_width == sizeof(int32_t) ||
        read_width == sizeof(int16_t) || read_width == sizeof(int8_t));
  int8_t init_val_buffer[sizeof(init_val)]{};
  std::memcpy(init_val_buffer, &init_val, sizeof(init_val));
  return read_int_from_buff(init_val_buffer, read_width);
}

// Interprets ptr1, ptr2 as the sum and count pair used for AVG.
TargetValue make_avg_target_value(const int8_t* ptr1,
                                  const int8_t compact_sz1,
                                  const int8_t* ptr2,
                                  const int8_t compact_sz2,
                                  const TargetInfo& target_info) {
  int64_t sum{0};
  CHECK(target_info.agg_kind == kAVG);
  const bool float_argument_input = takes_float_argument(target_info);
  const auto actual_compact_sz1 = float_argument_input ? sizeof(float) : compact_sz1;
  const auto& agg_ti = target_info.agg_arg_type;
  if (agg_ti.is_integer() || agg_ti.is_decimal()) {
    sum = read_int_from_buff(ptr1, actual_compact_sz1);
  } else if (agg_ti.is_fp()) {
    switch (actual_compact_sz1) {
      case 8: {
        double d = *reinterpret_cast<const double*>(ptr1);
        sum = *reinterpret_cast<const int64_t*>(may_alias_ptr(&d));
        break;
      }
      case 4: {
        double d = *reinterpret_cast<const float*>(ptr1);
        sum = *reinterpret_cast<const int64_t*>(may_alias_ptr(&d));
        break;
      }
      default:
        CHECK(false);
    }
  } else {
    CHECK(false);
  }
  const auto count = read_int_from_buff(ptr2, compact_sz2);
  return pair_to_double({sum, count}, target_info.sql_type, false);
}

}  // namespace

std::ostream& result_set::operator<<(std::ostream& out,
                                     const FinalizedDecimalTarget& target) {
  return out << (target.coefficient
                     ? decimalCoefficient(*target.coefficient).ToString(target.scale)
                     : "NULL");
}

// Gets the byte offset, starting from the beginning of the row targets buffer, of
// the value in position slot_idx (only makes sense for row-wise representation).
size_t result_set::get_byteoff_of_slot(const size_t slot_idx,
                                       const QueryMemoryDescriptor& query_mem_desc) {
  return query_mem_desc.getPaddedColWidthForRange(0, slot_idx);
}

std::vector<TargetValue> ResultSet::getRowAt(
    const size_t global_entry_idx,
    const bool translate_strings,
    const bool decimal_to_double,
    const bool fixup_count_distinct_pointers,
    const std::vector<bool>& targets_to_skip /* = {}*/) const {
  materializeDeviceColumnarCpuStorageIfNeeded();
  const auto storage_lookup_result =
      fixup_count_distinct_pointers
          ? StorageLookupResult{storage_.get(), global_entry_idx, 0}
          : findStorage(global_entry_idx);
  const auto storage = storage_lookup_result.storage_ptr;
  const auto local_entry_idx = storage_lookup_result.fixedup_entry_idx;
  if (!fixup_count_distinct_pointers && storage->isEmptyEntry(local_entry_idx)) {
    return {};
  }
  const auto buff = storage->buff_;
  CHECK(buff);
  const auto& storage_query_mem_desc = storage->query_mem_desc_;
  std::vector<TargetValue> row;
  row.reserve(storage->targets_.size());
  size_t agg_col_idx = 0;
  int8_t* rowwise_target_ptr{nullptr};
  int8_t* keys_ptr{nullptr};
  const int8_t* crt_col_ptr{nullptr};
  if (storage_query_mem_desc.didOutputColumnar()) {
    keys_ptr = buff;
    crt_col_ptr = get_cols_ptr(buff, storage_query_mem_desc);
  } else {
    keys_ptr = row_ptr_rowwise(buff, storage_query_mem_desc, local_entry_idx);
    const auto key_bytes_with_padding =
        align_to_int64(get_key_bytes_rowwise(storage_query_mem_desc));
    rowwise_target_ptr = keys_ptr + key_bytes_with_padding;
  }
  for (size_t target_idx = 0; target_idx < storage->targets_.size(); ++target_idx) {
    const auto& agg_info = storage->targets_[target_idx];
    if (UNLIKELY(agg_info.wide_decimal_layout != WideDecimalLayout::None)) {
      const auto& desc = storage_query_mem_desc;
      const auto& slots = wide_decimal_result_slots(desc, agg_info, target_idx);
      if (slots.front() != agg_col_idx) {
        throw std::runtime_error("Unexpected slot layout for wide DECIMAL result");
      }
      if (!targets_to_skip.empty() && targets_to_skip[target_idx]) {
        row.emplace_back(NullableString(nullptr));
      } else if (fixup_count_distinct_pointers) {
        row.emplace_back(ScalarTargetValue(int64_t(0)));
      } else if (agg_info.wide_decimal_layout == WideDecimalLayout::Avg256) {
        row.emplace_back(ScalarTargetValue(
            wideDecimalAverage(storage_lookup_result, target_idx).value_or(NULL_DOUBLE)));
      } else {
        row.push_back(present_wide_decimal(
            read_wide_decimal(
                desc,
                agg_info,
                slots,
                keys_ptr,
                desc.didOutputColumnar() ? local_entry_idx * sizeof(uint64_t) : 0),
            decimal_to_double));
      }
      agg_col_idx += slots.size();
      if (agg_col_idx < desc.getSlotCount()) {
        const auto next = keys_ptr + desc.getColOffInBytes(agg_col_idx);
        if (desc.didOutputColumnar()) {
          crt_col_ptr = next;
        } else {
          rowwise_target_ptr = next;
        }
      }
      continue;
    }
    if (storage_query_mem_desc.didOutputColumnar()) {
      if (UNLIKELY(!targets_to_skip.empty())) {
        row.push_back(!targets_to_skip[target_idx]
                          ? getTargetValueFromBufferColwise(crt_col_ptr,
                                                            keys_ptr,
                                                            storage->query_mem_desc_,
                                                            local_entry_idx,
                                                            global_entry_idx,
                                                            agg_info,
                                                            target_idx,
                                                            agg_col_idx,
                                                            translate_strings,
                                                            decimal_to_double)
                          : NullableString(nullptr));
      } else {
        row.push_back(getTargetValueFromBufferColwise(crt_col_ptr,
                                                      keys_ptr,
                                                      storage->query_mem_desc_,
                                                      local_entry_idx,
                                                      global_entry_idx,
                                                      agg_info,
                                                      target_idx,
                                                      agg_col_idx,
                                                      translate_strings,
                                                      decimal_to_double));
      }
      crt_col_ptr = advance_target_ptr_col_wise(crt_col_ptr,
                                                agg_info,
                                                agg_col_idx,
                                                storage->query_mem_desc_,
                                                separate_varlen_storage_valid_);
    } else {
      if (UNLIKELY(!targets_to_skip.empty())) {
        row.push_back(!targets_to_skip[target_idx]
                          ? getTargetValueFromBufferRowwise(rowwise_target_ptr,
                                                            keys_ptr,
                                                            storage_query_mem_desc,
                                                            global_entry_idx,
                                                            agg_info,
                                                            target_idx,
                                                            agg_col_idx,
                                                            translate_strings,
                                                            decimal_to_double,
                                                            fixup_count_distinct_pointers)
                          : NullableString(nullptr));
      } else {
        row.push_back(getTargetValueFromBufferRowwise(rowwise_target_ptr,
                                                      keys_ptr,
                                                      storage_query_mem_desc,
                                                      global_entry_idx,
                                                      agg_info,
                                                      target_idx,
                                                      agg_col_idx,
                                                      translate_strings,
                                                      decimal_to_double,
                                                      fixup_count_distinct_pointers));
      }
      rowwise_target_ptr = advance_target_ptr_row_wise(rowwise_target_ptr,
                                                       agg_info,
                                                       agg_col_idx,
                                                       storage_query_mem_desc,
                                                       separate_varlen_storage_valid_);
    }
    agg_col_idx = advance_slot(agg_col_idx, agg_info, separate_varlen_storage_valid_);
  }

  return row;
}

TargetValue ResultSet::getRowAt(const size_t row_idx,
                                const size_t col_idx,
                                const bool translate_strings,
                                const bool decimal_to_double /* = true */) const {
  std::lock_guard<std::mutex> lock(row_iteration_mutex_);
  moveToBegin();
  for (size_t i = 0; i < row_idx; ++i) {
    auto crt_row = getNextRowUnlocked(translate_strings, decimal_to_double);
    CHECK(!crt_row.empty());
  }
  auto crt_row = getNextRowUnlocked(translate_strings, decimal_to_double);
  CHECK(!crt_row.empty());
  return crt_row[col_idx];
}

OneIntegerColumnRow ResultSet::getOneColRow(const size_t global_entry_idx) const {
  const auto storage_lookup_result = findStorage(global_entry_idx);
  const auto storage = storage_lookup_result.storage_ptr;
  const auto local_entry_idx = storage_lookup_result.fixedup_entry_idx;
  if (storage->isEmptyEntry(local_entry_idx)) {
    return {0, false};
  }
  const auto buff = storage->buff_;
  CHECK(buff);
  const auto& storage_query_mem_desc = storage->query_mem_desc_;
  if (storage_query_mem_desc.didOutputColumnar()) {
    const auto col_ptr = get_cols_ptr(buff, storage_query_mem_desc);
    const auto tv = getTargetValueFromBufferColwise(col_ptr,
                                                    buff,
                                                    storage_query_mem_desc,
                                                    local_entry_idx,
                                                    global_entry_idx,
                                                    targets_.front(),
                                                    0,
                                                    0,
                                                    false,
                                                    false);
    const auto scalar_tv = boost::get<ScalarTargetValue>(&tv);
    CHECK(scalar_tv);
    const auto ival_ptr = boost::get<int64_t>(scalar_tv);
    CHECK(ival_ptr);
    return {*ival_ptr, true};
  }
  const auto keys_ptr = row_ptr_rowwise(buff, storage_query_mem_desc, local_entry_idx);
  const auto key_bytes_with_padding =
      align_to_int64(get_key_bytes_rowwise(storage_query_mem_desc));
  const auto rowwise_target_ptr = keys_ptr + key_bytes_with_padding;
  const auto tv = getTargetValueFromBufferRowwise(rowwise_target_ptr,
                                                  keys_ptr,
                                                  storage_query_mem_desc,
                                                  global_entry_idx,
                                                  targets_.front(),
                                                  0,
                                                  0,
                                                  false,
                                                  false,
                                                  false);
  const auto scalar_tv = boost::get<ScalarTargetValue>(&tv);
  CHECK(scalar_tv);
  const auto ival_ptr = boost::get<int64_t>(scalar_tv);
  CHECK(ival_ptr);
  return {*ival_ptr, true};
}

std::vector<TargetValue> ResultSet::getRowAt(const size_t logical_index) const {
  if (logical_index >= entryCount()) {
    return {};
  }
  const auto entry_idx =
      permutation_.empty() ? logical_index : permutation_[logical_index];
  return getRowAt(entry_idx, true, false, false);
}

std::vector<TargetValue> ResultSet::getRowAtNoTranslations(
    const size_t logical_index,
    const std::vector<bool>& targets_to_skip /* = {}*/) const {
  if (logical_index >= entryCount()) {
    return {};
  }
  const auto entry_idx =
      permutation_.empty() ? logical_index : permutation_[logical_index];
  return getRowAt(entry_idx, false, false, false, targets_to_skip);
}

bool ResultSet::isRowAtEmpty(const size_t logical_index) const {
  materializeDeviceColumnarCpuStorageIfNeeded();
  if (logical_index >= entryCount()) {
    return true;
  }
  const auto entry_idx =
      permutation_.empty() ? logical_index : permutation_[logical_index];
  const auto storage_lookup_result = findStorage(entry_idx);
  const auto storage = storage_lookup_result.storage_ptr;
  const auto local_entry_idx = storage_lookup_result.fixedup_entry_idx;
  return storage->isEmptyEntry(local_entry_idx);
}

std::shared_ptr<ResultSet> ResultSet::projectWideDecimal(
    const wide_decimal_project::Plan& plan,
    const std::vector<TargetMetaInfo>& meta,
    Executor* executor,
    const bool columnar) const {
  if (!executor || plan.empty() || plan.size() != meta.size()) {
    throw std::invalid_argument("Invalid terminal DECIMAL projection");
  }
  materializeDeviceColumnarCpuStorageIfNeeded();
  // Count occupancy, not decoded values: a final cast may fit even when the raw
  // coefficient does not fit its nominal output precision.
  const auto visit = [&](auto&& visitor) {
    size_t skipped = 0, written = 0;
    for (size_t i = 0;
         storage_ && i < entryCount() && (!keep_first_ || written < keep_first_);
         ++i) {
      if ((i & 0x3ff) == 0 && executor->checkNonKernelTimeInterrupted()) {
        throw QueryExecutionError(ErrorCode::INTERRUPTED);
      }
      const auto idx = permutation_.empty() ? i : permutation_[i];
      const auto lookup = findStorage(idx);
      if (!lookup.storage_ptr->isEmptyEntry(lookup.fixedup_entry_idx)) {
        if (skipped < drop_first_) {
          ++skipped;
        } else {
          visitor(written++, idx, lookup);
        }
      }
    }
    return written;
  };
  const auto count = visit([](size_t, size_t, const StorageLookupResult&) {});
  QueryMemoryDescriptor out_desc(executor, count, QueryDescriptionType::Projection);
  out_desc.resetGroupColWidths({8});
  std::vector<TargetInfo> out_targets;
  std::vector<bool> skip(targets_.size(), true);
  bool need_ordinary = false;
  for (size_t j = 0; j < plan.size(); ++j) {
    const auto& source = targets_.at(plan[j].input);
    const auto& type = meta[j].get_type_info();
    const bool average = source.wide_decimal_layout == WideDecimalLayout::Avg256;
    const auto source_type = getColType(plan[j].input);
    const bool dict_identity = type.is_dict_encoded_string() && !type.get_notnull() &&
                               type.get_size() == 4 && source_type.get_size() == 4;
    const bool scalar_identity =
        !plan[j].cast && source.wide_decimal_layout == WideDecimalLayout::None &&
        type == source_type &&
        (dict_identity || (type.get_compression() == kENCODING_NONE &&
                           (type.is_fp() || type.is_time() || type.is_boolean())));
    if (!scalar_identity && ((average ? (plan[j].cast || type != source_type)
                                      : !(type.is_integer() || type.is_decimal())) ||
                             type.get_compression() != kENCODING_NONE ||
                             (plan[j].cast && !source.sql_type.is_decimal()))) {
      throw std::invalid_argument("Unsupported terminal DECIMAL projection type");
    }
    out_targets.emplace_back(
        TargetInfo{false, kCOUNT, type, SQLTypeInfo(kNULLT, false), false, false, false});
    if (source.wide_decimal_layout == WideDecimalLayout::None) {
      skip[plan[j].input] = false;
      need_ordinary = true;
    }
    // A checked final cast to <=18 digits fits the legacy native scalar exactly.
    if (type.is_decimal() &&
        (plan[j].cast ? type.get_precision() > 18
                      : source.wide_decimal_layout != WideDecimalLayout::None)) {
      out_targets.back().wide_decimal_layout = WideDecimalLayout::Value128;
      out_targets.back().wide_decimal_source_scale = type.get_scale();
      out_desc.addColSlotInfo({{8, 8}, {8, 8}, {8, 8}});
    } else {
      out_desc.addColSlotInfo({{type.get_size(), 8}});
    }
  }
  out_desc.setOutputColumnar(columnar);
  auto out = std::make_shared<ResultSet>(out_targets,
                                         ExecutorDeviceType::CPU,
                                         out_desc,
                                         row_set_mem_owner_,
                                         block_size_,
                                         grid_size_);
  out->setTargetMetaInfo(meta);
  out->setCachedRowCount(count);
  if (!count) {
    return out;
  }
  auto buffer = out->allocateStorage()->getUnderlyingBuffer();
  const size_t row_stride = columnar ? 0 : out_desc.getRowSize();
  visit([&](size_t pos, size_t idx, const StorageLookupResult& lookup) {
    const auto key = static_cast<int64_t>(pos);
    std::memcpy(buffer + pos * (columnar ? sizeof(key) : row_stride), &key, sizeof(key));
    const auto ordinary = need_ordinary ? getRowAt(idx, false, false, false, skip)
                                        : std::vector<TargetValue>{};
    const auto storage = lookup.storage_ptr;
    const auto& desc = storage->query_mem_desc_;
    const auto local = lookup.fixedup_entry_idx;
    const auto base = desc.didOutputColumnar()
                          ? storage->buff_
                          : row_ptr_rowwise(storage->buff_, desc, local);
    for (size_t j = 0; j < plan.size(); ++j) {
      const auto src = plan[j].input;
      const auto& target = storage->targets_.at(src);
      const auto& type = out_targets[j].sql_type;
      const auto dst = out_desc.getColSlotContext().getSlotsForCol(j).front();
      const auto address = [&](size_t slot) {
        return buffer + out_desc.getColOffInBytes(slot) +
               pos * (columnar ? out_desc.getPaddedSlotWidthBytes(slot) : row_stride);
      };
      if (target.wide_decimal_layout != targets_[src].wide_decimal_layout ||
          target.sql_type != targets_[src].sql_type ||
          target.wide_decimal_source_scale != targets_[src].wide_decimal_source_scale) {
        throw std::runtime_error(
            "Inconsistent aggregate storage for terminal DECIMAL projection");
      }
      if (target.wide_decimal_layout == WideDecimalLayout::Avg256) {
        const auto value = wideDecimalAverage(lookup, src).value_or(NULL_DOUBLE);
        std::memcpy(address(dst), &value, sizeof(value));
        continue;
      }
      if (type.is_fp()) {
        const auto& scalar = boost::get<ScalarTargetValue>(ordinary.at(src));
        if (type.get_type() == kFLOAT && out_desc.getPaddedSlotWidthBytes(dst) == 4) {
          const auto value = boost::get<float>(scalar);
          std::memcpy(address(dst), &value, sizeof(value));
        } else {
          const double value = type.get_type() == kFLOAT ? boost::get<float>(scalar)
                                                         : boost::get<double>(scalar);
          std::memcpy(address(dst), &value, sizeof(value));
        }
        continue;
      }
      result_set::FinalizedDecimalTarget final{std::nullopt, type.get_scale()};
      if (target.wide_decimal_layout != WideDecimalLayout::None) {
        const auto& ctx = desc.getColSlotContext();
        if (src >= ctx.getColCount()) {
          throw std::runtime_error("Missing wide DECIMAL source column");
        }
        final = read_wide_decimal(desc,
                                  target,
                                  wide_decimal_result_slots(desc, target, src),
                                  base,
                                  desc.didOutputColumnar() ? local * sizeof(uint64_t) : 0,
                                  &type);
      } else {
        const auto value =
            boost::get<int64_t>(boost::get<ScalarTargetValue>(ordinary.at(src)));
        if (!plan[j].cast) {
          set_component(address(dst), out_desc.getPaddedSlotWidthBytes(dst), value);
          continue;
        }
        if (target.sql_type.get_notnull() ||
            value != inline_int_null_val(target.sql_type)) {
          const wide_decimal::Int128 signed_value{
              {static_cast<uint64_t>(value), value < 0 ? UINT64_MAX : 0}};
          wide_decimal::Int128 coefficient;
          if (wide_decimal::finalize(wide_decimal::extend(signed_value),
                                     target.sql_type.get_scale(),
                                     type.get_precision(),
                                     type.get_scale(),
                                     coefficient) != wide_decimal::Status::Ok) {
            throw std::overflow_error("DECIMAL cast exceeds declared precision");
          }
          final.coefficient = coefficient;
        }
      }
      if (out_targets[j].wide_decimal_layout == WideDecimalLayout::Value128) {
        const auto words = final.coefficient.value_or(wide_decimal::Int128{});
        const uint64_t seen = final.coefficient.has_value();
        std::memcpy(address(dst), &words.words[0], 8);
        std::memcpy(address(dst + 1), &words.words[1], 8);
        std::memcpy(address(dst + 2), &seen, 8);
      } else {
        const auto value =
            final.coefficient
                ? shared::reinterpret_bits<int64_t>(final.coefficient->words[0])
                : inline_int_null_val(type);
        set_component(address(dst), out_desc.getPaddedSlotWidthBytes(dst), value);
      }
    }
  });
  return out;
}

std::vector<TargetValue> ResultSet::getNextRow(const bool translate_strings,
                                               const bool decimal_to_double) const {
  std::lock_guard<std::mutex> lock(row_iteration_mutex_);
  if (!storage_ && !just_explain_) {
    return {};
  }
  materializeDeviceColumnarCpuStorageIfNeeded();
  if (fetched_so_far_ == 0 && hasDeferredLazyFetchChunks()) {
    std::vector<size_t> lazy_column_indices;
    lazy_column_indices.reserve(lazy_fetch_info_.size());
    for (size_t target_idx = 0; target_idx < lazy_fetch_info_.size(); ++target_idx) {
      if (lazy_fetch_info_[target_idx].is_lazily_fetched) {
        lazy_column_indices.push_back(target_idx);
      }
    }
    materializeDeferredLazyFetchColumnsForOutputRows(lazy_column_indices);
  }
  return getNextRowUnlocked(translate_strings, decimal_to_double);
}

std::vector<TargetValue> ResultSet::getNextRowUnlocked(
    const bool translate_strings,
    const bool decimal_to_double) const {
  if (just_explain_) {
    if (fetched_so_far_) {
      return {};
    }
    fetched_so_far_ = 1;
    return {explanation_};
  }
  return getNextRowImpl(translate_strings, decimal_to_double);
}

std::vector<TargetValue> ResultSet::getNextRowImpl(const bool translate_strings,
                                                   const bool decimal_to_double) const {
  size_t entry_buff_idx = 0;
  do {
    if (keep_first_ && fetched_so_far_ >= drop_first_ + keep_first_) {
      return {};
    }

    entry_buff_idx = advanceCursorToNextEntry();

    if (crt_row_buff_idx_ >= entryCount()) {
      CHECK_EQ(entryCount(), crt_row_buff_idx_);
      return {};
    }
    ++crt_row_buff_idx_;
    ++fetched_so_far_;

  } while (drop_first_ && fetched_so_far_ <= drop_first_);

  auto row = getRowAt(entry_buff_idx, translate_strings, decimal_to_double, false);
  CHECK(!row.empty());
  return row;
}

namespace {

const int8_t* columnar_elem_ptr(const size_t entry_idx,
                                const int8_t* col1_ptr,
                                const int8_t compact_sz1) {
  return col1_ptr + compact_sz1 * entry_idx;
}

int64_t int_resize_cast(const int64_t ival, const size_t sz) {
  switch (sz) {
    case 8:
      return ival;
    case 4:
      return static_cast<int32_t>(ival);
    case 2:
      return static_cast<int16_t>(ival);
    case 1:
      return static_cast<int8_t>(ival);
    default:
      UNREACHABLE();
  }
  UNREACHABLE();
  return 0;
}

int64_t normalize_encoded_null_value(const SQLTypeInfo& type_info, const int64_t value) {
  const auto encoding = type_info.get_compression();
  // A logical (NONE) descriptor can retain comp_param from its encoded source.
  // Its values, including the null sentinel, are in the logical domain.
  if ((encoding == kENCODING_FIXED || encoding == kENCODING_DATE_IN_DAYS) &&
      value == inline_fixed_encoding_null_val(type_info)) {
    return inline_int_null_val(get_logical_type_info(type_info));
  }
  return value;
}

}  // namespace

std::optional<double> ResultSet::wideDecimalAverage(const StorageLookupResult& lookup,
                                                    const size_t target_idx) const {
  const auto& storage = *lookup.storage_ptr;
  const auto& desc = storage.query_mem_desc_;
  const auto& target = storage.targets_.at(target_idx);
  const auto scale = target.wide_decimal_source_scale;
  if (target.wide_decimal_layout != WideDecimalLayout::Avg256 || !target.is_agg ||
      target.agg_kind != kAVG || target.sql_type.get_type() != kDOUBLE || scale < 0 ||
      scale > 76) {
    throw std::runtime_error("Invalid wide DECIMAL AVG result metadata");
  }
  const auto& slots = wide_decimal_result_slots(desc, target, target_idx);
  const auto idx = lookup.fixedup_entry_idx;
  const auto base = desc.didOutputColumnar() ? storage.buff_ + idx * sizeof(uint64_t)
                                             : row_ptr_rowwise(storage.buff_, desc, idx);
  const auto word = [&](size_t i) {
    uint64_t value;
    std::memcpy(&value, base + desc.getColOffInBytes(slots[i]), sizeof(value));
    return value;
  };
  const auto count = word(4);
  if (!count) {
    return std::nullopt;
  }
  return wide_decimal::average_to_double(
      {{word(0), word(1), word(2), word(3)}}, count, scale);
}

result_set::FinalizedDecimalTarget ResultSet::wideDecimalSortKey(
    const StorageLookupResult& lookup,
    const size_t target_idx) const {
  const auto* storage = lookup.storage_ptr;
  const auto& desc = storage->query_mem_desc_;
  const auto& target = storage->targets_.at(target_idx);
  const auto& slots = wide_decimal_result_slots(desc, target, target_idx);
  const auto i = lookup.fixedup_entry_idx;
  return desc.didOutputColumnar()
             ? read_wide_decimal(
                   desc, target, slots, storage->buff_, i * sizeof(uint64_t))
             : read_wide_decimal(
                   desc, target, slots, row_ptr_rowwise(storage->buff_, desc, i), 0);
}

ResultSet::SortTargetFormat ResultSet::getSortTargetFormat(
    const QueryMemoryDescriptor& desc,
    const TargetInfo& target,
    const size_t target_idx,
    const size_t slot_idx) const {
  const auto padded_width = desc.getPaddedSlotWidthBytes(slot_idx);
  const bool lazy =
      !lazy_fetch_info_.empty() && lazy_fetch_info_[target_idx].is_lazily_fetched;
  // A zero-width aggregate slot can stand for a group key stored separately.
  return {padded_width ? target_value_read_width(desc, target, slot_idx) : 0,
          takes_float_argument(target) ||
              (compact_type_for_result_set_read(target).get_type() == kFLOAT &&
               padded_width == sizeof(float) && (!desc.didOutputColumnar() || !lazy))};
}

namespace {
std::vector<bool> sort_target_mask(const std::list<Analyzer::OrderEntry>& order_entries,
                                   const size_t count) {
  std::vector<bool> mask(count);
  for (const auto& entry : order_entries) {
    CHECK_GE(entry.tle_no, 1);
    mask.at(static_cast<size_t>(entry.tle_no - 1)) = true;
  }
  return mask;
}
}  // namespace

void ResultSet::RowWiseTargetAccessor::initializeOffsetsForStorage(
    const std::list<Analyzer::OrderEntry>& order_entries) {
  const auto ordered = sort_target_mask(order_entries, result_set_->targets_.size());
  for (size_t storage_idx = 0; storage_idx < result_set_->appended_storage_.size() + 1;
       ++storage_idx) {
    const auto* storage = storage_idx == 0
                              ? result_set_->storage_.get()
                              : result_set_->appended_storage_[storage_idx - 1].get();
    CHECK(storage);
    const auto& query_mem_desc = storage->query_mem_desc_;
    const auto& targets = storage->targets_;
    const bool separate_varlen_storage = result_set_->separate_varlen_storage_valid_;

    offsets_for_storage_.push_back(
        RowWiseStorageOffsets{{},
                              get_row_bytes(query_mem_desc),
                              query_mem_desc.getEffectiveKeyWidth(),
                              align_to_int64(get_key_bytes_rowwise(query_mem_desc))});
    auto& storage_offsets = offsets_for_storage_.back();

    const int8_t* rowwise_target_ptr{0};

    size_t agg_col_idx = 0;
    for (size_t target_idx = 0; target_idx < targets.size(); ++target_idx) {
      const auto& agg_info = targets[target_idx];

      if (const auto count = wide_decimal_slot_count(agg_info.wide_decimal_layout)) {
        storage_offsets.target_offsets.push_back(TargetOffsets{});
        agg_col_idx += count;
        if (agg_col_idx < query_mem_desc.getSlotCount()) {
          rowwise_target_ptr = reinterpret_cast<const int8_t*>(
              query_mem_desc.getColOnlyOffInBytes(agg_col_idx));
        }
        continue;
      }
      auto ptr1 = rowwise_target_ptr;
      const auto compact_sz1 = query_mem_desc.getPaddedSlotWidthBytes(agg_col_idx)
                                   ? query_mem_desc.getPaddedSlotWidthBytes(agg_col_idx)
                                   : storage_offsets.key_width;

      const int8_t* ptr2{nullptr};
      int8_t compact_sz2{0};
      if ((agg_info.is_agg && agg_info.agg_kind == kAVG)) {
        ptr2 = ptr1 + compact_sz1;
        compact_sz2 = query_mem_desc.getPaddedSlotWidthBytes(agg_col_idx + 1);
      } else if (is_real_str_or_array(agg_info)) {
        ptr2 = ptr1 + compact_sz1;
        if (!separate_varlen_storage) {
          // None encoded strings explicitly attached to ResultSetStorage do not have a
          // second slot in the QueryMemoryDescriptor col width vector
          compact_sz2 = query_mem_desc.getPaddedSlotWidthBytes(agg_col_idx + 1);
        }
      }
      storage_offsets.target_offsets.push_back(TargetOffsets{
          ptr1,
          static_cast<size_t>(compact_sz1),
          ptr2,
          static_cast<size_t>(compact_sz2),
          ordered[target_idx] ? result_set_->getSortTargetFormat(
                                    query_mem_desc, agg_info, target_idx, agg_col_idx)
                              : SortTargetFormat{}});
      rowwise_target_ptr = advance_target_ptr_row_wise(rowwise_target_ptr,
                                                       agg_info,
                                                       agg_col_idx,
                                                       query_mem_desc,
                                                       separate_varlen_storage);

      agg_col_idx = advance_slot(agg_col_idx, agg_info, separate_varlen_storage);
    }
    CHECK_EQ(storage_offsets.target_offsets.size(), targets.size());
  }
}

InternalTargetValue ResultSet::RowWiseTargetAccessor::getColumnInternal(
    const int8_t* buff,
    const size_t entry_idx,
    const size_t target_logical_idx,
    const StorageLookupResult& storage_lookup_result) const {
  CHECK(buff);
  const int8_t* rowwise_target_ptr{nullptr};
  const int8_t* keys_ptr{nullptr};

  const size_t storage_idx = storage_lookup_result.storage_idx;

  CHECK_LT(storage_idx, offsets_for_storage_.size());
  const auto& storage_offsets = offsets_for_storage_[storage_idx];
  CHECK_LT(target_logical_idx, storage_offsets.target_offsets.size());

  const auto& offsets_for_target = storage_offsets.target_offsets[target_logical_idx];
  const auto* storage = storage_lookup_result.storage_ptr;
  CHECK(storage);
  const auto& query_mem_desc = storage->query_mem_desc_;
  const auto& agg_info = storage->targets_[target_logical_idx];
  const auto& type_info = agg_info.sql_type;

  keys_ptr = get_rowwise_ptr(buff, entry_idx, storage_offsets);
  rowwise_target_ptr = keys_ptr + storage_offsets.key_bytes_with_padding;
  auto ptr1 = rowwise_target_ptr + reinterpret_cast<size_t>(offsets_for_target.ptr1);
  auto compact_sz1 = offsets_for_target.compact_sz1;
  auto read_sz1 = offsets_for_target.format.read_width;
  if (query_mem_desc.targetGroupbyIndicesSize() > 0) {
    if (query_mem_desc.getTargetGroupbyIndex(target_logical_idx) >= 0) {
      ptr1 = keys_ptr + query_mem_desc.getTargetGroupbyIndex(target_logical_idx) *
                            storage_offsets.key_width;
      compact_sz1 = storage_offsets.key_width;
      read_sz1 = compact_sz1;
    }
  }
  auto i1 = result_set_->lazyReadInt(
      read_int_from_buff(ptr1, read_sz1), target_logical_idx, storage_lookup_result);
  i1 = normalize_translated_group_key_null(
      query_mem_desc, agg_info, target_logical_idx, i1);
  if (agg_info.is_agg && agg_info.agg_kind == kAVG) {
    CHECK(offsets_for_target.ptr2);
    const auto ptr2 =
        rowwise_target_ptr + reinterpret_cast<size_t>(offsets_for_target.ptr2);
    const auto i2 = read_int_from_buff(ptr2, offsets_for_target.compact_sz2);
    return InternalTargetValue(i1, i2);
  } else {
    if (type_info.is_string() && type_info.get_compression() == kENCODING_NONE) {
      CHECK(!agg_info.is_agg);
      if (!result_set_->lazy_fetch_info_.empty()) {
        CHECK_LT(target_logical_idx, result_set_->lazy_fetch_info_.size());
        const auto& col_lazy_fetch = result_set_->lazy_fetch_info_[target_logical_idx];
        if (col_lazy_fetch.is_lazily_fetched) {
          return InternalTargetValue(reinterpret_cast<const std::string*>(i1));
        }
      }
      if (result_set_->separate_varlen_storage_valid_) {
        if (i1 < 0) {
          CHECK_EQ(-1, i1);
          return InternalTargetValue(static_cast<const std::string*>(nullptr));
        }
        CHECK_LT(storage_lookup_result.storage_idx,
                 result_set_->serialized_varlen_buffer_.size());
        const auto& varlen_buffer_for_fragment =
            result_set_->serialized_varlen_buffer_[storage_lookup_result.storage_idx];
        CHECK_LT(static_cast<size_t>(i1), varlen_buffer_for_fragment.size());
        return InternalTargetValue(&varlen_buffer_for_fragment[i1]);
      }
      CHECK(offsets_for_target.ptr2);
      const auto ptr2 =
          rowwise_target_ptr + reinterpret_cast<size_t>(offsets_for_target.ptr2);
      const auto str_len = read_int_from_buff(ptr2, offsets_for_target.compact_sz2);
      CHECK_GE(str_len, 0);
      return result_set_->getVarlenOrderEntry(i1, str_len);
    } else if (agg_info.is_agg && agg_info.agg_kind == kMODE) {
      return InternalTargetValue(i1);  // AggMode*
    }
    const auto logical_i1 = normalize_encoded_null_value(type_info, i1);
    return InternalTargetValue(
        type_info.is_fp()
            ? i1
            : int_resize_cast(logical_i1,
                              get_logical_type_info(type_info).get_logical_size()));
  }
}

void ResultSet::ColumnWiseTargetAccessor::initializeOffsetsForStorage(
    const std::list<Analyzer::OrderEntry>& order_entries) {
  const auto ordered = sort_target_mask(order_entries, result_set_->targets_.size());
  for (size_t storage_idx = 0; storage_idx < result_set_->appended_storage_.size() + 1;
       ++storage_idx) {
    const auto* storage = storage_idx == 0
                              ? result_set_->storage_.get()
                              : result_set_->appended_storage_[storage_idx - 1].get();
    CHECK(storage);
    const auto& query_mem_desc = storage->query_mem_desc_;
    const auto& targets = storage->targets_;
    const bool separate_varlen_storage = result_set_->separate_varlen_storage_valid_;

    offsets_for_storage_.emplace_back();

    const int8_t* buff = storage->buff_;
    CHECK(buff);

    const int8_t* crt_col_ptr = get_cols_ptr(buff, query_mem_desc);

    size_t agg_col_idx = 0;
    for (size_t target_idx = 0; target_idx < targets.size(); ++target_idx) {
      const auto& agg_info = targets[target_idx];

      if (const auto count = wide_decimal_slot_count(agg_info.wide_decimal_layout)) {
        offsets_for_storage_[storage_idx].push_back(TargetOffsets{});
        agg_col_idx += count;
        if (agg_col_idx < query_mem_desc.getSlotCount()) {
          crt_col_ptr = buff + query_mem_desc.getColOffInBytes(agg_col_idx);
        }
        continue;
      }
      const auto compact_sz1 = query_mem_desc.getPaddedSlotWidthBytes(agg_col_idx)
                                   ? query_mem_desc.getPaddedSlotWidthBytes(agg_col_idx)
                                   : query_mem_desc.getEffectiveKeyWidth();

      const auto next_col_ptr =
          advance_to_next_columnar_target_buff(crt_col_ptr, query_mem_desc, agg_col_idx);
      const bool uses_two_slots =
          (agg_info.is_agg && agg_info.agg_kind == kAVG) ||
          (is_real_str_or_array(agg_info) && !separate_varlen_storage);
      const auto col2_ptr = uses_two_slots ? next_col_ptr : nullptr;
      const auto compact_sz2 =
          uses_two_slots ? query_mem_desc.getPaddedSlotWidthBytes(agg_col_idx + 1) : 0;

      offsets_for_storage_[storage_idx].push_back(TargetOffsets{
          crt_col_ptr,
          static_cast<size_t>(compact_sz1),
          col2_ptr,
          static_cast<size_t>(compact_sz2),
          ordered[target_idx] ? result_set_->getSortTargetFormat(
                                    query_mem_desc, agg_info, target_idx, agg_col_idx)
                              : SortTargetFormat{}});

      crt_col_ptr = next_col_ptr;
      if (uses_two_slots) {
        crt_col_ptr = advance_to_next_columnar_target_buff(
            crt_col_ptr, query_mem_desc, agg_col_idx + 1);
      }
      agg_col_idx = advance_slot(agg_col_idx, agg_info, separate_varlen_storage);
    }
    CHECK_EQ(offsets_for_storage_[storage_idx].size(), targets.size());
  }
}

InternalTargetValue ResultSet::ColumnWiseTargetAccessor::getColumnInternal(
    const int8_t* buff,
    const size_t entry_idx,
    const size_t target_logical_idx,
    const StorageLookupResult& storage_lookup_result) const {
  const size_t storage_idx = storage_lookup_result.storage_idx;

  CHECK_LT(storage_idx, offsets_for_storage_.size());
  CHECK_LT(target_logical_idx, offsets_for_storage_[storage_idx].size());

  const auto* storage = storage_lookup_result.storage_ptr;
  CHECK(storage);
  CHECK_LT(target_logical_idx, storage->targets_.size());
  const auto& query_mem_desc = storage->query_mem_desc_;
  const auto& offsets_for_target = offsets_for_storage_[storage_idx][target_logical_idx];
  const auto& agg_info = storage->targets_[target_logical_idx];
  const auto& type_info = agg_info.sql_type;
  auto ptr1 = offsets_for_target.ptr1;
  auto compact_sz1 = offsets_for_target.compact_sz1;
  auto read_sz1 = offsets_for_target.format.read_width;
  if (query_mem_desc.targetGroupbyIndicesSize() > 0) {
    const auto key_idx = query_mem_desc.getTargetGroupbyIndex(target_logical_idx);
    if (key_idx >= 0) {
      ptr1 = columnar_group_key_ptr(buff, query_mem_desc, key_idx);
      compact_sz1 = query_mem_desc.groupColWidth(key_idx);
      ptr1 += entry_idx * columnar_group_key_stride(query_mem_desc, key_idx);
      read_sz1 = compact_sz1;
    } else {
      ptr1 = columnar_elem_ptr(entry_idx, ptr1, compact_sz1);
    }
  } else {
    ptr1 = columnar_elem_ptr(entry_idx, ptr1, compact_sz1);
  }

  auto i1 = result_set_->lazyReadInt(
      read_int_from_buff(ptr1, read_sz1), target_logical_idx, storage_lookup_result);
  i1 = normalize_translated_group_key_null(
      query_mem_desc, agg_info, target_logical_idx, i1);
  if (agg_info.is_agg && agg_info.agg_kind == kAVG) {
    CHECK(offsets_for_target.ptr2);
    const auto i2 = read_int_from_buff(
        columnar_elem_ptr(
            entry_idx, offsets_for_target.ptr2, offsets_for_target.compact_sz2),
        offsets_for_target.compact_sz2);
    return InternalTargetValue(i1, i2);
  } else {
    // for TEXT ENCODING NONE:
    if (type_info.is_string() && type_info.get_compression() == kENCODING_NONE) {
      CHECK(!agg_info.is_agg);
      if (!result_set_->lazy_fetch_info_.empty()) {
        CHECK_LT(target_logical_idx, result_set_->lazy_fetch_info_.size());
        const auto& col_lazy_fetch = result_set_->lazy_fetch_info_[target_logical_idx];
        if (col_lazy_fetch.is_lazily_fetched) {
          return InternalTargetValue(reinterpret_cast<const std::string*>(i1));
        }
      }
      if (result_set_->separate_varlen_storage_valid_) {
        if (i1 < 0) {
          CHECK_EQ(-1, i1);
          return InternalTargetValue(static_cast<const std::string*>(nullptr));
        }
        CHECK_LT(storage_lookup_result.storage_idx,
                 result_set_->serialized_varlen_buffer_.size());
        const auto& varlen_buffer_for_fragment =
            result_set_->serialized_varlen_buffer_[storage_lookup_result.storage_idx];
        CHECK_LT(static_cast<size_t>(i1), varlen_buffer_for_fragment.size());
        return InternalTargetValue(&varlen_buffer_for_fragment[i1]);
      }
      CHECK(offsets_for_target.ptr2);
      const auto i2 = read_int_from_buff(
          columnar_elem_ptr(
              entry_idx, offsets_for_target.ptr2, offsets_for_target.compact_sz2),
          offsets_for_target.compact_sz2);
      CHECK_GE(i2, 0);
      return result_set_->getVarlenOrderEntry(i1, i2);
    }
    const auto logical_i1 = normalize_encoded_null_value(type_info, i1);
    return InternalTargetValue(
        type_info.is_fp()
            ? i1
            : int_resize_cast(logical_i1,
                              get_logical_type_info(type_info).get_logical_size()));
  }
}

InternalTargetValue ResultSet::getVarlenOrderEntry(const int64_t str_ptr,
                                                   const size_t str_len) const {
  char* host_str_ptr{nullptr};
  std::vector<int8_t> cpu_buffer;
  if (device_type_ == ExecutorDeviceType::GPU) {
    cpu_buffer.resize(str_len);
    getCudaAllocator()->copyFromDevice(&cpu_buffer[0],
                                       reinterpret_cast<int8_t*>(str_ptr),
                                       str_len,
                                       kSkipMemoryActivityLog);
    host_str_ptr = reinterpret_cast<char*>(&cpu_buffer[0]);
  } else {
    CHECK(device_type_ == ExecutorDeviceType::CPU);
    host_str_ptr = reinterpret_cast<char*>(str_ptr);
  }
  std::string str(host_str_ptr, str_len);
  return InternalTargetValue(row_set_mem_owner_->addString(str));
}

int64_t ResultSet::lazyReadInt(const int64_t ival,
                               const size_t target_logical_idx,
                               const StorageLookupResult& storage_lookup_result) const {
  if (!lazy_fetch_info_.empty()) {
    CHECK_LT(target_logical_idx, lazy_fetch_info_.size());
    const auto& col_lazy_fetch = lazy_fetch_info_[target_logical_idx];
    if (col_lazy_fetch.is_lazily_fetched) {
      CHECK_LT(static_cast<size_t>(storage_lookup_result.storage_idx),
               col_buffers_.size());
      int64_t ival_copy = ival;
      auto& frag_col_buffers =
          getColumnFrag(static_cast<size_t>(storage_lookup_result.storage_idx),
                        target_logical_idx,
                        col_lazy_fetch.local_col_id,
                        ival_copy);
      auto& frag_col_buffer = frag_col_buffers[col_lazy_fetch.local_col_id];
      CHECK_LT(target_logical_idx, targets_.size());
      const TargetInfo& target_info = targets_[target_logical_idx];
      CHECK(!target_info.is_agg);
      if (target_info.sql_type.is_string() &&
          target_info.sql_type.get_compression() == kENCODING_NONE) {
        VarlenDatum vd;
        bool is_end{false};
        ChunkIter_get_nth(
            reinterpret_cast<ChunkIter*>(const_cast<int8_t*>(frag_col_buffer)),
            ival_copy,
            false,
            &vd,
            &is_end);
        CHECK(!is_end);
        if (vd.is_null) {
          return 0;
        }
        std::string fetched_str(reinterpret_cast<char*>(vd.pointer), vd.length);
        return reinterpret_cast<int64_t>(row_set_mem_owner_->addString(fetched_str));
      }
      return result_set::lazy_decode(col_lazy_fetch, frag_col_buffer, ival_copy);
    }
  }
  return ival;
}

// Not all entries in the buffer represent a valid row. Advance the internal cursor
// used for the getNextRow method to the next row which is valid.
void ResultSet::advanceCursorToNextEntry(ResultSetRowIterator& iter) const {
  materializeDeviceColumnarCpuStorageIfNeeded();
  if (keep_first_ && iter.fetched_so_far_ >= drop_first_ + keep_first_) {
    iter.global_entry_idx_valid_ = false;
    return;
  }

  while (iter.crt_row_buff_idx_ < entryCount()) {
    const auto entry_idx = permutation_.empty() ? iter.crt_row_buff_idx_
                                                : permutation_[iter.crt_row_buff_idx_];
    const auto storage_lookup_result = findStorage(entry_idx);
    const auto storage = storage_lookup_result.storage_ptr;
    const auto fixedup_entry_idx = storage_lookup_result.fixedup_entry_idx;
    if (!storage->isEmptyEntry(fixedup_entry_idx)) {
      if (iter.fetched_so_far_ < drop_first_) {
        ++iter.fetched_so_far_;
      } else {
        break;
      }
    }
    ++iter.crt_row_buff_idx_;
  }
  if (permutation_.empty()) {
    iter.global_entry_idx_ = iter.crt_row_buff_idx_;
  } else {
    CHECK_LE(iter.crt_row_buff_idx_, permutation_.size());
    iter.global_entry_idx_ = iter.crt_row_buff_idx_ == permutation_.size()
                                 ? iter.crt_row_buff_idx_
                                 : permutation_[iter.crt_row_buff_idx_];
  }

  iter.global_entry_idx_valid_ = iter.crt_row_buff_idx_ < entryCount();

  if (iter.global_entry_idx_valid_) {
    ++iter.crt_row_buff_idx_;
    ++iter.fetched_so_far_;
  }
}

// Not all entries in the buffer represent a valid row. Advance the internal cursor
// used for the getNextRow method to the next row which is valid.
size_t ResultSet::advanceCursorToNextEntry() const {
  while (crt_row_buff_idx_ < entryCount()) {
    const auto entry_idx =
        permutation_.empty() ? crt_row_buff_idx_ : permutation_[crt_row_buff_idx_];
    const auto storage_lookup_result = findStorage(entry_idx);
    const auto storage = storage_lookup_result.storage_ptr;
    const auto fixedup_entry_idx = storage_lookup_result.fixedup_entry_idx;
    if (!storage->isEmptyEntry(fixedup_entry_idx)) {
      break;
    }
    ++crt_row_buff_idx_;
  }
  if (permutation_.empty()) {
    return crt_row_buff_idx_;
  }
  CHECK_LE(crt_row_buff_idx_, permutation_.size());
  return crt_row_buff_idx_ == permutation_.size() ? crt_row_buff_idx_
                                                  : permutation_[crt_row_buff_idx_];
}

size_t ResultSet::entryCount() const {
  return permutation_.empty() ? query_mem_desc_.getEntryCount() : permutation_.size();
}

size_t ResultSet::getBufferSizeBytes(const ExecutorDeviceType device_type) const {
  CHECK(storage_);
  return storage_->query_mem_desc_.getBufferSizeBytes(device_type);
}

namespace {

template <class T>
ScalarTargetValue make_scalar_tv(const T val) {
  return ScalarTargetValue(static_cast<int64_t>(val));
}

template <>
ScalarTargetValue make_scalar_tv(const float val) {
  return ScalarTargetValue(val);
}

template <>
ScalarTargetValue make_scalar_tv(const double val) {
  return ScalarTargetValue(val);
}

template <class T>
TargetValue build_array_target_value(
    const int8_t* buff,
    const size_t buff_sz,
    std::shared_ptr<RowSetMemoryOwner> row_set_mem_owner) {
  std::vector<ScalarTargetValue> values;
  auto buff_elems = reinterpret_cast<const T*>(buff);
  CHECK_EQ(size_t(0), buff_sz % sizeof(T));
  const size_t num_elems = buff_sz / sizeof(T);
  for (size_t i = 0; i < num_elems; ++i) {
    values.push_back(make_scalar_tv<T>(buff_elems[i]));
  }
  return ArrayTargetValue(values);
}

TargetValue build_string_array_target_value(
    const int32_t* buff,
    const size_t buff_sz,
    const shared::StringDictKey& dict_key,
    const bool translate_strings,
    std::shared_ptr<RowSetMemoryOwner> row_set_mem_owner) {
  std::vector<ScalarTargetValue> values;
  CHECK_EQ(size_t(0), buff_sz % sizeof(int32_t));
  const size_t num_elems = buff_sz / sizeof(int32_t);
  if (translate_strings) {
    for (size_t i = 0; i < num_elems; ++i) {
      const auto string_id = buff[i];

      if (string_id == NULL_INT) {
        values.emplace_back(NullableString(nullptr));
      } else {
        if (dict_key.dict_id == 0) {
          StringDictionaryProxy* sdp = row_set_mem_owner->getLiteralStringDictProxy();
          values.emplace_back(sdp->getString(string_id));
        } else {
          values.emplace_back(NullableString(
              row_set_mem_owner
                  ->getOrAddStringDictProxy(dict_key, /*with_generation=*/false)
                  ->getString(string_id)));
        }
      }
    }
  } else {
    for (size_t i = 0; i < num_elems; i++) {
      values.emplace_back(static_cast<int64_t>(buff[i]));
    }
  }
  return ArrayTargetValue(values);
}

TargetValue build_array_target_value(
    const SQLTypeInfo& array_ti,
    const int8_t* buff,
    const size_t buff_sz,
    const bool translate_strings,
    std::shared_ptr<RowSetMemoryOwner> row_set_mem_owner) {
  CHECK(array_ti.is_array());
  const auto& elem_ti = array_ti.get_elem_type();
  if (elem_ti.is_string()) {
    return build_string_array_target_value(reinterpret_cast<const int32_t*>(buff),
                                           buff_sz,
                                           elem_ti.getStringDictKey(),
                                           translate_strings,
                                           row_set_mem_owner);
  }
  switch (elem_ti.get_size()) {
    case 1:
      return build_array_target_value<int8_t>(buff, buff_sz, row_set_mem_owner);
    case 2:
      return build_array_target_value<int16_t>(buff, buff_sz, row_set_mem_owner);
    case 4:
      if (elem_ti.is_fp()) {
        return build_array_target_value<float>(buff, buff_sz, row_set_mem_owner);
      } else {
        return build_array_target_value<int32_t>(buff, buff_sz, row_set_mem_owner);
      }
    case 8:
      if (elem_ti.is_fp()) {
        return build_array_target_value<double>(buff, buff_sz, row_set_mem_owner);
      } else {
        return build_array_target_value<int64_t>(buff, buff_sz, row_set_mem_owner);
      }
    default:
      CHECK(false);
  }
  CHECK(false);
  return NullableString(nullptr);
}

template <class Tuple, size_t... indices>
inline std::vector<std::pair<const int8_t*, const int64_t>> make_vals_vector(
    std::index_sequence<indices...>,
    const Tuple& tuple) {
  return std::vector<std::pair<const int8_t*, const int64_t>>{
      std::make_pair(std::get<2 * indices>(tuple), std::get<2 * indices + 1>(tuple))...};
}

inline std::unique_ptr<ArrayDatum> lazy_fetch_chunk(const int8_t* ptr,
                                                    const int64_t varlen_ptr) {
  auto ad = std::make_unique<ArrayDatum>();
  bool is_end;
  ChunkIter_get_nth(reinterpret_cast<ChunkIter*>(const_cast<int8_t*>(ptr)),
                    varlen_ptr,
                    ad.get(),
                    &is_end);
  CHECK(!is_end);
  return ad;
}

struct GeoLazyFetchHandler {
  template <typename... T>
  static inline auto fetch(const SQLTypeInfo& geo_ti,
                           const ResultSet::GeoReturnType return_type,
                           T&&... vals) {
    constexpr int num_vals = sizeof...(vals);
    static_assert(
        num_vals % 2 == 0,
        "Must have consistent pointer/size pairs for lazy fetch of geo target values.");
    const auto vals_vector = make_vals_vector(std::make_index_sequence<num_vals / 2>{},
                                              std::make_tuple(vals...));
    std::array<VarlenDatumPtr, num_vals / 2> ad_arr;
    size_t ctr = 0;
    for (const auto& col_pair : vals_vector) {
      ad_arr[ctr] = lazy_fetch_chunk(col_pair.first, col_pair.second);
      // Regular chunk iterator used to fetch this datum sets the right nullness.
      // That includes the fixlen bounds array.
      // However it may incorrectly set it for the POINT coord array datum
      // if 1st byte happened to hold NULL_ARRAY_TINYINT. One should either use
      // the specialized iterator for POINT coords or rely on regular iterator +
      // reset + recheck, which is what is done below.
      auto is_point = (geo_ti.get_type() == kPOINT && ctr == 0);
      if (is_point) {
        // Resetting POINT coords array nullness here
        ad_arr[ctr]->is_null = false;
      }
      if (!geo_ti.get_notnull()) {
        // Recheck and set nullness
        if (ad_arr[ctr]->length == 0 || ad_arr[ctr]->pointer == NULL ||
            (is_point &&
             is_null_point(geo_ti, ad_arr[ctr]->pointer, ad_arr[ctr]->length))) {
          ad_arr[ctr]->is_null = true;
        }
      }
      ctr++;
    }
    return ad_arr;
  }
};

inline std::unique_ptr<ArrayDatum> fetch_data_from_gpu(int64_t varlen_ptr,
                                                       const int64_t length,
                                                       CudaAllocator* cuda_allocator) {
  auto cpu_buf =
      std::shared_ptr<int8_t>(new int8_t[length], std::default_delete<int8_t[]>());
  cuda_allocator->copyFromDevice(cpu_buf.get(),
                                 reinterpret_cast<int8_t*>(varlen_ptr),
                                 length,
                                 kSkipMemoryActivityLog);
  // Just fetching the data from gpu, not checking geo nullness
  return std::make_unique<ArrayDatum>(length, cpu_buf, false);
}

struct GeoQueryOutputFetchHandler {
  static inline auto yieldGpuPtrFetcher() {
    return [](const int64_t ptr, const int64_t length) -> VarlenDatumPtr {
      // Just fetching the data from gpu, not checking geo nullness
      return std::make_unique<VarlenDatum>(length, reinterpret_cast<int8_t*>(ptr), false);
    };
  }

  static inline auto yieldGpuDatumFetcher(CudaAllocator* cuda_allocator) {
    return [cuda_allocator](const int64_t ptr, const int64_t length) -> VarlenDatumPtr {
      return fetch_data_from_gpu(ptr, length, cuda_allocator);
    };
  }

  static inline auto yieldCpuDatumFetcher() {
    return [](const int64_t ptr, const int64_t length) -> VarlenDatumPtr {
      // Just fetching the data from gpu, not checking geo nullness
      return std::make_unique<VarlenDatum>(length, reinterpret_cast<int8_t*>(ptr), false);
    };
  }

  template <typename... T>
  static inline auto fetch(const SQLTypeInfo& geo_ti,
                           const ResultSet::GeoReturnType return_type,
                           CudaAllocator* cuda_allocator,
                           const bool fetch_data_from_gpu,
                           T&&... vals) {
    auto ad_arr_generator = [&](auto datum_fetcher) {
      constexpr int num_vals = sizeof...(vals);
      static_assert(
          num_vals % 2 == 0,
          "Must have consistent pointer/size pairs for lazy fetch of geo target values.");
      const auto vals_vector = std::vector<int64_t>{vals...};

      std::array<VarlenDatumPtr, num_vals / 2> ad_arr;
      size_t ctr = 0;
      for (size_t i = 0; i < vals_vector.size(); i += 2, ctr++) {
        if (vals_vector[i] == 0) {
          // projected null
          CHECK(!geo_ti.get_notnull());
          ad_arr[ctr] = std::make_unique<ArrayDatum>(0, nullptr, true);
          continue;
        }
        ad_arr[ctr] = datum_fetcher(vals_vector[i], vals_vector[i + 1]);
        // All fetched datums come in with is_null set to false
        if (!geo_ti.get_notnull()) {
          bool is_null = false;
          // Now need to set the nullness
          if (ad_arr[ctr]->length == 0 || ad_arr[ctr]->pointer == NULL) {
            is_null = true;
          } else if (geo_ti.get_type() == kPOINT && ctr == 0 &&
                     is_null_point(geo_ti, ad_arr[ctr]->pointer, ad_arr[ctr]->length)) {
            is_null = true;  // recognizes compressed and uncompressed points
          } else if (ad_arr[ctr]->length == 4 * sizeof(double)) {
            // Bounds
            auto dti = SQLTypeInfo(kARRAY, 0, 0, false, kENCODING_NONE, 0, kDOUBLE);
            is_null = dti.is_null_fixlen_array(ad_arr[ctr]->pointer, ad_arr[ctr]->length);
          }
          ad_arr[ctr]->is_null = is_null;
        }
      }
      return ad_arr;
    };

    if (fetch_data_from_gpu) {
      if (return_type == ResultSet::GeoReturnType::GeoTargetValueGpuPtr) {
        return ad_arr_generator(yieldGpuPtrFetcher());
      } else {
        return ad_arr_generator(yieldGpuDatumFetcher(cuda_allocator));
      }
    } else {
      return ad_arr_generator(yieldCpuDatumFetcher());
    }
  }
};

template <SQLTypes GEO_SOURCE_TYPE, typename GeoTargetFetcher>
struct GeoTargetValueBuilder {
  template <typename... T>
  static inline TargetValue build(const SQLTypeInfo& geo_ti,
                                  const ResultSet::GeoReturnType return_type,
                                  T&&... vals) {
    auto ad_arr = GeoTargetFetcher::fetch(geo_ti, return_type, std::forward<T>(vals)...);
    static_assert(std::tuple_size<decltype(ad_arr)>::value > 0,
                  "ArrayDatum array for Geo Target must contain at least one value.");

    // Fetcher sets the geo nullness based on geo typeinfo's notnull, type and
    // compression. Serializers will generate appropriate NULL geo where necessary.
    switch (return_type) {
      case ResultSet::GeoReturnType::GeoTargetValue: {
        if (!geo_ti.get_notnull() && ad_arr[0]->is_null) {
          return GeoTargetValue();
        }
        return GeoReturnTypeTraits<ResultSet::GeoReturnType::GeoTargetValue,
                                   GEO_SOURCE_TYPE>::GeoSerializerType::serialize(geo_ti,
                                                                                  ad_arr);
      }
      case ResultSet::GeoReturnType::WktString: {
        if (!geo_ti.get_notnull() && ad_arr[0]->is_null) {
          // Generating NULL wkt string to represent NULL geo
          return NullableString(nullptr);
        }
        return GeoReturnTypeTraits<ResultSet::GeoReturnType::WktString,
                                   GEO_SOURCE_TYPE>::GeoSerializerType::serialize(geo_ti,
                                                                                  ad_arr);
      }
      case ResultSet::GeoReturnType::GeoTargetValuePtr:
      case ResultSet::GeoReturnType::GeoTargetValueGpuPtr: {
        if (!geo_ti.get_notnull() && ad_arr[0]->is_null) {
          // NULL geo
          // Pass along null datum, instead of an empty/null GeoTargetValuePtr
          // return GeoTargetValuePtr();
        }
        return GeoReturnTypeTraits<ResultSet::GeoReturnType::GeoTargetValuePtr,
                                   GEO_SOURCE_TYPE>::GeoSerializerType::serialize(geo_ti,
                                                                                  ad_arr);
      }
      default: {
        UNREACHABLE();
        return NullableString(nullptr);
      }
    }
  }
};

template <typename T>
inline std::pair<int64_t, int64_t> get_frag_id_and_local_idx(
    const std::vector<std::vector<T>>& frag_offsets,
    const size_t tab_or_col_idx,
    const int64_t global_idx) {
  CHECK_GE(global_idx, int64_t(0));
  CHECK(!frag_offsets.empty());
  for (int64_t frag_id = static_cast<int64_t>(frag_offsets.size()) - 1; frag_id >= 0;
       --frag_id) {
    CHECK_LT(tab_or_col_idx, frag_offsets[frag_id].size());
    const auto frag_off = static_cast<int64_t>(frag_offsets[frag_id][tab_or_col_idx]);
    if (frag_off <= global_idx) {
      return {frag_id, global_idx - frag_off};
    }
  }
  return {-1, -1};
}

}  // namespace

// clang-format off
// formatted by clang-format 14.0.6
ScalarTargetValue ResultSet::convertToScalarTargetValue(SQLTypeInfo const& ti,
                                                        bool const translate_strings,
                                                        int64_t const val) const {
  if (ti.is_string()) {
    CHECK_EQ(kENCODING_DICT, ti.get_compression());
    return makeStringTargetValue(ti, translate_strings, val);
  } else {
    return ti.is_any<kDOUBLE>()  ? ScalarTargetValue(shared::bit_cast<double>(val))
           : ti.is_any<kFLOAT>() ? ScalarTargetValue(shared::bit_cast<float>(val))
                                 : ScalarTargetValue(val);
  }
}

ScalarTargetValue ResultSet::nullScalarTargetValue(SQLTypeInfo const& ti,
                                                   bool const translate_strings) {
  return ti.is_any<kDOUBLE>()  ? ScalarTargetValue(NULL_DOUBLE)
         : ti.is_any<kFLOAT>() ? ScalarTargetValue(NULL_FLOAT)
         : ti.is_string()      ? translate_strings
                                     ? ScalarTargetValue(NullableString(nullptr))
                                     : ScalarTargetValue(static_cast<int64_t>(NULL_INT))
                               : ScalarTargetValue(inline_int_null_val(ti));
}

bool ResultSet::isLessThan(SQLTypeInfo const& ti,
                           int64_t const lhs,
                           int64_t const rhs) const {
  if (ti.is_string()) {
    CHECK_EQ(kENCODING_DICT, ti.get_compression());
    return getString(ti, lhs) < getString(ti, rhs);
  } else {
    return ti.is_any<kDOUBLE>()
               ? shared::bit_cast<double>(lhs) < shared::bit_cast<double>(rhs)
           : ti.is_any<kFLOAT>()
               ? shared::bit_cast<float>(lhs) < shared::bit_cast<float>(rhs)
               : lhs < rhs;
  }
}

bool ResultSet::isNullIval(SQLTypeInfo const& ti,
                           bool const translate_strings,
                           int64_t const ival) {
  return ti.is_any<kDOUBLE>()  ? shared::bit_cast<double>(ival) == NULL_DOUBLE
         : ti.is_any<kFLOAT>() ? shared::bit_cast<float>(ival) == NULL_FLOAT
         : ti.is_string()      ? translate_strings ? ival == NULL_INT : ival == 0
                               : ival == inline_int_null_val(ti);
}
// clang-format on

ResultSet::ColumnFragmentLookupResult ResultSet::resolveColumnFragment(
    const size_t storage_idx,
    const size_t col_logical_idx,
    const int local_col_id,
    const int64_t global_idx) const {
  CHECK_LT(static_cast<size_t>(storage_idx), col_buffers_.size());
  CHECK_GE(local_col_id, 0);
  const auto local_col_idx = static_cast<size_t>(local_col_id);
  CHECK_LT(col_logical_idx, lazy_fetch_info_.size());
  const auto row_id = lazy_fetch_info_[col_logical_idx].row_id;
  const auto column_buffer_layout_for = [&](const size_t candidate_storage_idx) {
    ColumnBufferLayout column_buffer_layout = ColumnBufferLayout::Fragment;
    if (candidate_storage_idx < col_buffer_layouts_.size() &&
        !col_buffer_layouts_[candidate_storage_idx].empty() &&
        local_col_idx < col_buffer_layouts_[candidate_storage_idx].front().size()) {
      column_buffer_layout =
          col_buffer_layouts_[candidate_storage_idx].front()[local_col_idx];
    }
    return column_buffer_layout;
  };

  struct FragLookupResult {
    bool found{false};
    size_t storage_idx{0};
    size_t frag_id{0};
    int64_t local_idx{0};
  };

  const auto find_fragment_for_storage = [&](const size_t candidate_storage_idx,
                                             const int64_t candidate_global_idx) {
    FragLookupResult result;
    result.storage_idx = candidate_storage_idx;
    result.local_idx = candidate_global_idx;

    const auto column_buffer_layout = column_buffer_layout_for(candidate_storage_idx);
    if (column_buffer_layout == ColumnBufferLayout::Linearized) {
      if (!col_buffers_[candidate_storage_idx].empty()) {
        result.found = true;
      }
      return result;
    }
    CHECK(column_buffer_layout != ColumnBufferLayout::Segmented)
        << "Segmented column buffers cannot be lazily materialized on the host"
        << " storage_idx=" << candidate_storage_idx
        << " col_logical_idx=" << col_logical_idx << " local_col_id=" << local_col_id;

    if (row_id == LazyRowId::Fragment &&
        col_buffers_[candidate_storage_idx].size() == size_t(1)) {
      result.found = true;
      return result;
    }
    if (candidate_storage_idx >= frag_offsets_.size() ||
        frag_offsets_[candidate_storage_idx].empty()) {
      if (col_buffers_[candidate_storage_idx].size() == size_t(1)) {
        result.found = true;
      }
      return result;
    }

    CHECK_LT(col_logical_idx, frag_offsets_[candidate_storage_idx].front().size());
    const auto frag_offset_idx = col_logical_idx;
    const auto first_frag_offset =
        frag_offsets_[candidate_storage_idx].front()[frag_offset_idx];
    if (first_frag_offset < int64_t(0)) {
      return result;
    }

    const auto resolve_global_idx = [&](const int64_t resolved_global_idx) {
      FragLookupResult resolved_result;
      resolved_result.storage_idx = candidate_storage_idx;
      resolved_result.local_idx = candidate_global_idx;

      int64_t frag_id = 0;
      int64_t local_idx = resolved_global_idx;
      if (candidate_storage_idx < consistent_frag_sizes_.size() &&
          frag_offset_idx < consistent_frag_sizes_[candidate_storage_idx].size() &&
          consistent_frag_sizes_[candidate_storage_idx][frag_offset_idx] != -1 &&
          consistent_frag_sizes_[candidate_storage_idx][frag_offset_idx] !=
              std::numeric_limits<int64_t>::max()) {
        const auto relative_idx = row_id == LazyRowId::Fragment
                                      ? candidate_global_idx
                                      : resolved_global_idx - first_frag_offset;
        if (relative_idx < int64_t(0)) {
          return resolved_result;
        }
        frag_id =
            relative_idx / consistent_frag_sizes_[candidate_storage_idx][frag_offset_idx];
        local_idx =
            relative_idx % consistent_frag_sizes_[candidate_storage_idx][frag_offset_idx];
      } else {
        std::tie(frag_id, local_idx) = get_frag_id_and_local_idx(
            frag_offsets_[candidate_storage_idx], frag_offset_idx, resolved_global_idx);
        CHECK_LE(local_idx, resolved_global_idx);
      }

      if (frag_id < int64_t(0) ||
          static_cast<size_t>(frag_id) >= col_buffers_[candidate_storage_idx].size()) {
        return resolved_result;
      }

      resolved_result.found = true;
      resolved_result.frag_id = static_cast<size_t>(frag_id);
      resolved_result.local_idx = local_idx;
      return resolved_result;
    };

    if (row_id == LazyRowId::StorageLocal) {
      // Storage-local lazy row ids are relative to the producing storage. Fragment
      // offsets are global across appended storages, so translate them here.
      return resolve_global_idx(candidate_global_idx + first_frag_offset);
    }

    if (row_id == LazyRowId::Fragment || candidate_global_idx >= first_frag_offset) {
      result = resolve_global_idx(candidate_global_idx);
      if (result.found) {
        return result;
      }
    }
    return result;
  };

  auto lookup_result = find_fragment_for_storage(storage_idx, global_idx);
  if (!lookup_result.found && row_id == LazyRowId::Global) {
    for (size_t candidate_storage_idx = 0; candidate_storage_idx < col_buffers_.size();
         ++candidate_storage_idx) {
      if (candidate_storage_idx == storage_idx) {
        continue;
      }
      lookup_result = find_fragment_for_storage(candidate_storage_idx, global_idx);
      if (lookup_result.found) {
        break;
      }
    }
  }

  CHECK(lookup_result.found) << " storage_idx=" << storage_idx
                             << " col_logical_idx=" << col_logical_idx
                             << " local_col_id=" << local_col_id
                             << " global_idx=" << global_idx;
  return ColumnFragmentLookupResult{
      lookup_result.storage_idx, lookup_result.frag_id, lookup_result.local_idx};
}

const std::vector<const int8_t*>& ResultSet::getColumnFrag(const size_t storage_idx,
                                                           const size_t col_logical_idx,
                                                           const int local_col_id,
                                                           int64_t& global_idx) const {
  const auto local_col_idx = static_cast<size_t>(local_col_id);
  const auto lookup_result =
      resolveColumnFragment(storage_idx, col_logical_idx, local_col_id, global_idx);
  global_idx = lookup_result.local_row_idx;
  auto& frag_col_buffers =
      col_buffers_[lookup_result.storage_idx][lookup_result.fragment_idx];
  CHECK_LT(local_col_idx, frag_col_buffers.size());
  if (!deferred_lazy_fetch_chunks_.empty()) {
    CHECK_LT(lookup_result.storage_idx, deferred_lazy_fetch_chunks_.size());
    const auto& storage_deferred_chunks =
        deferred_lazy_fetch_chunks_[lookup_result.storage_idx];
    if (!storage_deferred_chunks.empty()) {
      CHECK_LT(lookup_result.fragment_idx, storage_deferred_chunks.size());
      CHECK_LT(local_col_idx, storage_deferred_chunks[lookup_result.fragment_idx].size());
      const auto& deferred_chunk =
          storage_deferred_chunks[lookup_result.fragment_idx][local_col_idx];
      if (deferred_chunk &&
          !isDeferredLazyFetchColumnMaterializedForAllRows(col_logical_idx)) {
        deferred_chunk->materializeRow(global_idx, frag_col_buffers[local_col_idx]);
      }
    }
  }
  return frag_col_buffers;
}

const VarlenOutputInfo* ResultSet::getVarlenOutputInfo(const size_t entry_idx) const {
  auto storage_lookup_result = findStorage(entry_idx);
  CHECK(storage_lookup_result.storage_ptr);
  return storage_lookup_result.storage_ptr->getVarlenOutputInfo();
}

/**
 * For each specified column, this function goes through all available storages and copies
 * its content into a contiguous output_buffer
 */
void ResultSet::copyColumnIntoBuffer(const size_t column_idx,
                                     int8_t* output_buffer,
                                     const size_t output_buffer_size) const {
  materializeDeviceColumnarCpuStorageIfNeeded();
  CHECK(isDirectColumnarConversionPossible());
  if (hasWideDecimalColumn(column_idx)) {
    throw std::invalid_argument("Cannot copy a wide DECIMAL as a scalar column");
  }
  CHECK(output_buffer_size > 0);
  CHECK(output_buffer);
  const auto first_slot =
      query_mem_desc_.getColSlotContext().getSlotsForCol(column_idx).front();
  const auto column_width = query_mem_desc_.getPaddedSlotWidthBytes(first_slot);
  size_t out_buff_offset = 0;

  struct CopySegment {
    const int8_t* src;
    int8_t* dst;
    size_t size;
  };
  std::vector<CopySegment> copy_segments;
  copy_segments.reserve(appended_storage_.size() + 1);

  const auto add_copy_segment = [&](const ResultSetStorage* storage) {
    CHECK(storage);
    const auto& desc = storage->query_mem_desc_;
    const size_t crt_storage_row_count = desc.getEntryCount();
    if (crt_storage_row_count == 0) {
      return;
    }
    CHECK_LE(out_buff_offset, output_buffer_size);
    const auto slot = desc.getColSlotContext().getSlotsForCol(column_idx).front();
    if (desc.getPaddedSlotWidthBytes(slot) != column_width) {
      throw std::invalid_argument("Cannot copy column segments with different strides");
    }
    if (column_width &&
        crt_storage_row_count > (output_buffer_size - out_buff_offset) / column_width) {
      throw std::length_error("Insufficient space for column segments");
    }
    const size_t crt_buffer_size = crt_storage_row_count * column_width;
    const size_t column_offset = desc.getColOffInBytes(slot);
    copy_segments.push_back(CopySegment{storage->getUnderlyingBuffer() + column_offset,
                                        output_buffer + out_buff_offset,
                                        crt_buffer_size});
    out_buff_offset += crt_buffer_size;
  };

  add_copy_segment(storage_.get());
  for (const auto& appended_storage : appended_storage_) {
    add_copy_segment(appended_storage.get());
  }

  constexpr size_t parallel_copy_threshold = 8 * 1024 * 1024;
  const bool use_parallel_copy = g_enable_result_reduction_pipeline &&
                                 copy_segments.size() > 1 &&
                                 out_buff_offset >= parallel_copy_threshold;
  if (!use_parallel_copy) {
    for (const auto& segment : copy_segments) {
      std::memcpy(segment.dst, segment.src, segment.size);
    }
    return;
  }

  threading::parallel_for(threading::blocked_range<size_t>(0, copy_segments.size()),
                          [&](const threading::blocked_range<size_t>& range) {
                            for (size_t i = range.begin(); i != range.end(); ++i) {
                              const auto& segment = copy_segments[i];
                              std::memcpy(segment.dst, segment.src, segment.size);
                            }
                          });
}

template <typename ENTRY_TYPE, QueryDescriptionType QUERY_TYPE, bool COLUMNAR_FORMAT>
ENTRY_TYPE ResultSet::getEntryAt(const size_t row_idx,
                                 const size_t target_idx,
                                 const size_t slot_idx) const {
  if constexpr (QUERY_TYPE == QueryDescriptionType::GroupByPerfectHash) {  // NOLINT
    if constexpr (COLUMNAR_FORMAT) {                                       // NOLINT
      return getColumnarPerfectHashEntryAt<ENTRY_TYPE>(row_idx, target_idx, slot_idx);
    } else {
      return getRowWisePerfectHashEntryAt<ENTRY_TYPE>(row_idx, target_idx, slot_idx);
    }
  } else if constexpr (QUERY_TYPE == QueryDescriptionType::GroupByBaselineHash) {
    if constexpr (COLUMNAR_FORMAT) {  // NOLINT
      return getColumnarBaselineEntryAt<ENTRY_TYPE>(row_idx, target_idx, slot_idx);
    } else {
      return getRowWiseBaselineEntryAt<ENTRY_TYPE>(row_idx, target_idx, slot_idx);
    }
  } else {
    UNREACHABLE() << "Invalid query type is used";
    return 0;
  }
}

#define DEF_GET_ENTRY_AT(query_type, columnar_output)                         \
  template DATA_T ResultSet::getEntryAt<DATA_T, query_type, columnar_output>( \
      const size_t row_idx, const size_t target_idx, const size_t slot_idx) const;

#define DATA_T int64_t
DEF_GET_ENTRY_AT(QueryDescriptionType::GroupByPerfectHash, true)
DEF_GET_ENTRY_AT(QueryDescriptionType::GroupByPerfectHash, false)
DEF_GET_ENTRY_AT(QueryDescriptionType::GroupByBaselineHash, true)
DEF_GET_ENTRY_AT(QueryDescriptionType::GroupByBaselineHash, false)
#undef DATA_T

#define DATA_T int32_t
DEF_GET_ENTRY_AT(QueryDescriptionType::GroupByPerfectHash, true)
DEF_GET_ENTRY_AT(QueryDescriptionType::GroupByPerfectHash, false)
DEF_GET_ENTRY_AT(QueryDescriptionType::GroupByBaselineHash, true)
DEF_GET_ENTRY_AT(QueryDescriptionType::GroupByBaselineHash, false)
#undef DATA_T

#define DATA_T int16_t
DEF_GET_ENTRY_AT(QueryDescriptionType::GroupByPerfectHash, true)
DEF_GET_ENTRY_AT(QueryDescriptionType::GroupByPerfectHash, false)
DEF_GET_ENTRY_AT(QueryDescriptionType::GroupByBaselineHash, true)
DEF_GET_ENTRY_AT(QueryDescriptionType::GroupByBaselineHash, false)
#undef DATA_T

#define DATA_T int8_t
DEF_GET_ENTRY_AT(QueryDescriptionType::GroupByPerfectHash, true)
DEF_GET_ENTRY_AT(QueryDescriptionType::GroupByPerfectHash, false)
DEF_GET_ENTRY_AT(QueryDescriptionType::GroupByBaselineHash, true)
DEF_GET_ENTRY_AT(QueryDescriptionType::GroupByBaselineHash, false)
#undef DATA_T

#define DATA_T float
DEF_GET_ENTRY_AT(QueryDescriptionType::GroupByPerfectHash, true)
DEF_GET_ENTRY_AT(QueryDescriptionType::GroupByPerfectHash, false)
DEF_GET_ENTRY_AT(QueryDescriptionType::GroupByBaselineHash, true)
DEF_GET_ENTRY_AT(QueryDescriptionType::GroupByBaselineHash, false)
#undef DATA_T

#define DATA_T double
DEF_GET_ENTRY_AT(QueryDescriptionType::GroupByPerfectHash, true)
DEF_GET_ENTRY_AT(QueryDescriptionType::GroupByPerfectHash, false)
DEF_GET_ENTRY_AT(QueryDescriptionType::GroupByBaselineHash, true)
DEF_GET_ENTRY_AT(QueryDescriptionType::GroupByBaselineHash, false)
#undef DATA_T

#undef DEF_GET_ENTRY_AT

/**
 * Directly accesses the result set's storage buffer for a particular data type (columnar
 * output, perfect hash group by)
 *
 * NOTE: Currently, only used in direct columnarization
 */
template <typename ENTRY_TYPE>
ENTRY_TYPE ResultSet::getColumnarPerfectHashEntryAt(const size_t row_idx,
                                                    const size_t target_idx,
                                                    const size_t slot_idx) const {
  const auto storage_lookup_result = findStorage(row_idx);
  const auto storage = storage_lookup_result.storage_ptr;
  const auto local_entry_idx = storage_lookup_result.fixedup_entry_idx;
  const auto& storage_query_mem_desc = storage->query_mem_desc_;
  const auto& result_query_mem_desc = query_mem_desc_;
  int64_t target_groupby_idx = -1;
  if (target_idx < result_query_mem_desc.targetGroupbyIndicesSize()) {
    target_groupby_idx = result_query_mem_desc.getTargetGroupbyIndex(target_idx);
  }
  if (target_groupby_idx >= 0) {
    if (storage_query_mem_desc.usesGetGroupValueFast() &&
        !storage_query_mem_desc.mustUseBaselineSort()) {
      const auto bucket =
          storage_query_mem_desc.getBucket() ? storage_query_mem_desc.getBucket() : 1;
      return static_cast<ENTRY_TYPE>(storage_query_mem_desc.getMinVal() +
                                     static_cast<int64_t>(local_entry_idx) * bucket);
    }
    const auto column_offset =
        storage_query_mem_desc.getPrependedGroupColOffInBytes(target_groupby_idx);
    const auto physical_group_width =
        columnar_group_key_stride(storage_query_mem_desc, target_groupby_idx);
    const auto storage_buffer = storage->getUnderlyingBuffer() + column_offset;
    return *reinterpret_cast<const ENTRY_TYPE*>(storage_buffer +
                                                local_entry_idx * physical_group_width);
  }
  const auto column_offset = storage_query_mem_desc.getColOffInBytes(slot_idx);
  const auto storage_buffer = storage->getUnderlyingBuffer() + column_offset;
  return reinterpret_cast<const ENTRY_TYPE*>(storage_buffer)[local_entry_idx];
}

/**
 * Directly accesses the result set's storage buffer for a particular data type (row-wise
 * output, perfect hash group by)
 *
 * NOTE: Currently, only used in direct columnarization
 */
template <typename ENTRY_TYPE>
ENTRY_TYPE ResultSet::getRowWisePerfectHashEntryAt(const size_t row_idx,
                                                   const size_t target_idx,
                                                   const size_t slot_idx) const {
  const auto storage_lookup_result = findStorage(row_idx);
  const auto storage = storage_lookup_result.storage_ptr;
  const auto local_entry_idx = storage_lookup_result.fixedup_entry_idx;
  const auto& storage_query_mem_desc = storage->query_mem_desc_;
  const auto& result_query_mem_desc = query_mem_desc_;
  int64_t target_groupby_idx = -1;
  if (target_idx < result_query_mem_desc.targetGroupbyIndicesSize()) {
    target_groupby_idx = result_query_mem_desc.getTargetGroupbyIndex(target_idx);
  }
  if (target_groupby_idx >= 0) {
    if (storage_query_mem_desc.usesGetGroupValueFast() &&
        !storage_query_mem_desc.mustUseBaselineSort()) {
      const auto bucket =
          storage_query_mem_desc.getBucket() ? storage_query_mem_desc.getBucket() : 1;
      return static_cast<ENTRY_TYPE>(storage_query_mem_desc.getMinVal() +
                                     static_cast<int64_t>(local_entry_idx) * bucket);
    }
    auto keys_ptr = row_ptr_rowwise(
        storage->getUnderlyingBuffer(), storage_query_mem_desc, local_entry_idx);
    const auto storage_buffer =
        keys_ptr + target_groupby_idx * storage_query_mem_desc.getEffectiveKeyWidth();
    return *reinterpret_cast<const ENTRY_TYPE*>(storage_buffer);
  }
  const size_t row_offset = storage_query_mem_desc.getRowSize() * local_entry_idx;
  const size_t column_offset = storage_query_mem_desc.getColOffInBytes(slot_idx);
  const int8_t* storage_buffer =
      storage->getUnderlyingBuffer() + row_offset + column_offset;
  return *reinterpret_cast<const ENTRY_TYPE*>(storage_buffer);
}

/**
 * Directly accesses the result set's storage buffer for a particular data type (columnar
 * output, baseline hash group by)
 *
 * NOTE: Currently, only used in direct columnarization
 */
template <typename ENTRY_TYPE>
ENTRY_TYPE ResultSet::getRowWiseBaselineEntryAt(const size_t row_idx,
                                                const size_t target_idx,
                                                const size_t slot_idx) const {
  const auto storage_lookup_result = findStorage(row_idx);
  const auto storage = storage_lookup_result.storage_ptr;
  const auto local_entry_idx = storage_lookup_result.fixedup_entry_idx;
  const auto& query_mem_desc = storage->query_mem_desc_;
  int64_t target_groupby_idx = -1;
  if (target_idx < query_mem_desc.targetGroupbyIndicesSize()) {
    target_groupby_idx = query_mem_desc.getTargetGroupbyIndex(target_idx);
  }
  auto keys_ptr =
      row_ptr_rowwise(storage->getUnderlyingBuffer(), query_mem_desc, local_entry_idx);
  const auto column_offset =
      target_groupby_idx < 0 ? query_mem_desc.getColOffInBytes(slot_idx)
                             : target_groupby_idx * query_mem_desc.getEffectiveKeyWidth();
  const auto storage_buffer = keys_ptr + column_offset;
  return *reinterpret_cast<const ENTRY_TYPE*>(storage_buffer);
}

/**
 * Directly accesses the result set's storage buffer for a particular data type (row-wise
 * output, baseline hash group by)
 *
 * NOTE: Currently, only used in direct columnarization
 */
template <typename ENTRY_TYPE>
ENTRY_TYPE ResultSet::getColumnarBaselineEntryAt(const size_t row_idx,
                                                 const size_t target_idx,
                                                 const size_t slot_idx) const {
  const auto storage_lookup_result = findStorage(row_idx);
  const auto storage = storage_lookup_result.storage_ptr;
  const auto local_entry_idx = storage_lookup_result.fixedup_entry_idx;
  const auto& query_mem_desc = storage->query_mem_desc_;
  int64_t target_groupby_idx = -1;
  if (target_idx < query_mem_desc.targetGroupbyIndicesSize()) {
    target_groupby_idx = query_mem_desc.getTargetGroupbyIndex(target_idx);
  }
  const auto column_offset = target_groupby_idx < 0
                                 ? query_mem_desc.getColOffInBytes(slot_idx)
                                 : target_groupby_idx *
                                       query_mem_desc.getEffectiveKeyWidth() *
                                       query_mem_desc.getEntryCount();
  const auto column_buffer = storage->getUnderlyingBuffer() + column_offset;
  return reinterpret_cast<const ENTRY_TYPE*>(column_buffer)[local_entry_idx];
}

// Interprets ptr1, ptr2 as the ptr and len pair used for variable length data.
TargetValue ResultSet::makeVarlenTargetValue(const int8_t* ptr1,
                                             const int8_t compact_sz1,
                                             const int8_t* ptr2,
                                             const int8_t compact_sz2,
                                             const TargetInfo& target_info,
                                             const size_t target_logical_idx,
                                             const bool translate_strings,
                                             const size_t entry_buff_idx) const {
  auto varlen_ptr = read_int_from_buff(ptr1, compact_sz1);
  if (separate_varlen_storage_valid_ && !target_info.is_agg) {
    if (varlen_ptr < 0) {
      CHECK_EQ(-1, varlen_ptr);
      if (target_info.sql_type.get_type() == kARRAY) {
        return ArrayTargetValue(boost::optional<std::vector<ScalarTargetValue>>{});
      }
      return NullableString(nullptr);
    }
    const auto storage_idx = getStorageIndex(entry_buff_idx);
    if (target_info.sql_type.is_string()) {
      CHECK(target_info.sql_type.get_compression() == kENCODING_NONE);
      CHECK_LT(storage_idx.first, serialized_varlen_buffer_.size());
      const auto& varlen_buffer_for_storage =
          serialized_varlen_buffer_[storage_idx.first];
      CHECK_LT(static_cast<size_t>(varlen_ptr), varlen_buffer_for_storage.size());
      return varlen_buffer_for_storage[varlen_ptr];
    } else if (target_info.sql_type.get_type() == kARRAY) {
      CHECK_LT(storage_idx.first, serialized_varlen_buffer_.size());
      const auto& varlen_buffer = serialized_varlen_buffer_[storage_idx.first];
      CHECK_LT(static_cast<size_t>(varlen_ptr), varlen_buffer.size());

      return build_array_target_value(
          target_info.sql_type,
          reinterpret_cast<const int8_t*>(varlen_buffer[varlen_ptr].data()),
          varlen_buffer[varlen_ptr].size(),
          translate_strings,
          row_set_mem_owner_);
    } else {
      CHECK(false);
    }
  }
  if (!lazy_fetch_info_.empty()) {
    CHECK_LT(target_logical_idx, lazy_fetch_info_.size());
    const auto& col_lazy_fetch = lazy_fetch_info_[target_logical_idx];
    if (col_lazy_fetch.is_lazily_fetched) {
      const auto storage_idx = getStorageIndex(entry_buff_idx);
      CHECK_LT(storage_idx.first, col_buffers_.size());
      auto& frag_col_buffers = getColumnFrag(
          storage_idx.first, target_logical_idx, col_lazy_fetch.local_col_id, varlen_ptr);
      bool is_end{false};
      auto col_buf = const_cast<int8_t*>(frag_col_buffers[col_lazy_fetch.local_col_id]);
      if (target_info.sql_type.is_string()) {
        if (FlatBufferManager::isFlatBuffer(col_buf)) {
          FlatBufferManager m{col_buf};
          std::string fetched_str;
          bool is_null{};
          auto status = m.getItem(varlen_ptr, fetched_str, is_null);
          if (is_null) {
            return NullableString(nullptr);
          }
          CHECK_EQ(status, FlatBufferManager::Status::Success);
          return fetched_str;
        }
        VarlenDatum vd;
        ChunkIter_get_nth(
            reinterpret_cast<ChunkIter*>(col_buf), varlen_ptr, false, &vd, &is_end);
        CHECK(!is_end);
        if (vd.is_null) {
          return NullableString(nullptr);
        }
        CHECK(vd.pointer);
        CHECK_GT(vd.length, 0u);
        std::string fetched_str(reinterpret_cast<char*>(vd.pointer), vd.length);
        return fetched_str;
      } else {
        CHECK(target_info.sql_type.is_array());
        ArrayDatum ad;
        if (FlatBufferManager::isFlatBuffer(col_buf)) {
          VarlenArray_get_nth(col_buf, varlen_ptr, &ad, &is_end);
        } else {
          ChunkIter_get_nth(
              reinterpret_cast<ChunkIter*>(col_buf), varlen_ptr, &ad, &is_end);
        }
        if (ad.is_null) {
          return ArrayTargetValue(boost::optional<std::vector<ScalarTargetValue>>{});
        }
        CHECK_GE(ad.length, 0u);
        if (ad.length > 0) {
          CHECK(ad.pointer);
        }
        return build_array_target_value(target_info.sql_type,
                                        ad.pointer,
                                        ad.length,
                                        translate_strings,
                                        row_set_mem_owner_);
      }
    }
  }
  if (varlen_ptr <= 0) {
    CHECK(varlen_ptr == 0 || varlen_ptr == -1);
    if (target_info.sql_type.is_array()) {
      return ArrayTargetValue(boost::optional<std::vector<ScalarTargetValue>>{});
    }
    return NullableString(nullptr);
  }
  auto length = read_int_from_buff(ptr2, compact_sz2);
  if (target_info.sql_type.is_array()) {
    const auto& elem_ti = target_info.sql_type.get_elem_type();
    length *= elem_ti.get_array_context_logical_size();
  }
  std::vector<int8_t> cpu_buffer;
#ifdef HAVE_CUDA
  if (length > 0 && varlen_ptr && device_type_ == ExecutorDeviceType::GPU) {
    const auto varlen_output_info = getVarlenOutputInfo(entry_buff_idx);
    if (varlen_output_info &&
        varlen_output_info->containsGpuAddress(varlen_ptr, length)) {
      varlen_ptr =
          reinterpret_cast<int64_t>(varlen_output_info->computeCpuOffset(varlen_ptr));
    } else {
      const auto cuda_allocator = getCudaAllocator();
      const auto cuda_mgr = cuda_allocator->getDataMgr()->getCudaMgr();
      CHECK(cuda_mgr);
      const auto device_ptr = static_cast<CUdeviceptr>(varlen_ptr);
      std::optional<int> device;
      const auto extent = cuda_mgr->findAllocationExtent(device_ptr);
      if (extent && extent->remaining_bytes) {
        device = extent->checkedDevice(length);
      } else {
        CUmemorytype memory_type;
        const auto pointer_attribute_status = cuPointerGetAttribute(
            &memory_type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, device_ptr);
        if (pointer_attribute_status == CUDA_SUCCESS &&
            memory_type == CU_MEMORYTYPE_DEVICE) {
          device = cuda_allocator->getDeviceId();
        }
      }
      if (device) {
        cpu_buffer.resize(length);
        cuda_mgr->copyDeviceToHost(&cpu_buffer[0],
                                   reinterpret_cast<int8_t*>(varlen_ptr),
                                   length,
                                   *device,
                                   kSkipMemoryActivityLog);
        varlen_ptr = reinterpret_cast<int64_t>(&cpu_buffer[0]);
      }
    }
  }
#endif
  if (target_info.sql_type.is_array()) {
    return build_array_target_value(target_info.sql_type,
                                    reinterpret_cast<const int8_t*>(varlen_ptr),
                                    length,
                                    translate_strings,
                                    row_set_mem_owner_);
  }
  return std::string(reinterpret_cast<char*>(varlen_ptr), length);
}

bool ResultSet::isGeoColOnGpu(const size_t col_idx) const {
  // This should match the logic in makeGeoTargetValue which ultimately calls
  // fetch_data_from_gpu when the geo column is on the device.
  // TODO(croot): somehow find a way to refactor this and makeGeoTargetValue to use a
  // utility function that handles this logic in one place
  CHECK_LT(col_idx, targets_.size());
  if (!IS_GEO(targets_[col_idx].sql_type.get_type())) {
    throw std::runtime_error("Column target at index " + std::to_string(col_idx) +
                             " is not a geo column. It is of type " +
                             targets_[col_idx].sql_type.get_type_name() + ".");
  }

  const auto& target_info = targets_[col_idx];
  if (separate_varlen_storage_valid_ && !target_info.is_agg) {
    return false;
  }

  if (!lazy_fetch_info_.empty()) {
    CHECK_LT(col_idx, lazy_fetch_info_.size());
    if (lazy_fetch_info_[col_idx].is_lazily_fetched) {
      return false;
    }
  }

  return device_type_ == ExecutorDeviceType::GPU;
}

// G2-C: decode a packed GeoArrow column (the CUGEO_PACKED_OUTPUT blob) into
// the same TargetValue shapes the flatbuffer path produces. Packed coords
// are always float64/decompressed. Rings in packed columns are XY-closed
// (the marshal appends the closing vertex) while flatbuffer items are open,
// so a polygon ring whose first vertex repeats at the end loses it here.
// Rows with validity=0 read as NULL, matching the flatbuffer item's is_null
// flag (heavydb already collapses EMPTY to NULL at this layer).
template <size_t NDIM,
          typename GeospatialGeoType,
          typename GeoTypeTargetValue,
          typename GeoTypeTargetValuePtr>
TargetValue PackedGeoArrowToTargetValue(
    const int8_t* buf,
    const int64_t index,
    const ResultSet::GeoReturnType return_type) {
  const auto col = cugeo_tf_detail::geoarrow_adopt(buf);
  const bool is_null = !col.is_valid(index);
  std::vector<double> coords;
  std::vector<int32_t> sizes[2];
  if (!is_null) {
    const double* cdata = col.coords_data();
    const auto* leaf_offs = col.offsets_data(0);
    const bool rings_closed = col.family == cugeo_tf_detail::GeoArrowFamily::Polygon ||
                              col.family == cugeo_tf_detail::GeoArrowFamily::MultiPolygon;
    const auto append_leaf = [&](const int32_t leaf) {
      const int32_t v_lo = leaf_offs[leaf];
      const int32_t v_hi = leaf_offs[leaf + 1];
      const size_t npts = static_cast<size_t>(v_hi - v_lo);
      const bool closed = rings_closed && npts > 1 &&
                          cdata[2 * v_lo] == cdata[2 * v_hi - 2] &&
                          cdata[2 * v_lo + 1] == cdata[2 * v_hi - 1];
      const size_t kept = closed ? npts - 1 : npts;
      coords.insert(coords.end(), cdata + 2 * v_lo, cdata + 2 * v_lo + 2 * kept);
      return kept;
    };
    if constexpr (NDIM == 1) {
      if (col.depth == 0) {
        // points occupy a fixed slot per row
        coords.assign(cdata + 2 * index, cdata + 2 * index + 2);
      } else {
        const int32_t lo = leaf_offs[index];
        const int32_t hi = leaf_offs[index + 1];
        coords.assign(cdata + 2 * lo, cdata + 2 * hi);
      }
    } else if constexpr (NDIM == 2) {
      const auto* top_offs = col.offsets_data(col.depth - 1);
      for (int32_t e = top_offs[index]; e < top_offs[index + 1]; ++e) {
        sizes[0].push_back(static_cast<int32_t>(append_leaf(e)));
      }
    } else if constexpr (NDIM == 3) {
      const auto* top_offs = col.offsets_data(2);
      const auto* mid_offs = col.offsets_data(1);
      for (int32_t p = top_offs[index]; p < top_offs[index + 1]; ++p) {
        sizes[1].push_back(mid_offs[p + 1] - mid_offs[p]);
        for (int32_t r = mid_offs[p]; r < mid_offs[p + 1]; ++r) {
          sizes[0].push_back(static_cast<int32_t>(append_leaf(r)));
        }
      }
    } else {
      UNREACHABLE();
    }
  }
  switch (return_type) {
    case ResultSet::GeoReturnType::WktString: {
      if (is_null) {
        return NullableString(nullptr);
      }
      if constexpr (NDIM == 1) {
        GeospatialGeoType obj(coords);
        return NullableString(obj.getWktString());
      } else if constexpr (NDIM == 2) {
        GeospatialGeoType obj(coords, sizes[0]);
        return NullableString(obj.getWktString());
      } else {
        GeospatialGeoType obj(coords, sizes[0], sizes[1]);
        return NullableString(obj.getWktString());
      }
    }
    case ResultSet::GeoReturnType::GeoTargetValue: {
      if (is_null) {
        return GeoTargetValue();
      }
      if constexpr (NDIM == 1) {
        return GeoTargetValue(GeoTypeTargetValue(coords));
      } else if constexpr (NDIM == 2) {
        return GeoTargetValue(GeoTypeTargetValue(coords, sizes[0]));
      } else {
        return GeoTargetValue(GeoTypeTargetValue(coords, sizes[0], sizes[1]));
      }
    }
    case ResultSet::GeoReturnType::GeoTargetValuePtr:
    case ResultSet::GeoReturnType::GeoTargetValueGpuPtr: {
      if (is_null) {
        return GeoTypeTargetValuePtr();
      }
      // VarlenDatum borrows its pointer — materialize owned copies.
      const auto make_owned = [](const void* data, const size_t bytes) {
        auto* copy = new int8_t[bytes];
        std::memcpy(copy, data, bytes);
        return std::shared_ptr<VarlenDatum>(
            new VarlenDatum(bytes, copy, false),
            [](VarlenDatum* p) {
              delete[] p->pointer;
              delete p;
            });
      };
      auto coords_vd =
          make_owned(coords.data(), coords.size() * sizeof(double));
      if constexpr (NDIM == 1) {
        return GeoTypeTargetValuePtr({std::move(coords_vd)});
      } else if constexpr (NDIM == 2) {
        auto rings_vd =
            make_owned(sizes[0].data(), sizes[0].size() * sizeof(int32_t));
        return GeoTypeTargetValuePtr({std::move(coords_vd), std::move(rings_vd)});
      } else {
        auto poly_rings_vd =
            make_owned(sizes[1].data(), sizes[1].size() * sizeof(int32_t));
        auto rings_vd =
            make_owned(sizes[0].data(), sizes[0].size() * sizeof(int32_t));
        return GeoTypeTargetValuePtr(
            {std::move(coords_vd), std::move(rings_vd), std::move(poly_rings_vd)});
      }
    }
    default:
      UNREACHABLE();
  }
  return NullableString(nullptr);
}

template <size_t NDIM,
          typename GeospatialGeoType,
          typename GeoTypeTargetValue,
          typename GeoTypeTargetValuePtr>
TargetValue NestedArrayToGeoTargetValue(const int8_t* buf,
                                        const int64_t index,
                                        const SQLTypeInfo& ti,
                                        const ResultSet::GeoReturnType return_type) {
  // G2-C: packed GeoArrow intermediates decode through their columnar
  // sections instead of flatbuffer items.
  if (cugeo_tf_detail::geoarrow_is_packed(buf)) {
    return PackedGeoArrowToTargetValue<NDIM,
                                       GeospatialGeoType,
                                       GeoTypeTargetValue,
                                       GeoTypeTargetValuePtr>(
        buf, index, return_type);
  }
  FlatBufferManager m{const_cast<int8_t*>(buf)};
  const SQLTypeInfoLite* ti_lite =
      reinterpret_cast<const SQLTypeInfoLite*>(m.get_user_data_buffer());
  if (ti_lite->is_geoint()) {
    CHECK_EQ(ti.get_compression(), kENCODING_GEOINT);
  } else {
    CHECK_EQ(ti.get_compression(), kENCODING_NONE);
  }
  FlatBufferManager::NestedArrayItem<NDIM> item;
  auto status = m.getItem(index, item);
  CHECK_EQ(status, FlatBufferManager::Status::Success);
  if (!item.is_null) {
    // to ensure we can access item.sizes_buffers[...] and item.sizes_lengths[...]
    CHECK_EQ(item.nof_sizes, NDIM - 1);
  }
  switch (return_type) {
    case ResultSet::GeoReturnType::WktString: {
      if (item.is_null) {
        return NullableString(nullptr);
      }
      std::vector<double> coords;
      if (ti_lite->is_geoint()) {
        coords = *decompress_coords<double, SQLTypeInfo>(
            ti, item.values, 2 * item.nof_values * sizeof(int32_t));
      } else {
        const double* values_buf = reinterpret_cast<const double*>(item.values);
        coords.insert(coords.end(), values_buf, values_buf + 2 * item.nof_values);
      }
      if constexpr (NDIM == 1) {
        GeospatialGeoType obj(coords);
        return NullableString(obj.getWktString());
      } else if constexpr (NDIM == 2) {
        std::vector<int32_t> rings;
        rings.insert(rings.end(),
                     item.sizes_buffers[0],
                     item.sizes_buffers[0] + item.sizes_lengths[0]);
        GeospatialGeoType obj(coords, rings);
        return NullableString(obj.getWktString());
      } else if constexpr (NDIM == 3) {
        std::vector<int32_t> rings;
        std::vector<int32_t> poly_rings;
        poly_rings.insert(poly_rings.end(),
                          item.sizes_buffers[0],
                          item.sizes_buffers[0] + item.sizes_lengths[0]);
        rings.insert(rings.end(),
                     item.sizes_buffers[1],
                     item.sizes_buffers[1] + item.sizes_lengths[1]);
        GeospatialGeoType obj(coords, rings, poly_rings);
        return NullableString(obj.getWktString());
      } else {
        UNREACHABLE();
      }
    } break;
    case ResultSet::GeoReturnType::GeoTargetValue: {
      if (item.is_null) {
        return GeoTargetValue();
      }
      std::vector<double> coords;
      if (ti_lite->is_geoint()) {
        coords = *decompress_coords<double, SQLTypeInfo>(
            ti, item.values, 2 * item.nof_values * sizeof(int32_t));
      } else {
        const double* values_buf = reinterpret_cast<const double*>(item.values);
        coords.insert(coords.end(), values_buf, values_buf + 2 * item.nof_values);
      }
      if constexpr (NDIM == 1) {
        return GeoTargetValue(GeoTypeTargetValue(coords));
      } else if constexpr (NDIM == 2) {
        std::vector<int32_t> rings;
        rings.insert(rings.end(),
                     item.sizes_buffers[0],
                     item.sizes_buffers[0] + item.sizes_lengths[0]);
        return GeoTargetValue(GeoTypeTargetValue(coords, rings));
      } else if constexpr (NDIM == 3) {
        std::vector<int32_t> rings;
        std::vector<int32_t> poly_rings;
        poly_rings.insert(poly_rings.end(),
                          item.sizes_buffers[0],
                          item.sizes_buffers[0] + item.sizes_lengths[0]);
        rings.insert(rings.end(),
                     item.sizes_buffers[1],
                     item.sizes_buffers[1] + item.sizes_lengths[1]);
        return GeoTargetValue(GeoTypeTargetValue(coords, rings, poly_rings));
      } else {
        UNREACHABLE();
      }
    } break;
    case ResultSet::GeoReturnType::GeoTargetValuePtr:
    case ResultSet::GeoReturnType::GeoTargetValueGpuPtr: {
      if (item.is_null) {
        return GeoTypeTargetValuePtr();
      }
      auto coords = std::make_shared<VarlenDatum>(
          item.nof_values * m.getValueSize(), item.values, false);

      if constexpr (NDIM == 1) {
        return GeoTypeTargetValuePtr({std::move(coords)});
      } else if constexpr (NDIM == 2) {
        auto rings = std::make_shared<VarlenDatum>(
            item.sizes_lengths[0] * sizeof(int32_t),
            reinterpret_cast<int8_t*>(item.sizes_buffers[0]),
            false);
        return GeoTypeTargetValuePtr({std::move(coords), std::move(rings)});
      } else if constexpr (NDIM == 3) {
        auto poly_rings = std::make_shared<VarlenDatum>(
            item.sizes_lengths[0] * sizeof(int32_t),
            reinterpret_cast<int8_t*>(item.sizes_buffers[0]),
            false);
        auto rings = std::make_shared<VarlenDatum>(
            item.sizes_lengths[1] * sizeof(int32_t),
            reinterpret_cast<int8_t*>(item.sizes_buffers[1]),
            false);
        return GeoTypeTargetValuePtr(
            {std::move(coords), std::move(rings), std::move(poly_rings)});
      } else {
        UNREACHABLE();
      }
    } break;
    default:
      UNREACHABLE();
  }
  return NullableString(nullptr);
}

// Reads a geo value from a series of ptrs to var len types
// In Columnar format, geo_target_ptr is the geo column ptr (a pointer to the beginning
// of that specific geo column) and should be appropriately adjusted with the
// entry_buff_idx
TargetValue ResultSet::makeGeoTargetValue(const int8_t* geo_target_ptr,
                                          const size_t slot_idx,
                                          const TargetInfo& target_info,
                                          const size_t target_logical_idx,
                                          const size_t entry_buff_idx) const {
  CHECK(target_info.sql_type.is_geometry());

  auto getNextTargetBufferRowWise = [&](const size_t slot_idx, const size_t range) {
    return geo_target_ptr + query_mem_desc_.getPaddedColWidthForRange(slot_idx, range);
  };

  auto getNextTargetBufferColWise = [&](const size_t slot_idx, const size_t range) {
    const auto storage_info = findStorage(entry_buff_idx);
    auto crt_geo_col_ptr = geo_target_ptr;
    for (size_t i = slot_idx; i < slot_idx + range; i++) {
      crt_geo_col_ptr = advance_to_next_columnar_target_buff(
          crt_geo_col_ptr, storage_info.storage_ptr->query_mem_desc_, i);
    }
    // adjusting the column pointer to represent a pointer to the geo target value
    return crt_geo_col_ptr +
           storage_info.fixedup_entry_idx *
               storage_info.storage_ptr->query_mem_desc_.getPaddedSlotWidthBytes(
                   slot_idx + range);
  };

  auto getNextTargetBuffer = [&](const size_t slot_idx, const size_t range) {
    return query_mem_desc_.didOutputColumnar()
               ? getNextTargetBufferColWise(slot_idx, range)
               : getNextTargetBufferRowWise(slot_idx, range);
  };

  auto getCoordsDataPtr = [&](const int8_t* geo_target_ptr) {
    return read_int_from_buff(getNextTargetBuffer(slot_idx, 0),
                              query_mem_desc_.getPaddedSlotWidthBytes(slot_idx));
  };

  auto getCoordsLength = [&](const int8_t* geo_target_ptr) {
    return read_int_from_buff(getNextTargetBuffer(slot_idx, 1),
                              query_mem_desc_.getPaddedSlotWidthBytes(slot_idx + 1));
  };

  auto getRingSizesPtr = [&](const int8_t* geo_target_ptr) {
    return read_int_from_buff(getNextTargetBuffer(slot_idx, 2),
                              query_mem_desc_.getPaddedSlotWidthBytes(slot_idx + 2));
  };

  auto getRingSizesLength = [&](const int8_t* geo_target_ptr) {
    return read_int_from_buff(getNextTargetBuffer(slot_idx, 3),
                              query_mem_desc_.getPaddedSlotWidthBytes(slot_idx + 3));
  };

  auto getPolyRingsPtr = [&](const int8_t* geo_target_ptr) {
    return read_int_from_buff(getNextTargetBuffer(slot_idx, 4),
                              query_mem_desc_.getPaddedSlotWidthBytes(slot_idx + 4));
  };

  auto getPolyRingsLength = [&](const int8_t* geo_target_ptr) {
    return read_int_from_buff(getNextTargetBuffer(slot_idx, 5),
                              query_mem_desc_.getPaddedSlotWidthBytes(slot_idx + 5));
  };

  auto getFragColBuffers = [&](const int local_col_id,
                               int64_t& global_idx) -> decltype(auto) {
    const auto storage_idx = getStorageIndex(entry_buff_idx);
    CHECK_LT(storage_idx.first, col_buffers_.size());
    return getColumnFrag(storage_idx.first, target_logical_idx, local_col_id, global_idx);
  };

  const bool is_gpu_fetch = device_type_ == ExecutorDeviceType::GPU;

  auto getSeparateVarlenStorage = [&]() -> decltype(auto) {
    const auto storage_idx = getStorageIndex(entry_buff_idx);
    CHECK_LT(storage_idx.first, serialized_varlen_buffer_.size());
    const auto& varlen_buffer = serialized_varlen_buffer_[storage_idx.first];
    return varlen_buffer;
  };

  if (separate_varlen_storage_valid_ && getCoordsDataPtr(geo_target_ptr) < 0) {
    CHECK_EQ(-1, getCoordsDataPtr(geo_target_ptr));
    return NullableString(nullptr);
  }

  const ColumnLazyFetchInfo* col_lazy_fetch = nullptr;
  if (!lazy_fetch_info_.empty()) {
    CHECK_LT(target_logical_idx, lazy_fetch_info_.size());
    col_lazy_fetch = &lazy_fetch_info_[target_logical_idx];
  }

  switch (target_info.sql_type.get_type()) {
    case kPOINT: {
      if (query_mem_desc_.slotIsVarlenOutput(slot_idx)) {
        auto varlen_output_info = getVarlenOutputInfo(entry_buff_idx);
        CHECK(varlen_output_info);
        auto geo_data_ptr = read_int_from_buff(
            geo_target_ptr, query_mem_desc_.getPaddedSlotWidthBytes(slot_idx));
        auto cpu_data_ptr =
            reinterpret_cast<int64_t>(varlen_output_info->computeCpuOffset(geo_data_ptr));
        return GeoTargetValueBuilder<kPOINT, GeoQueryOutputFetchHandler>::build(
            target_info.sql_type,
            geo_return_type_,
            /*device_allocator=*/device_type_ == ExecutorDeviceType::GPU
                ? getCudaAllocator()
                : nullptr,
            /*is_gpu_fetch=*/false,
            cpu_data_ptr,
            target_info.sql_type.get_compression() == kENCODING_GEOINT ? 8 : 16);
      } else if (separate_varlen_storage_valid_ && !target_info.is_agg) {
        const auto& varlen_buffer = getSeparateVarlenStorage();
        CHECK_LT(static_cast<size_t>(getCoordsDataPtr(geo_target_ptr)),
                 varlen_buffer.size());

        return GeoTargetValueBuilder<kPOINT, GeoQueryOutputFetchHandler>::build(
            target_info.sql_type,
            geo_return_type_,
            /*device_allocator=*/device_type_ == ExecutorDeviceType::GPU
                ? getCudaAllocator()
                : nullptr,
            /*is_gpu_fetch=*/false,
            reinterpret_cast<int64_t>(
                varlen_buffer[getCoordsDataPtr(geo_target_ptr)].data()),
            static_cast<int64_t>(varlen_buffer[getCoordsDataPtr(geo_target_ptr)].size()));
      } else if (col_lazy_fetch && col_lazy_fetch->is_lazily_fetched) {
        auto coords_idx = getCoordsDataPtr(geo_target_ptr);
        const auto& frag_col_buffers =
            getFragColBuffers(col_lazy_fetch->local_col_id, coords_idx);
        return GeoTargetValueBuilder<kPOINT, GeoLazyFetchHandler>::build(
            target_info.sql_type,
            geo_return_type_,
            frag_col_buffers[col_lazy_fetch->local_col_id],
            coords_idx);
      } else {
        return GeoTargetValueBuilder<kPOINT, GeoQueryOutputFetchHandler>::build(
            target_info.sql_type,
            geo_return_type_,
            /*device_allocator=*/device_type_ == ExecutorDeviceType::GPU
                ? getCudaAllocator()
                : nullptr,
            is_gpu_fetch,
            getCoordsDataPtr(geo_target_ptr),
            getCoordsLength(geo_target_ptr));
      }
      break;
    }
    case kMULTIPOINT: {
      if (separate_varlen_storage_valid_ && !target_info.is_agg) {
        const auto& varlen_buffer = getSeparateVarlenStorage();
        CHECK_LT(static_cast<size_t>(getCoordsDataPtr(geo_target_ptr)),
                 varlen_buffer.size());

        return GeoTargetValueBuilder<kMULTIPOINT, GeoQueryOutputFetchHandler>::build(
            target_info.sql_type,
            geo_return_type_,
            /*device_allocator=*/device_type_ == ExecutorDeviceType::GPU
                ? getCudaAllocator()
                : nullptr,
            /*is_gpu_fetch=*/false,
            reinterpret_cast<int64_t>(
                varlen_buffer[getCoordsDataPtr(geo_target_ptr)].data()),
            static_cast<int64_t>(varlen_buffer[getCoordsDataPtr(geo_target_ptr)].size()));
      } else if (col_lazy_fetch && col_lazy_fetch->is_lazily_fetched) {
        auto coords_idx = getCoordsDataPtr(geo_target_ptr);
        const auto& frag_col_buffers =
            getFragColBuffers(col_lazy_fetch->local_col_id, coords_idx);

        auto ptr = frag_col_buffers[col_lazy_fetch->local_col_id];
        if (FlatBufferManager::isFlatBuffer(ptr) ||
            cugeo_tf_detail::geoarrow_is_packed(ptr)) {
          return NestedArrayToGeoTargetValue<1,
                                             Geospatial::GeoMultiPoint,
                                             GeoMultiPointTargetValue,
                                             GeoMultiPointTargetValuePtr>(
              ptr, coords_idx, target_info.sql_type, geo_return_type_);
        }
        return GeoTargetValueBuilder<kMULTIPOINT, GeoLazyFetchHandler>::build(
            target_info.sql_type,
            geo_return_type_,
            frag_col_buffers[col_lazy_fetch->local_col_id],
            coords_idx);
      } else {
        return GeoTargetValueBuilder<kMULTIPOINT, GeoQueryOutputFetchHandler>::build(
            target_info.sql_type,
            geo_return_type_,
            /*device_allocator=*/device_type_ == ExecutorDeviceType::GPU
                ? getCudaAllocator()
                : nullptr,
            is_gpu_fetch,
            getCoordsDataPtr(geo_target_ptr),
            getCoordsLength(geo_target_ptr));
      }
      break;
    }
    case kLINESTRING: {
      if (separate_varlen_storage_valid_ && !target_info.is_agg) {
        const auto& varlen_buffer = getSeparateVarlenStorage();
        CHECK_LT(static_cast<size_t>(getCoordsDataPtr(geo_target_ptr)),
                 varlen_buffer.size());

        return GeoTargetValueBuilder<kLINESTRING, GeoQueryOutputFetchHandler>::build(
            target_info.sql_type,
            geo_return_type_,
            /*device_allocator=*/device_type_ == ExecutorDeviceType::GPU
                ? getCudaAllocator()
                : nullptr,
            /*is_gpu_fetch=*/false,
            reinterpret_cast<int64_t>(
                varlen_buffer[getCoordsDataPtr(geo_target_ptr)].data()),
            static_cast<int64_t>(varlen_buffer[getCoordsDataPtr(geo_target_ptr)].size()));
      } else if (col_lazy_fetch && col_lazy_fetch->is_lazily_fetched) {
        auto coords_idx = getCoordsDataPtr(geo_target_ptr);
        const auto& frag_col_buffers =
            getFragColBuffers(col_lazy_fetch->local_col_id, coords_idx);

        auto ptr = frag_col_buffers[col_lazy_fetch->local_col_id];
        if (FlatBufferManager::isFlatBuffer(ptr) ||
            cugeo_tf_detail::geoarrow_is_packed(ptr)) {
          return NestedArrayToGeoTargetValue<1,
                                             Geospatial::GeoLineString,
                                             GeoLineStringTargetValue,
                                             GeoLineStringTargetValuePtr>(
              ptr, coords_idx, target_info.sql_type, geo_return_type_);
        }
        return GeoTargetValueBuilder<kLINESTRING, GeoLazyFetchHandler>::build(
            target_info.sql_type,
            geo_return_type_,
            frag_col_buffers[col_lazy_fetch->local_col_id],
            coords_idx);
      } else {
        return GeoTargetValueBuilder<kLINESTRING, GeoQueryOutputFetchHandler>::build(
            target_info.sql_type,
            geo_return_type_,
            /*device_allocator=*/device_type_ == ExecutorDeviceType::GPU
                ? getCudaAllocator()
                : nullptr,
            is_gpu_fetch,
            getCoordsDataPtr(geo_target_ptr),
            getCoordsLength(geo_target_ptr));
      }
      break;
    }
    case kMULTILINESTRING: {
      if (separate_varlen_storage_valid_ && !target_info.is_agg) {
        const auto& varlen_buffer = getSeparateVarlenStorage();
        CHECK_LT(static_cast<size_t>(getCoordsDataPtr(geo_target_ptr) + 1),
                 varlen_buffer.size());

        return GeoTargetValueBuilder<kMULTILINESTRING, GeoQueryOutputFetchHandler>::build(
            target_info.sql_type,
            geo_return_type_,
            /*device_allocator=*/device_type_ == ExecutorDeviceType::GPU
                ? getCudaAllocator()
                : nullptr,
            /*is_gpu_fetch=*/false,
            reinterpret_cast<int64_t>(
                varlen_buffer[getCoordsDataPtr(geo_target_ptr)].data()),
            static_cast<int64_t>(varlen_buffer[getCoordsDataPtr(geo_target_ptr)].size()),
            reinterpret_cast<int64_t>(
                varlen_buffer[getCoordsDataPtr(geo_target_ptr) + 1].data()),
            static_cast<int64_t>(
                varlen_buffer[getCoordsDataPtr(geo_target_ptr) + 1].size()));
      } else if (col_lazy_fetch && col_lazy_fetch->is_lazily_fetched) {
        auto coords_idx = getCoordsDataPtr(geo_target_ptr);
        const auto& frag_col_buffers =
            getFragColBuffers(col_lazy_fetch->local_col_id, coords_idx);

        auto ptr = frag_col_buffers[col_lazy_fetch->local_col_id];
        if (FlatBufferManager::isFlatBuffer(ptr) ||
            cugeo_tf_detail::geoarrow_is_packed(ptr)) {
          return NestedArrayToGeoTargetValue<2,
                                             Geospatial::GeoMultiLineString,
                                             GeoMultiLineStringTargetValue,
                                             GeoMultiLineStringTargetValuePtr>(
              ptr, coords_idx, target_info.sql_type, geo_return_type_);
        }

        return GeoTargetValueBuilder<kMULTILINESTRING, GeoLazyFetchHandler>::build(
            target_info.sql_type,
            geo_return_type_,
            frag_col_buffers[col_lazy_fetch->local_col_id],
            coords_idx,
            frag_col_buffers[col_lazy_fetch->local_col_id + 1],
            coords_idx);
      } else {
        return GeoTargetValueBuilder<kMULTILINESTRING, GeoQueryOutputFetchHandler>::build(
            target_info.sql_type,
            geo_return_type_,
            /*device_allocator=*/device_type_ == ExecutorDeviceType::GPU
                ? getCudaAllocator()
                : nullptr,
            is_gpu_fetch,
            getCoordsDataPtr(geo_target_ptr),
            getCoordsLength(geo_target_ptr),
            getRingSizesPtr(geo_target_ptr),
            getRingSizesLength(geo_target_ptr) * 4);
      }
      break;
    }
    case kPOLYGON: {
      if (separate_varlen_storage_valid_ && !target_info.is_agg) {
        const auto& varlen_buffer = getSeparateVarlenStorage();
        CHECK_LT(static_cast<size_t>(getCoordsDataPtr(geo_target_ptr) + 1),
                 varlen_buffer.size());

        return GeoTargetValueBuilder<kPOLYGON, GeoQueryOutputFetchHandler>::build(
            target_info.sql_type,
            geo_return_type_,
            /*device_allocator=*/device_type_ == ExecutorDeviceType::GPU
                ? getCudaAllocator()
                : nullptr,
            /*is_gpu_fetch=*/false,
            reinterpret_cast<int64_t>(
                varlen_buffer[getCoordsDataPtr(geo_target_ptr)].data()),
            static_cast<int64_t>(varlen_buffer[getCoordsDataPtr(geo_target_ptr)].size()),
            reinterpret_cast<int64_t>(
                varlen_buffer[getCoordsDataPtr(geo_target_ptr) + 1].data()),
            static_cast<int64_t>(
                varlen_buffer[getCoordsDataPtr(geo_target_ptr) + 1].size()));
      } else if (col_lazy_fetch && col_lazy_fetch->is_lazily_fetched) {
        auto coords_idx = getCoordsDataPtr(geo_target_ptr);
        const auto& frag_col_buffers =
            getFragColBuffers(col_lazy_fetch->local_col_id, coords_idx);
        auto ptr = frag_col_buffers[col_lazy_fetch->local_col_id];
        if (FlatBufferManager::isFlatBuffer(ptr) ||
            cugeo_tf_detail::geoarrow_is_packed(ptr)) {
          return NestedArrayToGeoTargetValue<2,
                                             Geospatial::GeoPolygon,
                                             GeoPolyTargetValue,
                                             GeoPolyTargetValuePtr>(
              ptr, coords_idx, target_info.sql_type, geo_return_type_);
        }

        return GeoTargetValueBuilder<kPOLYGON, GeoLazyFetchHandler>::build(
            target_info.sql_type,
            geo_return_type_,
            frag_col_buffers[col_lazy_fetch->local_col_id],
            coords_idx,
            frag_col_buffers[col_lazy_fetch->local_col_id + 1],
            coords_idx);
      } else {
        return GeoTargetValueBuilder<kPOLYGON, GeoQueryOutputFetchHandler>::build(
            target_info.sql_type,
            geo_return_type_,
            /*device_allocator=*/device_type_ == ExecutorDeviceType::GPU
                ? getCudaAllocator()
                : nullptr,
            is_gpu_fetch,
            getCoordsDataPtr(geo_target_ptr),
            getCoordsLength(geo_target_ptr),
            getRingSizesPtr(geo_target_ptr),
            getRingSizesLength(geo_target_ptr) * 4);
      }
      break;
    }
    case kMULTIPOLYGON: {
      if (separate_varlen_storage_valid_ && !target_info.is_agg) {
        const auto& varlen_buffer = getSeparateVarlenStorage();
        CHECK_LT(static_cast<size_t>(getCoordsDataPtr(geo_target_ptr) + 2),
                 varlen_buffer.size());

        return GeoTargetValueBuilder<kMULTIPOLYGON, GeoQueryOutputFetchHandler>::build(
            target_info.sql_type,
            geo_return_type_,
            /*device_allocator=*/device_type_ == ExecutorDeviceType::GPU
                ? getCudaAllocator()
                : nullptr,
            /*is_gpu_fetch=*/false,
            reinterpret_cast<int64_t>(
                varlen_buffer[getCoordsDataPtr(geo_target_ptr)].data()),
            static_cast<int64_t>(varlen_buffer[getCoordsDataPtr(geo_target_ptr)].size()),
            reinterpret_cast<int64_t>(
                varlen_buffer[getCoordsDataPtr(geo_target_ptr) + 1].data()),
            static_cast<int64_t>(
                varlen_buffer[getCoordsDataPtr(geo_target_ptr) + 1].size()),
            reinterpret_cast<int64_t>(
                varlen_buffer[getCoordsDataPtr(geo_target_ptr) + 2].data()),
            static_cast<int64_t>(
                varlen_buffer[getCoordsDataPtr(geo_target_ptr) + 2].size()));
      } else if (col_lazy_fetch && col_lazy_fetch->is_lazily_fetched) {
        auto coords_idx = getCoordsDataPtr(geo_target_ptr);
        const auto& frag_col_buffers =
            getFragColBuffers(col_lazy_fetch->local_col_id, coords_idx);
        auto ptr = frag_col_buffers[col_lazy_fetch->local_col_id];
        if (FlatBufferManager::isFlatBuffer(ptr) ||
            cugeo_tf_detail::geoarrow_is_packed(ptr)) {
          return NestedArrayToGeoTargetValue<3,
                                             Geospatial::GeoMultiPolygon,
                                             GeoMultiPolyTargetValue,
                                             GeoMultiPolyTargetValuePtr>(
              ptr, coords_idx, target_info.sql_type, geo_return_type_);
        }

        return GeoTargetValueBuilder<kMULTIPOLYGON, GeoLazyFetchHandler>::build(
            target_info.sql_type,
            geo_return_type_,
            frag_col_buffers[col_lazy_fetch->local_col_id],
            coords_idx,
            frag_col_buffers[col_lazy_fetch->local_col_id + 1],
            coords_idx,
            frag_col_buffers[col_lazy_fetch->local_col_id + 2],
            coords_idx);
      } else {
        return GeoTargetValueBuilder<kMULTIPOLYGON, GeoQueryOutputFetchHandler>::build(
            target_info.sql_type,
            geo_return_type_,
            /*device_allocator=*/device_type_ == ExecutorDeviceType::GPU
                ? getCudaAllocator()
                : nullptr,
            is_gpu_fetch,
            getCoordsDataPtr(geo_target_ptr),
            getCoordsLength(geo_target_ptr),
            getRingSizesPtr(geo_target_ptr),
            getRingSizesLength(geo_target_ptr) * 4,
            getPolyRingsPtr(geo_target_ptr),
            getPolyRingsLength(geo_target_ptr) * 4);
      }
      break;
    }
    default:
      throw std::runtime_error("Unknown Geometry type encountered: " +
                               target_info.sql_type.get_type_name());
  }
  UNREACHABLE();
  return NullableString(nullptr);
}

std::string ResultSet::getString(SQLTypeInfo const& ti, int64_t const ival) const {
  const auto& dict_key = ti.getStringDictKey();
  StringDictionaryProxy* sdp;
  if (dict_key.dict_id) {
    constexpr bool with_generation = false;
    sdp = dict_key.db_id > 0
              ? row_set_mem_owner_->getOrAddStringDictProxy(dict_key, with_generation)
              : row_set_mem_owner_->getStringDictProxy(
                    dict_key);  // unit tests bypass the catalog
  } else {
    sdp = row_set_mem_owner_->getLiteralStringDictProxy();
  }
  return sdp->getString(ival);
}

ScalarTargetValue ResultSet::makeStringTargetValue(SQLTypeInfo const& chosen_type,
                                                   bool const translate_strings,
                                                   int64_t const ival) const {
  if (translate_strings) {
    const auto string_id = static_cast<int32_t>(ival);
    // TODO(alex): this isn't nice, fix it
    if (string_id == NULL_INT || string_id == StringDictionary::INVALID_STR_ID) {
      return NullableString(nullptr);
    }
    const auto& dict_key = chosen_type.getStringDictKey();
    StringDictionaryProxy* sdp;
    if (dict_key.dict_id) {
      constexpr bool with_generation = false;
      sdp = dict_key.db_id > 0
                ? row_set_mem_owner_->getOrAddStringDictProxy(dict_key, with_generation)
                : row_set_mem_owner_->getStringDictProxy(
                      dict_key);  // unit tests bypass the catalog
    } else {
      sdp = row_set_mem_owner_->getLiteralStringDictProxy();
    }
    if (!sdp->canDecodeStringId(string_id)) {
      if (string_id == inline_fixed_encoding_null_val(chosen_type)) {
        return NullableString(nullptr);
      }
      throw std::runtime_error("Cannot decode dictionary id " +
                               std::to_string(string_id));
    }
    return NullableString(sdp->getString(string_id));
  } else {
    return static_cast<int64_t>(static_cast<int32_t>(ival));
  }
}

// Reads an integer or a float from ptr based on the type and the byte width.
TargetValue ResultSet::makeTargetValue(const int8_t* ptr,
                                       const int8_t compact_sz,
                                       const QueryMemoryDescriptor& query_mem_desc,
                                       const TargetInfo& target_info,
                                       const size_t target_logical_idx,
                                       const bool translate_strings,
                                       const bool decimal_to_double,
                                       const size_t entry_buff_idx) const {
  auto actual_compact_sz = compact_sz;
  const auto& type_info = target_info.sql_type;
  if (type_info.get_type() == kFLOAT && !query_mem_desc.forceFourByteFloat()) {
    if (query_mem_desc.isLogicalSizedColumnsAllowed()) {
      actual_compact_sz = sizeof(float);
    } else {
      actual_compact_sz = sizeof(double);
    }
    if (target_info.is_agg &&
        (target_info.agg_kind == kAVG || target_info.agg_kind == kSUM ||
         target_info.agg_kind == kSUM_IF || target_info.agg_kind == kMIN ||
         target_info.agg_kind == kMAX || target_info.agg_kind == kSINGLE_VALUE)) {
      // The above listed aggregates use two floats in a single 8-byte slot. Set the
      // padded size to 4 bytes to properly read each value.
      actual_compact_sz = sizeof(float);
    }
  }
  if (get_compact_type(target_info).is_date_in_days()) {
    // Dates encoded in days are converted to 8 byte values on read.
    actual_compact_sz = sizeof(int64_t);
  }

  // String dictionary keys are read as 32-bit values regardless of encoding
  // For mode, extra bits are used for additional payload data.
  if (type_info.is_string() && type_info.get_compression() == kENCODING_DICT &&
      type_info.getStringDictKey().dict_id) {
    actual_compact_sz = target_info.agg_kind == kMODE ? sizeof(int64_t) : sizeof(int32_t);
  }

  auto ival = read_int_from_buff(ptr, actual_compact_sz);
  const auto& chosen_type = get_compact_type(target_info);
  if (!lazy_fetch_info_.empty()) {
    CHECK_LT(target_logical_idx, lazy_fetch_info_.size());
    const auto& col_lazy_fetch = lazy_fetch_info_[target_logical_idx];
    if (col_lazy_fetch.is_lazily_fetched) {
      CHECK_GE(ival, 0);
      const auto storage_idx = getStorageIndex(entry_buff_idx);
      CHECK_LT(storage_idx.first, col_buffers_.size());
      auto& frag_col_buffers = getColumnFrag(
          storage_idx.first, target_logical_idx, col_lazy_fetch.local_col_id, ival);
      CHECK_LT(size_t(col_lazy_fetch.local_col_id), frag_col_buffers.size());
      ival = result_set::lazy_decode(
          col_lazy_fetch, frag_col_buffers[col_lazy_fetch.local_col_id], ival);
      if (chosen_type.is_fp()) {
        const auto dval = *reinterpret_cast<const double*>(may_alias_ptr(&ival));
        if (chosen_type.get_type() == kFLOAT) {
          return ScalarTargetValue(static_cast<float>(dval));
        } else {
          return ScalarTargetValue(dval);
        }
      }
    }
  }
  if (target_info.agg_kind == kMODE) {
    if (!isNullIval(chosen_type, translate_strings, ival)) {
      if (AggMode const* const agg_mode = row_set_mem_owner_->getAggMode(ival)) {
        if (std::optional<int64_t> const mode = agg_mode->mode()) {
          return convertToScalarTargetValue(chosen_type, translate_strings, *mode);
        }
      }
    }
    return nullScalarTargetValue(chosen_type, translate_strings);
  }
  if (chosen_type.is_fp()) {
    if (target_info.agg_kind == kAPPROX_QUANTILE) {
      return *reinterpret_cast<double const*>(ptr) == NULL_DOUBLE
                 ? NULL_DOUBLE  // sql_validate / just_validate
                 : calculateQuantile(*reinterpret_cast<quantile::TDigest* const*>(ptr));
    }
    switch (actual_compact_sz) {
      case 8: {
        const auto dval = *reinterpret_cast<const double*>(ptr);
        return chosen_type.get_type() == kFLOAT
                   ? ScalarTargetValue(static_cast<const float>(dval))
                   : ScalarTargetValue(dval);
      }
      case 4: {
        CHECK_EQ(kFLOAT, chosen_type.get_type());
        return *reinterpret_cast<const float*>(ptr);
      }
      default:
        CHECK(false);
    }
  }
  if (chosen_type.is_integer() || chosen_type.is_boolean() || chosen_type.is_time() ||
      chosen_type.is_timeinterval()) {
    if (is_distinct_target(target_info)) {
      return TargetValue(count_distinct_set_size(
          ival, query_mem_desc_.getCountDistinctDescriptor(target_logical_idx)));
    }
    ival = normalize_encoded_null_value(chosen_type, ival);
    ival = normalize_translated_group_key_null(
        query_mem_desc, target_info, target_logical_idx, ival);
    // TODO(alex): remove int_resize_cast, make read_int_from_buff return the
    // right type instead
    if (inline_int_null_val(chosen_type) ==
        int_resize_cast(ival, chosen_type.get_logical_size())) {
      return inline_int_null_val(type_info);
    }
    return ival;
  }
  if (chosen_type.is_string() && chosen_type.get_compression() == kENCODING_DICT) {
    // Pipelined dictionary group keys have an explicit target-to-key mapping.
    // Never export their bucket address as a raw dictionary ID.
    if (!g_enable_result_reduction_pipeline || !chosen_type.get_notnull() ||
        (query_mem_desc.getQueryDescriptionType() ==
             QueryDescriptionType::GroupByPerfectHash &&
         query_mem_desc.targetGroupbyIndicesSize())) {
      ival = normalize_translated_group_key_null(
          query_mem_desc, target_info, target_logical_idx, ival);
    }
    if (translate_strings &&
        is_empty_dictionary_result(chosen_type, target_info, query_mem_desc, ival)) {
      return NullableString(std::string{});
    }
    return makeStringTargetValue(chosen_type, translate_strings, ival);
  }
  if (chosen_type.is_decimal()) {
    if (decimal_to_double) {
      if (target_info.is_agg &&
          (target_info.agg_kind == kAVG || target_info.agg_kind == kSUM ||
           target_info.agg_kind == kSUM_IF || target_info.agg_kind == kMIN ||
           target_info.agg_kind == kMAX) &&
          ival == inline_int_null_val(SQLTypeInfo(kBIGINT, false))) {
        return NULL_DOUBLE;
      }
      if (!chosen_type.get_notnull() &&
          ival ==
              inline_int_null_val(SQLTypeInfo(decimal_to_int_type(chosen_type), false))) {
        return NULL_DOUBLE;
      }
      return static_cast<double>(ival) / exp_to_scale(chosen_type.get_scale());
    }
    return ival;
  }
  CHECK(false);
  return TargetValue(int64_t(0));
}

TargetValue getTargetValueFromFlatBuffer(
    const int8_t* col_ptr,
    const TargetInfo& target_info,
    const size_t slot_idx,
    const size_t target_logical_idx,
    const size_t global_entry_idx,
    const size_t local_entry_idx,
    const bool translate_strings,
    const std::shared_ptr<RowSetMemoryOwner>& row_set_mem_owner_) {
  CHECK(FlatBufferManager::isFlatBuffer(col_ptr));
  FlatBufferManager m{const_cast<int8_t*>(col_ptr)};
  FlatBufferManager::Status status{};
  CHECK(m.isNestedArray());
  switch (target_info.sql_type.get_type()) {
    case kARRAY: {
      ArrayDatum ad;
      FlatBufferManager::NestedArrayItem<1> item;
      status = m.getItem(local_entry_idx, item);
      if (status == FlatBufferManager::Status::Success) {
        ad.length = item.nof_values * m.getValueSize();
        ad.pointer = item.values;
        ad.is_null = item.is_null;
      } else {
        ad.length = 0;
        ad.pointer = NULL;
        ad.is_null = true;
        CHECK_EQ(status, FlatBufferManager::Status::ItemUnspecifiedError);
      }
      if (ad.is_null) {
        return ArrayTargetValue(boost::optional<std::vector<ScalarTargetValue>>{});
      }
      CHECK_GE(ad.length, 0u);
      if (ad.length > 0) {
        CHECK(ad.pointer);
      }
      return build_array_target_value(target_info.sql_type,
                                      ad.pointer,
                                      ad.length,
                                      translate_strings,
                                      row_set_mem_owner_);
    } break;
    default:
      UNREACHABLE() << "ti=" << target_info.sql_type;
  }
  CHECK(false);
  return {};
}

// Gets the TargetValue stored at position local_entry_idx in the col1_ptr and col2_ptr
// column buffers. The second column is only used for AVG.
// the global_entry_idx is passed to makeTargetValue to be used for
// final lazy fetch (if there's any).
TargetValue ResultSet::getTargetValueFromBufferColwise(
    const int8_t* col_ptr,
    const int8_t* keys_ptr,
    const QueryMemoryDescriptor& query_mem_desc,
    const size_t local_entry_idx,
    const size_t global_entry_idx,
    const TargetInfo& target_info,
    const size_t target_logical_idx,
    const size_t slot_idx,
    const bool translate_strings,
    const bool decimal_to_double) const {
  CHECK(query_mem_desc.didOutputColumnar());
  const auto col1_ptr = col_ptr;
  if (target_info.sql_type.usesFlatBuffer()) {
    CHECK(FlatBufferManager::isFlatBuffer(col_ptr))
        << "target_info.sql_type=" << target_info.sql_type;
    return getTargetValueFromFlatBuffer(col_ptr,
                                        target_info,
                                        slot_idx,
                                        target_logical_idx,
                                        global_entry_idx,
                                        local_entry_idx,
                                        translate_strings,
                                        row_set_mem_owner_);
  }
  const auto compact_sz1 = query_mem_desc.getPaddedSlotWidthBytes(slot_idx);
  const auto next_col_ptr =
      advance_to_next_columnar_target_buff(col1_ptr, query_mem_desc, slot_idx);
  const auto col2_ptr = ((target_info.is_agg && target_info.agg_kind == kAVG) ||
                         is_real_str_or_array(target_info))
                            ? next_col_ptr
                            : nullptr;
  const auto compact_sz2 = ((target_info.is_agg && target_info.agg_kind == kAVG) ||
                            is_real_str_or_array(target_info))
                               ? query_mem_desc.getPaddedSlotWidthBytes(slot_idx + 1)
                               : 0;
  // TODO(Saman): add required logics for count distinct
  // geospatial target values:
  if (target_info.sql_type.is_geometry()) {
    return makeGeoTargetValue(
        col1_ptr, slot_idx, target_info, target_logical_idx, global_entry_idx);
  }

  const auto ptr1 = columnar_elem_ptr(local_entry_idx, col1_ptr, compact_sz1);
  if (target_info.agg_kind == kAVG || is_real_str_or_array(target_info)) {
    CHECK(col2_ptr);
    CHECK(compact_sz2);
    const auto ptr2 = columnar_elem_ptr(local_entry_idx, col2_ptr, compact_sz2);
    return target_info.agg_kind == kAVG
               ? make_avg_target_value(ptr1, compact_sz1, ptr2, compact_sz2, target_info)
               : makeVarlenTargetValue(ptr1,
                                       compact_sz1,
                                       ptr2,
                                       compact_sz2,
                                       target_info,
                                       target_logical_idx,
                                       translate_strings,
                                       global_entry_idx);
  }
  if (query_mem_desc.targetGroupbyIndicesSize() == 0 ||
      query_mem_desc.getTargetGroupbyIndex(target_logical_idx) < 0) {
    return makeTargetValue(ptr1,
                           compact_sz1,
                           query_mem_desc,
                           target_info,
                           target_logical_idx,
                           translate_strings,
                           decimal_to_double,
                           global_entry_idx);
  }
  const auto key_idx = query_mem_desc.getTargetGroupbyIndex(target_logical_idx);
  CHECK_GE(key_idx, 0);
  const auto group_key_width = query_mem_desc.groupColWidth(key_idx);
  auto key_col_ptr = columnar_group_key_ptr(keys_ptr, query_mem_desc, key_idx);
  return makeTargetValue(
      key_col_ptr + local_entry_idx * columnar_group_key_stride(query_mem_desc, key_idx),
      group_key_width,
      query_mem_desc,
      target_info,
      target_logical_idx,
      translate_strings,
      decimal_to_double,
      global_entry_idx);
}

// Gets the TargetValue stored in slot_idx (and slot_idx for AVG) of
// rowwise_target_ptr.
TargetValue ResultSet::getTargetValueFromBufferRowwise(
    int8_t* rowwise_target_ptr,
    int8_t* keys_ptr,
    const QueryMemoryDescriptor& query_mem_desc,
    const size_t entry_buff_idx,
    const TargetInfo& target_info,
    const size_t target_logical_idx,
    const size_t slot_idx,
    const bool translate_strings,
    const bool decimal_to_double,
    const bool fixup_count_distinct_pointers) const {
  // FlatBuffer can exists only in a columnar storage. If the
  // following check fails it means that storage specific attributes
  // of type info have leaked.
  CHECK(!target_info.sql_type.usesFlatBuffer());

  if (UNLIKELY(fixup_count_distinct_pointers)) {
    if (is_distinct_target(target_info)) {
      auto count_distinct_ptr_ptr = reinterpret_cast<int64_t*>(rowwise_target_ptr);
      const auto remote_ptr = *count_distinct_ptr_ptr;
      if (remote_ptr) {
        const auto ptr = storage_->mappedPtr(remote_ptr);
        if (ptr) {
          *count_distinct_ptr_ptr = ptr;
        } else {
          // need to create a zero filled buffer for this remote_ptr
          const auto& count_distinct_desc =
              query_mem_desc_.count_distinct_descriptors_[target_logical_idx];
          const auto bitmap_byte_sz = count_distinct_desc.sub_bitmap_count == 1
                                          ? count_distinct_desc.bitmapSizeBytes()
                                          : count_distinct_desc.bitmapPaddedSizeBytes();
          constexpr size_t thread_idx{0};
          auto count_distinct_buffer =
              row_set_mem_owner_->slowAllocateCountDistinctBuffer(bitmap_byte_sz,
                                                                  thread_idx);
          *count_distinct_ptr_ptr = reinterpret_cast<int64_t>(count_distinct_buffer);
        }
      }
    }
    return int64_t(0);
  }
  if (target_info.sql_type.is_geometry()) {
    return makeGeoTargetValue(
        rowwise_target_ptr, slot_idx, target_info, target_logical_idx, entry_buff_idx);
  }

  auto ptr1 = rowwise_target_ptr;
  int8_t compact_sz1 = query_mem_desc.getPaddedSlotWidthBytes(slot_idx);
  if (target_info.is_agg) {
    compact_sz1 = static_cast<int8_t>(
        target_value_read_width(query_mem_desc, target_info, slot_idx));
  }
  if (query_mem_desc.isSingleColumnGroupByWithPerfectHash() &&
      !query_mem_desc.hasKeylessHash() && !target_info.is_agg) {
    // Single column perfect hash group by can utilize one slot for both the key and the
    // target value if both values fit in 8 bytes. Use the target value actual size for
    // this case. If they don't, the target value should be 8 bytes, so we can still use
    // the actual size rather than the compact size.
    compact_sz1 = query_mem_desc.getLogicalSlotWidthBytes(slot_idx);
  }

  // logic for deciding width of column
  if (target_info.agg_kind == kAVG || is_real_str_or_array(target_info)) {
    const auto ptr2 =
        rowwise_target_ptr + query_mem_desc.getPaddedSlotWidthBytes(slot_idx);
    int8_t compact_sz2 = 0;
    // Skip reading the second slot if we have a none encoded string and are using
    // the none encoded strings buffer attached to ResultSetStorage
    if (!(separate_varlen_storage_valid_ &&
          (target_info.sql_type.is_array() ||
           (target_info.sql_type.is_string() &&
            target_info.sql_type.get_compression() == kENCODING_NONE)))) {
      compact_sz2 = query_mem_desc.getPaddedSlotWidthBytes(slot_idx + 1);
    }
    if (separate_varlen_storage_valid_ && target_info.is_agg) {
      compact_sz2 = 8;  // TODO(adb): is there a better way to do this?
    }
    CHECK(ptr2);
    return target_info.agg_kind == kAVG
               ? make_avg_target_value(ptr1, compact_sz1, ptr2, compact_sz2, target_info)
               : makeVarlenTargetValue(ptr1,
                                       compact_sz1,
                                       ptr2,
                                       compact_sz2,
                                       target_info,
                                       target_logical_idx,
                                       translate_strings,
                                       entry_buff_idx);
  }
  if (query_mem_desc.targetGroupbyIndicesSize() == 0 ||
      query_mem_desc.getTargetGroupbyIndex(target_logical_idx) < 0) {
    return makeTargetValue(ptr1,
                           compact_sz1,
                           query_mem_desc,
                           target_info,
                           target_logical_idx,
                           translate_strings,
                           decimal_to_double,
                           entry_buff_idx);
  }
  const auto key_width = query_mem_desc.getEffectiveKeyWidth();
  ptr1 = keys_ptr + query_mem_desc.getTargetGroupbyIndex(target_logical_idx) * key_width;
  return makeTargetValue(ptr1,
                         key_width,
                         query_mem_desc,
                         target_info,
                         target_logical_idx,
                         translate_strings,
                         decimal_to_double,
                         entry_buff_idx);
}

// Returns true iff the entry at position entry_idx in buff contains a valid row.
void ResultSetStorage::initializeKeylessMarker() {
  if (!query_mem_desc_.hasKeylessHash() || query_mem_desc_.getQueryDescriptionType() !=
                                               QueryDescriptionType::GroupByPerfectHash) {
    return;
  }
  const auto slot = query_mem_desc_.getTargetIdxForKey();
  const auto init_idx = target_init_val_index_for_slot(query_mem_desc_, slot);
  if (!init_idx || *init_idx >= target_init_vals_.size()) {
    // Some descriptors have no readable result slots. Diagnose this on use.
    keyless_marker_ = {};
    return;
  }
  const auto width = keyless_marker_read_width(query_mem_desc_, targets_, slot);
  size_t offset = 0;
  size_t stride;
  if (query_mem_desc_.didOutputColumnar()) {
    for (int i = 0; i < slot; ++i) {
      offset += query_mem_desc_.getPaddedSlotBufferSize(i);
    }
    stride = query_mem_desc_.getPaddedSlotWidthBytes(slot);
  } else {
    offset = result_set::get_byteoff_of_slot(slot, query_mem_desc_);
    stride = get_row_bytes(query_mem_desc_);
  }
  keyless_marker_ = {offset,
                     stride,
                     width,
                     init_value_for_read_width(target_init_vals_[*init_idx], width)};
}

bool ResultSetStorage::isEmptyKeylessEntry(const size_t entry_idx,
                                           const int8_t* buff) const {
  CHECK(keyless_marker_.width);
  return read_int_from_buff(
             buff + keyless_marker_.offset + entry_idx * keyless_marker_.stride,
             keyless_marker_.width) == keyless_marker_.init_val;
}

bool ResultSetStorage::isEmptyEntry(const size_t entry_idx, const int8_t* buff) const {
  if (QueryDescriptionType::NonGroupedAggregate ==
      query_mem_desc_.getQueryDescriptionType()) {
    return false;
  }
  if (query_mem_desc_.didOutputColumnar()) {
    return isEmptyEntryColumnar(entry_idx, buff);
  }
  if (query_mem_desc_.hasKeylessHash()) {
    return isEmptyKeylessEntry(entry_idx, buff);
  } else {
    const auto keys_ptr = row_ptr_rowwise(buff, query_mem_desc_, entry_idx);
    switch (query_mem_desc_.getEffectiveKeyWidth()) {
      case 4:
        CHECK(QueryDescriptionType::GroupByPerfectHash !=
              query_mem_desc_.getQueryDescriptionType());
        return *reinterpret_cast<const int32_t*>(keys_ptr) == EMPTY_KEY_32;
      case 8:
        return *reinterpret_cast<const int64_t*>(keys_ptr) == EMPTY_KEY_64;
      default:
        CHECK(false);
        return true;
    }
  }
}

/*
 * Returns true if the entry contain empty keys
 * This function should only be used with columnar format.
 */
bool ResultSetStorage::isEmptyEntryColumnar(const size_t entry_idx,
                                            const int8_t* buff) const {
  CHECK(query_mem_desc_.didOutputColumnar());
  if (query_mem_desc_.getQueryDescriptionType() ==
      QueryDescriptionType::NonGroupedAggregate) {
    return false;
  }
  if (query_mem_desc_.getQueryDescriptionType() == QueryDescriptionType::TableFunction) {
    // For table functions the entry count should always be set to the actual output size
    // (i.e. there are not empty entries), so just assume value is non-empty
    CHECK_LT(entry_idx, getEntryCount());
    return false;
  }
  if (query_mem_desc_.hasKeylessHash()) {
    return isEmptyKeylessEntry(entry_idx, buff);
  } else {
    // it's enough to find the first group key which is empty
    if (query_mem_desc_.getQueryDescriptionType() == QueryDescriptionType::Projection) {
      return reinterpret_cast<const int64_t*>(buff)[entry_idx] == EMPTY_KEY_64;
    } else {
      CHECK(query_mem_desc_.getGroupbyColCount() > 0);
      const auto target_buff = buff + query_mem_desc_.getPrependedGroupColOffInBytes(0);
      const auto entry_buff =
          target_buff + entry_idx * columnar_group_key_stride(query_mem_desc_, 0);
      switch (query_mem_desc_.groupColWidth(0)) {
        case 8:
          return *reinterpret_cast<const int64_t*>(entry_buff) == EMPTY_KEY_64;
        case 4:
          return *reinterpret_cast<const int32_t*>(entry_buff) == EMPTY_KEY_32;
        case 2:
          return *reinterpret_cast<const int16_t*>(entry_buff) == EMPTY_KEY_16;
        case 1:
          return *reinterpret_cast<const int8_t*>(entry_buff) == EMPTY_KEY_8;
        default:
          CHECK(false);
      }
    }
    return false;
  }
  return false;
}

namespace {

template <typename T>
inline size_t make_bin_search(size_t l, size_t r, T&& is_empty_fn) {
  // Avoid search if there are no empty keys.
  if (!is_empty_fn(r - 1)) {
    return r;
  }

  --r;
  while (l != r) {
    size_t c = (l + r) / 2;
    if (is_empty_fn(c)) {
      r = c;
    } else {
      l = c + 1;
    }
  }

  return r;
}

}  // namespace

size_t ResultSetStorage::binSearchRowCount() const {
  // Note that table function result sets should never use this path as the row count
  // can be known statically (as the output buffers do not contain empty entries)
  CHECK(query_mem_desc_.getQueryDescriptionType() == QueryDescriptionType::Projection);
  CHECK_EQ(query_mem_desc_.getEffectiveKeyWidth(), size_t(8));

  if (!query_mem_desc_.getEntryCount()) {
    return 0;
  }

  if (query_mem_desc_.didOutputColumnar()) {
    return make_bin_search(0, query_mem_desc_.getEntryCount(), [this](size_t idx) {
      return reinterpret_cast<const int64_t*>(buff_)[idx] == EMPTY_KEY_64;
    });
  } else {
    return make_bin_search(0, query_mem_desc_.getEntryCount(), [this](size_t idx) {
      const auto keys_ptr = row_ptr_rowwise(buff_, query_mem_desc_, idx);
      return *reinterpret_cast<const int64_t*>(keys_ptr) == EMPTY_KEY_64;
    });
  }
}

bool ResultSetStorage::isEmptyEntry(const size_t entry_idx) const {
  return isEmptyEntry(entry_idx, buff_);
}

bool ResultSet::isNull(const SQLTypeInfo& ti,
                       const InternalTargetValue& val,
                       const bool float_argument_input) {
  if (ti.get_notnull()) {
    return false;
  }
  if (val.isInt()) {
    return val.i1 == null_val_bit_pattern(ti, float_argument_input);
  }
  if (val.isPair()) {
    return !val.i2;
  }
  if (val.isStr()) {
    return !val.i1;
  }
  CHECK(val.isNull());
  return true;
}

namespace {

template <typename T>
inline T convert_value(int64_t ival) {
  if constexpr (std::is_same_v<T, float>) {
    double temp_double;
    std::memcpy(&temp_double, &ival, sizeof(double));
    return static_cast<float>(temp_double);
  } else if constexpr (std::is_same_v<T, double>) {
    double temp_double;
    std::memcpy(&temp_double, &ival, sizeof(double));
    return temp_double;
  } else if constexpr (std::is_same_v<T, bool>) {
    return ival != 0;
  } else {
    return static_cast<T>(ival);
  }
}

}  // anonymous namespace

ResultSet::KeyInfo ResultSet::getKeyInfo(const ResultSetStorage* storage,
                                         const int8_t* buff,
                                         const size_t col_idx,
                                         const size_t local_entry_idx) const {
  const auto& query_mem_desc = storage->query_mem_desc_;
  if (query_mem_desc.targetGroupbyIndicesSize() == 0 ||
      query_mem_desc.getTargetGroupbyIndex(col_idx) < 0) {
    const auto crt_col_ptr = get_cols_ptr(buff, query_mem_desc);
    const auto col_ptr = col_idx == size_t(0) ? crt_col_ptr
                                              : advance_to_next_columnar_target_buff(
                                                    crt_col_ptr, query_mem_desc, col_idx);
    const auto key_width = query_mem_desc.getPaddedSlotWidthBytes(col_idx);
    const auto key_ptr = columnar_elem_ptr(local_entry_idx, col_ptr, key_width);
    return KeyInfo{key_ptr, static_cast<size_t>(key_width)};
  } else {
    const auto key_idx = query_mem_desc.getTargetGroupbyIndex(col_idx);
    const auto key_width = query_mem_desc.groupColWidth(key_idx);
    const auto key_col_ptr = columnar_group_key_ptr(buff, query_mem_desc, key_idx);
    const auto key_ptr = key_col_ptr + local_entry_idx * columnar_group_key_stride(
                                                             query_mem_desc, key_idx);
    return KeyInfo{key_ptr, static_cast<size_t>(key_width)};
  }
}

template <typename T>
void ResultSet::fetchLazyColumnValue(const size_t global_entry_idx,
                                     const size_t col_idx,
                                     T* output_ptr) const {
  // Assumptions made in this function, originally we had CHECKs but removed them for
  // performance
  // 1. Global_entry_idx < entryCount()
  // 2. col_idx < lazy_fetch_info.size()
  // 3. The column is lazily fetched, i.e. col_lazy_fetch.is_lazily_fetched()
  // 4. The column is not stored in flat buffer storage, i.e.
  // !col_lazy_fetch.type.usesFlatBuffer() To use flat buffer storage, use slower getRowAt
  // path
  // 5. Columnar output, i.e. query_mem_desc_.didOutputColumnar()

  const auto& col_lazy_fetch = lazy_fetch_info_[col_idx];

  const auto storage_lookup_result = findStorage(global_entry_idx);
  const auto storage = storage_lookup_result.storage_ptr;
  const auto local_entry_idx = storage_lookup_result.fixedup_entry_idx;

  const auto buff = storage->buff_;
  CHECK(buff);

  const auto key_info = getKeyInfo(storage, buff, col_idx, local_entry_idx);

  auto ival = read_int_from_buff(key_info.key_ptr, key_info.key_width);
  CHECK_GE(ival, 0);
  const auto storage_idx = getStorageIndex(global_entry_idx);
  CHECK_LT(storage_idx.first, col_buffers_.size());
  const auto& frag_col_buffers =
      getColumnFrag(storage_idx.first, col_idx, col_lazy_fetch.local_col_id, ival);
  ival = result_set::lazy_decode(
      col_lazy_fetch, frag_col_buffers[col_lazy_fetch.local_col_id], ival);

  *output_ptr = convert_value<T>(ival);
}

template void ResultSet::fetchLazyColumnValue<bool>(const size_t,
                                                    const size_t,
                                                    bool*) const;
template void ResultSet::fetchLazyColumnValue<int8_t>(const size_t,
                                                      const size_t,
                                                      int8_t*) const;
template void ResultSet::fetchLazyColumnValue<int16_t>(const size_t,
                                                       const size_t,
                                                       int16_t*) const;
template void ResultSet::fetchLazyColumnValue<int32_t>(const size_t,
                                                       const size_t,
                                                       int32_t*) const;
template void ResultSet::fetchLazyColumnValue<int64_t>(const size_t,
                                                       const size_t,
                                                       int64_t*) const;
template void ResultSet::fetchLazyColumnValue<float>(const size_t,
                                                     const size_t,
                                                     float*) const;
template void ResultSet::fetchLazyColumnValue<double>(const size_t,
                                                      const size_t,
                                                      double*) const;
