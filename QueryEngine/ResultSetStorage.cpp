/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file    ResultSetStorage.cpp
 * @brief   Basic constructors and methods of the row set interface.
 *
 */

#include "ResultSetStorage.h"

#include "DataMgr/Allocators/CudaAllocator.h"
#include "DataMgr/BufferMgr/BufferMgr.h"
#include "Execute.h"
#include "GpuMemUtils.h"
#include "InPlaceSort.h"
#include "OutputBufferInitialization.h"
#include "RuntimeFunctions.h"
#include "Shared/SqlTypesLayout.h"
#include "Shared/checked_alloc.h"
#include "Shared/likely.h"

#include <algorithm>
#include <bitset>
#include <future>
#include <numeric>

extern bool g_enable_result_reduction_pipeline;

bool VarlenOutputInfo::containsGpuAddress(const int64_t gpu_address,
                                          const size_t length) const {
  if (!gpu_start_address || !cpu_buffer_ptr || !gpu_address) {
    return false;
  }
  if (gpu_address < gpu_start_address) {
    return false;
  }
  const auto offset_bytes = static_cast<size_t>(gpu_address - gpu_start_address);
  return offset_bytes <= buffer_size_bytes && length <= buffer_size_bytes - offset_bytes;
}

int8_t* VarlenOutputInfo::computeCpuOffset(const int64_t gpu_offset_address) const {
  const auto gpu_start_address_ptr = reinterpret_cast<int8_t*>(gpu_start_address);
  const auto gpu_offset_address_ptr = reinterpret_cast<int8_t*>(gpu_offset_address);
  if (gpu_offset_address_ptr == 0) {
    return 0;
  }
  const auto offset_bytes =
      static_cast<int64_t>(gpu_offset_address_ptr - gpu_start_address_ptr);
  CHECK_GE(offset_bytes, int64_t(0));
  CHECK_LE(static_cast<size_t>(offset_bytes), buffer_size_bytes);
  return cpu_buffer_ptr + offset_bytes;
}

ResultSetStorage::ResultSetStorage(const std::vector<TargetInfo>& targets,
                                   const QueryMemoryDescriptor& query_mem_desc,
                                   int8_t* buff,
                                   const bool buff_is_provided,
                                   const std::vector<int64_t>* target_init_vals)
    : targets_(targets)
    , query_mem_desc_(query_mem_desc)
    , buff_(buff)
    , buff_is_provided_(buff_is_provided)
    , target_init_vals_(
          target_init_vals
              ? *target_init_vals
              : result_set::initialize_target_values_for_storage(targets,
                                                                 query_mem_desc)) {
  initializeKeylessMarker();
}

int8_t* ResultSetStorage::getUnderlyingBuffer() const {
  return buff_;
}

void ResultSetStorage::addCountDistinctSetPointerMapping(const int64_t remote_ptr,
                                                         const int64_t ptr) {
  const auto it_ok = count_distinct_sets_mapping_.emplace(remote_ptr, ptr);
  CHECK(it_ok.second);
}

int64_t ResultSetStorage::mappedPtr(const int64_t remote_ptr) const {
  const auto it = count_distinct_sets_mapping_.find(remote_ptr);
  // Due to the removal of completely zero bitmaps in a distributed transfer there will be
  // remote ptr that do not not exists. Return 0 if no pointer found
  if (it == count_distinct_sets_mapping_.end()) {
    return int64_t(0);
  }
  return it->second;
}

std::vector<int64_t> result_set::initialize_target_values_for_storage(
    const std::vector<TargetInfo>& targets,
    const QueryMemoryDescriptor& descriptor) {
  std::vector<int64_t> target_init_vals;
  for (size_t idx = 0; idx < targets.size(); ++idx) {
    const auto& target_info = targets[idx];
    if (target_info.wide_decimal_layout != WideDecimalLayout::None) {
      append_wide_decimal_init_values(target_init_vals, target_info, idx, descriptor);
      continue;
    }
    if (idx < descriptor.targetGroupbyIndicesSize() &&
        descriptor.getTargetGroupbyIndex(idx) >= 0) {
      const auto& slots = descriptor.getColSlotContext().getSlotsForCol(idx);
      if (slots.size() == 1 && descriptor.getPaddedSlotWidthBytes(slots.front()) == 0) {
        // This target reads the group key and has no aggregate slot to initialize.
        continue;
      }
    }
    if (shared::is_any<kCOUNT, kCOUNT_IF, kAPPROX_COUNT_DISTINCT>(target_info.agg_kind)) {
      target_init_vals.push_back(0);
      continue;
    }
    const auto use_compact_init_type =
        target_info.is_agg && (target_info.agg_arg_type.get_type() != kNULLT ||
                               shared::is_any<kCOUNT, kCOUNT_IF, kAPPROX_QUANTILE, kMODE>(
                                   target_info.agg_kind));
    const auto init_type = g_enable_result_reduction_pipeline && use_compact_init_type
                               ? get_compact_type(target_info)
                               : target_info.sql_type;
    if (!init_type.get_notnull()) {
      int64_t init_val =
          null_val_bit_pattern(init_type, takes_float_argument(target_info));
      target_init_vals.push_back(target_info.is_agg ? init_val : 0);
    } else {
      target_init_vals.push_back(target_info.is_agg ? 0xdeadbeef : 0);
    }
    if (target_info.agg_kind == kAVG) {
      target_init_vals.push_back(0);
    } else if (target_info.sql_type.is_geometry()) {
      // A single varlen projection slot and a decomposed geometry have different
      // physical shapes even when the logical target types match.
      const auto& slots = descriptor.getColSlotContext().getSlotsForCol(idx);
      for (size_t s = 1; s < slots.size(); ++s) {
        target_init_vals.push_back(0);
      }
    } else if (target_info.agg_kind == kSAMPLE && target_info.sql_type.is_varlen()) {
      target_init_vals.push_back(0);
    }
  }
  return target_init_vals;
}

int64_t result_set::lazy_decode(const ColumnLazyFetchInfo& col_lazy_fetch,
                                const int8_t* byte_stream,
                                const int64_t pos) {
  CHECK(col_lazy_fetch.is_lazily_fetched);
  const auto& type_info = col_lazy_fetch.type;
  if (type_info.is_fp()) {
    if (type_info.get_type() == kFLOAT) {
      double fval = fixed_width_float_decode_noinline(byte_stream, pos);
      return *reinterpret_cast<const int64_t*>(may_alias_ptr(&fval));
    } else {
      double fval = fixed_width_double_decode_noinline(byte_stream, pos);
      return *reinterpret_cast<const int64_t*>(may_alias_ptr(&fval));
    }
  }
  CHECK(type_info.is_integer() || type_info.is_decimal() || type_info.is_time() ||
        type_info.is_timeinterval() || type_info.is_boolean() || type_info.is_string() ||
        type_info.is_array());
  size_t type_bitwidth = get_bit_width(type_info);
  if (type_info.get_compression() == kENCODING_FIXED) {
    type_bitwidth = type_info.get_comp_param();
  } else if (type_info.get_compression() == kENCODING_DICT) {
    type_bitwidth = 8 * type_info.get_size();
  }
  CHECK_EQ(size_t(0), type_bitwidth % 8);
  int64_t val;
  if (type_info.is_date_in_days()) {
    val = type_info.get_comp_param() == 16
              ? fixed_width_small_date_decode_noinline(
                    byte_stream, 2, NULL_SMALLINT, NULL_BIGINT, pos)
              : fixed_width_small_date_decode_noinline(
                    byte_stream, 4, NULL_INT, NULL_BIGINT, pos);
  } else {
    val = (type_info.get_compression() == kENCODING_DICT &&
           type_info.get_size() < type_info.get_logical_size() &&
           type_info.get_comp_param())
              ? fixed_width_unsigned_decode_noinline(byte_stream, type_bitwidth / 8, pos)
              : fixed_width_int_decode_noinline(byte_stream, type_bitwidth / 8, pos);
  }
  if (type_info.get_compression() != kENCODING_NONE &&
      type_info.get_compression() != kENCODING_DATE_IN_DAYS) {
    CHECK(type_info.get_compression() == kENCODING_FIXED ||
          type_info.get_compression() == kENCODING_DICT);
    auto encoding = type_info.get_compression();
    if (encoding == kENCODING_FIXED) {
      encoding = kENCODING_NONE;
    }
    SQLTypeInfo col_logical_ti(type_info.get_type(),
                               type_info.get_dimension(),
                               type_info.get_scale(),
                               false,
                               encoding,
                               0,
                               type_info.get_subtype());
    if (val == inline_fixed_encoding_null_val(type_info)) {
      return inline_int_null_val(col_logical_ti);
    }
  }
  return val;
}
