/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "QueryEngine/WideDecimalExtremaState.h"
#include "Shared/TargetInfo.h"

#include <stdexcept>
#include <string>

// The five slots have identical storage, but combining their contents is
// specific to the SQL aggregate. Never dispatch on slot count alone.
namespace wide_decimal_aggregate {
inline std::string merge_name(WideDecimalLayout layout) {
  switch (layout) {
    case WideDecimalLayout::Sum256:
      return "merge_wide_decimal_sum";
    case WideDecimalLayout::Avg256:
      return "merge_wide_decimal_avg";
    case WideDecimalLayout::Min256:
      return "merge_wide_decimal_min";
    case WideDecimalLayout::Max256:
      return "merge_wide_decimal_max";
    default:
      throw std::logic_error("Not a wide decimal aggregate");
  }
}

inline wide_decimal_sum::Partial reduce_columns(WideDecimalLayout layout,
                                                const int64_t* const* cols,
                                                size_t entries) {
  switch (layout) {
    case WideDecimalLayout::Sum256:
      return wide_decimal_sum::reduce_columns(cols, entries);
    case WideDecimalLayout::Avg256:
      return wide_decimal_sum::reduce_columns<wide_decimal_sum::CountPolicy::Rows>(
          cols, entries);
    case WideDecimalLayout::Min256:
      return wide_decimal_extrema::reduce_columns<true>(cols, entries);
    case WideDecimalLayout::Max256:
      return wide_decimal_extrema::reduce_columns<false>(cols, entries);
    default:
      throw std::logic_error("Not a wide decimal aggregate");
  }
}

inline void merge_strided_shared(WideDecimalLayout layout,
                                 uint64_t* dst,
                                 size_t dst_stride,
                                 const uint64_t* src,
                                 size_t src_stride) {
  switch (layout) {
    case WideDecimalLayout::Sum256:
      return wide_decimal_sum::merge_strided_shared(dst, dst_stride, src, src_stride);
    case WideDecimalLayout::Avg256:
      return wide_decimal_sum::merge_strided_shared<wide_decimal_sum::CountPolicy::Rows>(
          dst, dst_stride, src, src_stride);
    case WideDecimalLayout::Min256:
      return wide_decimal_extrema::merge_strided_shared<true>(
          dst, dst_stride, src, src_stride);
    case WideDecimalLayout::Max256:
      return wide_decimal_extrema::merge_strided_shared<false>(
          dst, dst_stride, src, src_stride);
    default:
      throw std::logic_error("Not a wide decimal aggregate");
  }
}
}  // namespace wide_decimal_aggregate
