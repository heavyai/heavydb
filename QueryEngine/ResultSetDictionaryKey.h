/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "Descriptors/QueryMemoryDescriptor.h"

extern bool g_enable_result_reduction_pipeline;

bool is_native_notnull_dictionary_column(const Analyzer::Expr* expr);
bool is_stored_notnull_dictionary_target(const Analyzer::Expr* expr,
                                         const Executor* executor);
std::optional<int32_t> stored_empty_id_for_logical_cast(const Analyzer::UOper* cast,
                                                        const Executor* executor);

// Dictionary encoding uses the NULL bit pattern for an empty input string.
// A returned GROUP BY row proves there was input; an ungrouped aggregate does not.
inline bool is_empty_dictionary_result(const SQLTypeInfo& type,
                                       const TargetInfo& target,
                                       const QueryMemoryDescriptor& desc,
                                       const int64_t value) {
  if (value != NULL_INT || !type.is_dict_encoded_string() || !type.get_notnull() ||
      (target.is_agg && target.agg_kind != kSAMPLE)) {
    return false;
  }
  const auto kind = desc.getQueryDescriptionType();
  if (!target.is_agg && kind == QueryDescriptionType::Projection) {
    return true;
  }
  if (kind != QueryDescriptionType::GroupByPerfectHash &&
      kind != QueryDescriptionType::GroupByBaselineHash) {
    return false;
  }
  return target.is_stored_notnull_dictionary || g_enable_result_reduction_pipeline;
}
