/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "Descriptors/QueryMemoryDescriptor.h"

extern bool g_enable_result_reduction_pipeline;

// Dictionary encoding uses the NULL bit pattern for an empty input string.
// A returned GROUP BY row proves there was input; an ungrouped aggregate does not.
inline bool is_populated_group_empty_string(const SQLTypeInfo& type,
                                            const TargetInfo& target,
                                            const QueryMemoryDescriptor& desc,
                                            const size_t target_idx,
                                            const int64_t value) {
  if (!g_enable_result_reduction_pipeline || !type.is_dict_encoded_string() ||
      !type.get_notnull() || (target.is_agg && target.agg_kind != kSAMPLE)) {
    return false;
  }
  const auto kind = desc.getQueryDescriptionType();
  if (!target.is_agg && kind == QueryDescriptionType::Projection) {
    return value == NULL_INT;
  }
  if (kind != QueryDescriptionType::GroupByPerfectHash &&
      kind != QueryDescriptionType::GroupByBaselineHash) {
    return false;
  }
  if (value == NULL_INT) {
    return true;
  }
  if (target.is_agg) {
    return false;
  }
  const auto key = desc.getTranslatedGroupbyNullForTarget(target_idx);
  return key && value == *key;
}
