/*
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file    OutputBufferInitialization.h
 * @brief
 *
 */

#ifndef QUERYENGINE_OUTPUTBUFFERINITIALIZATION_H
#define QUERYENGINE_OUTPUTBUFFERINITIALIZATION_H

#include "Shared/SqlTypesLayout.h"

#include <list>
#include <memory>
#include <utility>
#include <vector>

namespace Analyzer {
class Expr;
}  // namespace Analyzer

class QueryMemoryDescriptor;

void append_wide_decimal_init_values(std::vector<int64_t>& init,
                                     const TargetInfo& target,
                                     size_t target_idx,
                                     const QueryMemoryDescriptor& desc);

std::pair<int64_t, int64_t> inline_int_max_min(const size_t byte_width);

std::pair<uint64_t, uint64_t> inline_uint_max_min(const size_t byte_width);

int64_t get_agg_initial_val(const SQLAgg agg,
                            const SQLTypeInfo& ti,
                            const bool enable_compaction,
                            const unsigned min_byte_width_to_compact);

std::vector<int64_t> init_agg_val_vec(
    const std::vector<Analyzer::Expr*>& targets,
    const std::list<std::shared_ptr<Analyzer::Expr>>& quals,
    const QueryMemoryDescriptor& query_mem_desc);

std::vector<int64_t> init_agg_val_vec(const std::vector<TargetInfo>& targets,
                                      const QueryMemoryDescriptor& query_mem_desc);

const Analyzer::Expr* agg_arg(const Analyzer::Expr* expr);

bool constrained_not_null(const Analyzer::Expr* expr,
                          const std::list<std::shared_ptr<Analyzer::Expr>>& quals);

void set_notnull(TargetInfo& target, const bool not_null);

#endif  // QUERYENGINE_OUTPUTBUFFERINITIALIZATION_H
