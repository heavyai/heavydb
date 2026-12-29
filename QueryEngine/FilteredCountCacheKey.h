/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <atomic>

#include "QueryEngine/Execute.h"

// QueryRunner dispatches work on a worker thread. Only used in the test environment.
namespace join_projection_test {
inline std::atomic<size_t> override_estimate{0};
inline std::atomic<size_t> validated{0};
}  // namespace join_projection_test

std::optional<CardinalityCacheKey> make_filtered_count_cache_key(
    const RelAlgExecutionUnit& unit,
    const RelAlgExecutionUnit& count_unit,
    const std::vector<InputTableInfo>& input_tables_info,
    const CompilationOptions& co,
    const Executor* executor,
    const std::vector<size_t>& outer_fragment_indices);
