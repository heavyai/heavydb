/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "QueryEngine/Execute.h"

std::optional<CardinalityCacheKey> make_filtered_count_cache_key(
    const RelAlgExecutionUnit& unit,
    const RelAlgExecutionUnit& count_unit,
    const std::vector<InputTableInfo>& input_tables_info,
    const CompilationOptions& co,
    const Executor* executor,
    const std::vector<size_t>& outer_fragment_indices);
