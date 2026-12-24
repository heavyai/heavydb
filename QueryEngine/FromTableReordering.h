/*
 * SPDX-FileCopyrightText: Copyright (c) 2018-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "InputMetadata.h"
#include "RelAlgExecutionUnit.h"

// Build keys in join order after exchanging the first two inputs. Returns an
// empty vector if the candidate isn't a connected tree of simple equijoins.
std::vector<const Analyzer::ColumnVar*> resident_probe_build_keys(
    const std::vector<size_t>& order,
    const JoinQualsPerNestingLevel& levels,
    const std::vector<InputTableInfo>& inputs);

struct ResidentProbeBuild {
  size_t rows;
  size_t width;
  int64_t key_min;
  int64_t key_max;
};

struct ResidentProbeCost {
  size_t rows;
  size_t width;
  size_t projection_width;
  std::vector<ResidentProbeBuild> builds;
};

bool resident_probe_fits(const ResidentProbeCost& cost,
                         size_t devices,
                         size_t max_allocation,
                         size_t available_bytes,
                         size_t max_cached_item,
                         size_t cache_bytes);

// Returns a FROM permutation for the given join qualifiers and table sizes.
std::vector<size_t> get_node_input_permutation(
    const JoinQualsPerNestingLevel& left_deep_join_quals,
    const std::vector<InputTableInfo>& table_infos,
    const Executor* executor);
