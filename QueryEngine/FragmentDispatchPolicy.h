/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <vector>

class Executor;
enum class ExecutorDeviceType;
struct InputTableInfo;
struct RelAlgExecutionUnit;

namespace fragment_dispatch {

// Changes only consumer device IDs, and only for a complete local projection.
[[nodiscard]] bool place_group_projection_on_owners(const RelAlgExecutionUnit& unit,
                                                    std::vector<InputTableInfo>& inputs,
                                                    const std::set<int>& devices);

void check_work_unit_watchdog(const RelAlgExecutionUnit& unit,
                              const std::vector<InputTableInfo>& inputs,
                              ExecutorDeviceType device,
                              size_t device_count);

int64_t kernel_per_fragment_projection_input_rows(
    const RelAlgExecutionUnit& unit,
    ExecutorDeviceType device,
    const std::vector<std::vector<int64_t>>& fragment_rows);

bool should_prefer_kernel_per_fragment_groupby(
    const RelAlgExecutionUnit& ra_exe_unit,
    const std::vector<InputTableInfo>& table_infos,
    const size_t max_groups_buffer_entry_guess,
    const Executor* executor);

std::optional<size_t> non_amplifying_join_groupby_initial_guess(
    const RelAlgExecutionUnit& ra_exe_unit,
    const std::vector<InputTableInfo>& table_infos);

std::optional<size_t> unique_temp_join_group_cardinality_upper_bound(
    const RelAlgExecutionUnit& ra_exe_unit,
    const std::vector<InputTableInfo>& table_infos);

std::optional<size_t> slab_limited_speculative_groupby_entry_guess(
    const RelAlgExecutionUnit& ra_exe_unit,
    const Executor* executor,
    const size_t proven_upper_bound);

std::optional<size_t> projection_batched_fragment_output_upper_bound(
    const std::vector<InputTableInfo>& table_infos,
    const size_t max_rows_per_batch);

std::optional<size_t> exact_per_device_projection_output_bound(
    const RelAlgExecutionUnit& ra_exe_unit,
    const std::vector<InputTableInfo>& table_infos);

}  // namespace fragment_dispatch
