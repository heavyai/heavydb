/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <memory>
#include <unordered_set>
#include <utility>
#include <vector>

class RelFilter;
class RexInput;

// The set names the inputs to fetch. The owners start with the logical output
// fields of all input nests, followed by any synthesized physical inputs.
std::pair<std::unordered_set<const RexInput*>, std::vector<std::shared_ptr<RexInput>>>
collect_filter_inputs(const RelFilter* filter);
