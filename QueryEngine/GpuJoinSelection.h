/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>
#include <memory>

class Executor;
class RelCompound;
class RaExecutionSequence;
class ResultSet;
struct RelAlgExecutionUnit;
struct FetchResult;

extern bool g_enable_gpu_join_selection;

namespace gpu_join_selection {
struct Plan;
struct Pending;
struct Selection;

std::shared_ptr<const Plan> match(const RaExecutionSequence&, const RelCompound*);
std::shared_ptr<ResultSet> produce(const Plan&,
                                   const RelAlgExecutionUnit&,
                                   Executor*,
                                   std::shared_ptr<Pending>&);
std::shared_ptr<const Selection> finish(std::shared_ptr<Pending>&,
                                        const RelCompound*,
                                        const RelAlgExecutionUnit&);
void bind(const Selection&, int device_id, FetchResult&);
}  // namespace gpu_join_selection
