/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "Shared/sqltypes.h"

#include <optional>
#include <vector>

class RelAlgNode;
class RelCompound;

namespace wide_decimal_project {
struct Slot {
  size_t input;
  std::optional<SQLTypeInfo> cast;
};
using Plan = std::vector<Slot>;

// Only the actual query root can consume completed aggregate state this way.
std::optional<Plan> match(const RelAlgNode* root, const RelCompound* producer);
}  // namespace wide_decimal_project
