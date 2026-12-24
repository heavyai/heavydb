/*
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file    QueryPhysicalInputsCollector.h
 * @brief   Find out all the physical inputs (columns) a query is using.
 *
 */

#ifndef QUERYENGINE_QUERYPHYSICALINPUTSCOLLECTOR_H
#define QUERYENGINE_QUERYPHYSICALINPUTSCOLLECTOR_H

#include "Shared/DbObjectKeys.h"

#include <ostream>
#include <unordered_set>

class RelAlgNode;

struct PhysicalInput {
  int32_t col_id;
  int32_t table_id;
  int32_t db_id;

  size_t hash() const;

  bool operator==(const PhysicalInput& that) const;
};

std::ostream& operator<<(std::ostream&, PhysicalInput const&);

namespace std {

template <>
struct hash<PhysicalInput> {
  size_t operator()(const PhysicalInput& phys_input) const { return phys_input.hash(); }
};

}  // namespace std

std::unordered_set<PhysicalInput> get_physical_inputs(const RelAlgNode*);
// Referenced scan columns, without synthesizing geometry storage components.
std::unordered_set<PhysicalInput> get_logical_column_inputs(const RelAlgNode*);
std::unordered_set<shared::TableKey> get_physical_table_inputs(const RelAlgNode*);

#endif  // QUERYENGINE_QUERYPHYSICALINPUTSCOLLECTOR_H
