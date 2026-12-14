/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "QueryEngine/JoinHashTable/HashJoin.h"

enum class DictionaryJoinMarker {
  Default,
  MatchEmpty,
  RejectMixed,
  StoredBuildLogicalProbe,
  LogicalBuildStoredProbe
};

inline bool uses_logical_dictionary_empty(DictionaryJoinMarker marker) {
  return marker == DictionaryJoinMarker::StoredBuildLogicalProbe ||
         marker == DictionaryJoinMarker::LogicalBuildStoredProbe;
}

DictionaryJoinMarker dictionary_join_marker(const InnerOuter& cols,
                                            const InnerOuterStringOpInfos& string_ops,
                                            JoinType join_type,
                                            const Executor* executor,
                                            const TableIdToNodeMap& table_id_to_node_map);

// Only for components with a non-default marker policy.
int64_t dictionary_join_probe_null(const Analyzer::Expr* outer);

// For a mixed logical/stored component, baseline keys live in the probe's dictionary.
int32_t dictionary_join_probe_empty_id(const InnerOuter& cols,
                                       const Executor* executor,
                                       const TableIdToNodeMap& table_id_to_node_map);
