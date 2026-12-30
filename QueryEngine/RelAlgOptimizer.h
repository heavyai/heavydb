/*
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef QUERYENGINE_RELALGOPTIMIZER_H
#define QUERYENGINE_RELALGOPTIMIZER_H

#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Analyzer {
class ColumnVar;
}

class RelAlgNode;
class RexScalar;
class RexSubQuery;

extern bool g_enable_experimental_query_rewrites;
extern bool g_trust_unenforced_table_constraints;

bool base_columns_contain_unique_key(
    const std::vector<const Analyzer::ColumnVar*>& columns);

void project_logical_dictionary_join_keys(
    std::vector<std::shared_ptr<RelAlgNode>>& nodes);

std::unordered_map<const RelAlgNode*, std::unordered_set<const RelAlgNode*>> build_du_web(
    const std::vector<std::shared_ptr<RelAlgNode>>& nodes) noexcept;
void eliminate_identical_copy(std::vector<std::shared_ptr<RelAlgNode>>& nodes) noexcept;
void rebind_dangling_rex_inputs_to_reachable_nodes(
    const std::vector<std::shared_ptr<RelAlgNode>>& nodes);
void eliminate_lossless_fk_joins(std::vector<std::shared_ptr<RelAlgNode>>& nodes);
void eliminate_dead_columns(std::vector<std::shared_ptr<RelAlgNode>>& nodes) noexcept;
void eliminate_dead_subqueries(std::vector<std::shared_ptr<RexSubQuery>>& subqueries,
                               RelAlgNode const* root);
void fold_filters(std::vector<std::shared_ptr<RelAlgNode>>& nodes) noexcept;
void hoist_filter_cond_to_cross_join(
    std::vector<std::shared_ptr<RelAlgNode>>& nodes) noexcept;
void inline_geo_join_input_filters(
    std::vector<std::shared_ptr<RelAlgNode>>& nodes) noexcept;
bool can_repeat_join_input_expr(const RexScalar* expr);
void simplify_sort(std::vector<std::shared_ptr<RelAlgNode>>& nodes) noexcept;
void sink_projected_boolean_expr_to_join(
    std::vector<std::shared_ptr<RelAlgNode>>& nodes) noexcept;

#endif  // QUERYENGINE_RELALGOPTIMIZER_H
