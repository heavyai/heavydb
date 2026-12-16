/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "QueryMemoryDescriptor.h"

#include "../Execute.h"
#include "../ExpressionRewrite.h"
#include "../GroupByAndAggregate.h"
#include "../ResultSetDictionaryKey.h"
#include "../StoredDictionaryColumn.h"
#include "../StreamingTopN.h"
#include "../UsedColumnsVisitor.h"
#include "ColSlotContext.h"

#include "../ThriftSerializers.h"
#include "Catalog/ForeignTable.h"

#include <boost/algorithm/cxx11/any_of.hpp>

#include <limits>
bool g_enable_smem_group_by{true};
extern bool g_enable_columnar_output;
extern bool g_enable_result_reduction_pipeline;
extern size_t g_streaming_topn_max;

namespace {

size_t checked_size_add(const size_t lhs,
                        const size_t rhs,
                        const char* const description) {
  if (rhs > std::numeric_limits<size_t>::max() - lhs) {
    throw std::overflow_error(description);
  }
  return lhs + rhs;
}

size_t checked_size_multiply(const size_t lhs,
                             const size_t rhs,
                             const char* const description) {
  if (lhs != 0 && rhs > std::numeric_limits<size_t>::max() / lhs) {
    throw std::overflow_error(description);
  }
  return lhs * rhs;
}

bool is_int_and_no_bigger_than(const SQLTypeInfo& ti, const size_t byte_width) {
  if (!ti.is_integer()) {
    return false;
  }
  return get_bit_width(ti) <= (byte_width * 8);
}

bool is_valid_int32_range(const ExpressionRange& range) {
  return range.getIntMin() > INT32_MIN && range.getIntMax() < EMPTY_KEY_32 - 1;
}

std::vector<int64_t> target_expr_group_by_indices(
    const std::list<std::shared_ptr<Analyzer::Expr>>& groupby_exprs,
    const std::vector<Analyzer::Expr*>& target_exprs) {
  std::vector<int64_t> indices(target_exprs.size(), -1);
  for (size_t target_idx = 0; target_idx < target_exprs.size(); ++target_idx) {
    const auto target_expr = target_exprs[target_idx];
    if (dynamic_cast<const Analyzer::AggExpr*>(target_expr)) {
      continue;
    }
    const auto var_expr = dynamic_cast<const Analyzer::Var*>(target_expr);
    if (var_expr && var_expr->get_which_row() == Analyzer::Var::kGROUPBY) {
      indices[target_idx] = var_expr->get_varno() - 1;
      continue;
    }
    if (g_enable_result_reduction_pipeline) {
      size_t groupby_idx = 0;
      for (const auto& groupby_expr : groupby_exprs) {
        if (groupby_expr && *groupby_expr == *target_expr) {
          indices[target_idx] = groupby_idx;
          break;
        }
        ++groupby_idx;
      }
    }
  }
  return indices;
}

int64_t translated_null_key_for_range(const ColRangeInfo& col_range_info) {
  CHECK(col_range_info.hash_type_ == QueryDescriptionType::GroupByPerfectHash);
  return static_cast<int64_t>(checked_int64_t(col_range_info.max) +
                              (col_range_info.bucket ? col_range_info.bucket : 1));
}

std::vector<int64_t> translated_groupby_nulls(
    const RelAlgExecutionUnit& ra_exe_unit,
    const std::vector<InputTableInfo>& query_infos,
    const ColRangeInfo& col_range_info,
    const std::vector<int8_t>& group_col_widths,
    const Executor* executor) {
  std::vector<int64_t> translated_nulls(group_col_widths.size(),
                                        QueryMemoryDescriptor::noTranslatedGroupbyNull());
  if (group_col_widths.empty()) {
    return translated_nulls;
  }

  CHECK_EQ(group_col_widths.size(), ra_exe_unit.groupby_exprs.size());
  size_t group_idx = 0;
  for (const auto& groupby_expr : ra_exe_unit.groupby_exprs) {
    const auto group_col_range_info =
        group_col_widths.size() == 1 &&
                col_range_info.hash_type_ == QueryDescriptionType::GroupByPerfectHash
            ? col_range_info
            : GroupByAndAggregate::getGroupKeyRange(
                  ra_exe_unit, query_infos, groupby_expr.get(), executor);
    if (group_col_range_info.hash_type_ == QueryDescriptionType::GroupByPerfectHash &&
        group_col_range_info.has_nulls) {
      translated_nulls[group_idx] = translated_null_key_for_range(group_col_range_info);
    }
    ++group_idx;
  }
  return translated_nulls;
}

std::vector<int64_t> target_expr_proj_indices(const RelAlgExecutionUnit& ra_exe_unit) {
  if (ra_exe_unit.input_descs.size() > 1 ||
      (g_enable_result_reduction_pipeline && ra_exe_unit.sort_info.offset != 0) ||
      !ra_exe_unit.sort_info.order_entries.empty()) {
    return {};
  }
  std::vector<int64_t> target_indices(ra_exe_unit.target_exprs.size(), -1);
  UsedColumnsVisitor columns_visitor;
  std::unordered_set<shared::ColumnKey> used_columns;
  for (const auto& simple_qual : ra_exe_unit.simple_quals) {
    const auto crt_used_columns = columns_visitor.visit(simple_qual.get());
    used_columns.insert(crt_used_columns.begin(), crt_used_columns.end());
  }
  for (const auto& qual : ra_exe_unit.quals) {
    const auto crt_used_columns = columns_visitor.visit(qual.get());
    used_columns.insert(crt_used_columns.begin(), crt_used_columns.end());
  }
  for (const auto& target : ra_exe_unit.target_exprs) {
    const auto col_var = dynamic_cast<const Analyzer::ColumnVar*>(target);
    if (col_var) {
      const auto cd = get_column_descriptor_maybe(col_var->getColumnKey());
      if (!cd || !cd->isVirtualCol) {
        continue;
      }
    }
    const auto crt_used_columns = columns_visitor.visit(target);
    used_columns.insert(crt_used_columns.begin(), crt_used_columns.end());
  }
  for (size_t target_idx = 0; target_idx < ra_exe_unit.target_exprs.size();
       ++target_idx) {
    const auto target_expr = ra_exe_unit.target_exprs[target_idx];
    CHECK(target_expr);
    const auto& ti = target_expr->get_type_info();
    // TODO: add proper lazy fetch for varlen types in result set
    if (ti.is_varlen()) {
      continue;
    }
    const auto col_var = dynamic_cast<const Analyzer::ColumnVar*>(target_expr);
    if (!col_var) {
      continue;
    }
    if (!ti.is_varlen() &&
        used_columns.find(col_var->getColumnKey()) == used_columns.end()) {
      // setting target index to be zero so that later it can be decoded properly (in lazy
      // fetch, the zeroth target index indicates the corresponding rowid column for the
      // projected entry)
      target_indices[target_idx] = 0;
    }
  }
  return target_indices;
}

int8_t pick_baseline_key_component_width(const ExpressionRange& range,
                                         const size_t group_col_width) {
  if (range.getType() == ExpressionRangeType::Invalid) {
    return sizeof(int64_t);
  }
  switch (range.getType()) {
    case ExpressionRangeType::Integer:
      if (group_col_width == sizeof(int64_t) && range.hasNulls()) {
        return sizeof(int64_t);
      }
      return is_valid_int32_range(range) ? sizeof(int32_t) : sizeof(int64_t);
    case ExpressionRangeType::Float:
    case ExpressionRangeType::Double:
      return sizeof(int64_t);  // No compaction for floating point yet.
    default:
      UNREACHABLE();
  }
  return sizeof(int64_t);
}

// TODO(miyu): make sure following setting of compact width is correct in all cases.
int8_t pick_baseline_key_width(const RelAlgExecutionUnit& ra_exe_unit,
                               const std::vector<InputTableInfo>& query_infos,
                               const Executor* executor) {
  int8_t compact_width{4};
  for (const auto& groupby_expr : ra_exe_unit.groupby_exprs) {
    const auto expr_range = getExpressionRange(groupby_expr.get(), query_infos, executor);
    compact_width = std::max(compact_width,
                             pick_baseline_key_component_width(
                                 expr_range, groupby_expr->get_type_info().get_size()));
  }
  return compact_width;
}

bool use_streaming_top_n(const RelAlgExecutionUnit& ra_exe_unit,
                         const bool output_columnar) {
  for (const auto target_expr : ra_exe_unit.target_exprs) {
    if (dynamic_cast<const Analyzer::AggExpr*>(target_expr)) {
      return false;
    }
    if (dynamic_cast<const Analyzer::WindowFunction*>(target_expr)) {
      return false;
    }
  }

  // TODO: Allow streaming top n for columnar output
  auto limit_value = ra_exe_unit.sort_info.limit.value_or(0);
  if (!output_columnar && ra_exe_unit.sort_info.order_entries.size() == 1 &&
      limit_value > 0 &&
      ra_exe_unit.sort_info.algorithm == SortAlgorithm::StreamingTopN) {
    const auto only_order_entry = ra_exe_unit.sort_info.order_entries.front();
    CHECK_GT(only_order_entry.tle_no, int(0));
    CHECK_LE(static_cast<size_t>(only_order_entry.tle_no),
             ra_exe_unit.target_exprs.size());
    const auto order_entry_expr = ra_exe_unit.target_exprs[only_order_entry.tle_no - 1];
    const auto n = ra_exe_unit.sort_info.offset + limit_value;
    if ((order_entry_expr->get_type_info().is_number() ||
         order_entry_expr->get_type_info().is_time()) &&
        n <= g_streaming_topn_max) {
      return true;
    }
  }

  return false;
}

template <class T>
inline std::vector<int8_t> get_col_byte_widths(const T& col_expr_list) {
  std::vector<int8_t> col_widths;
  size_t col_expr_idx = 0;
  for (const auto& col_expr : col_expr_list) {
    if (!col_expr) {
      // row index
      col_widths.push_back(sizeof(int64_t));
    } else {
      bool is_varlen_projection{false};
      if constexpr (std::is_same<T, std::list<std::shared_ptr<Analyzer::Expr>>>::value) {
        is_varlen_projection =
            !(std::dynamic_pointer_cast<const Analyzer::GeoExpr>(col_expr) == nullptr);
      } else {
        is_varlen_projection =
            !(dynamic_cast<const Analyzer::GeoExpr*>(col_expr) == nullptr);
      }

      if (is_varlen_projection) {
        col_widths.push_back(sizeof(int64_t));
        ++col_expr_idx;
        continue;
      }
      const auto agg_info = get_target_info(col_expr, g_bigint_count);
      if (const auto slots = wide_decimal_slot_count(agg_info.wide_decimal_layout)) {
        if constexpr (std::is_same<T,
                                   std::list<std::shared_ptr<Analyzer::Expr>>>::value) {
          throw std::runtime_error("Wide DECIMAL group key requires exact key expansion");
        }
        col_widths.insert(col_widths.end(), slots, sizeof(int64_t));
        ++col_expr_idx;
        continue;
      }
      const auto chosen_type = get_compact_type(agg_info);
      if ((chosen_type.is_string() && chosen_type.get_compression() == kENCODING_NONE) ||
          chosen_type.is_array()) {
        col_widths.push_back(sizeof(int64_t));
        col_widths.push_back(sizeof(int64_t));
        ++col_expr_idx;
        continue;
      }
      if (chosen_type.is_geometry()) {
        for (auto i = 0; i < chosen_type.get_physical_coord_cols(); ++i) {
          col_widths.push_back(sizeof(int64_t));
          col_widths.push_back(sizeof(int64_t));
        }
        ++col_expr_idx;
        continue;
      }
      const auto col_expr_bitwidth = get_bit_width(chosen_type);
      CHECK_EQ(size_t(0), col_expr_bitwidth % 8);
      col_widths.push_back(static_cast<int8_t>(col_expr_bitwidth >> 3));
      // for average, we'll need to keep the count as well
      if (agg_info.agg_kind == kAVG) {
        CHECK(agg_info.is_agg);
        col_widths.push_back(sizeof(int64_t));
      }
    }
    ++col_expr_idx;
  }
  return col_widths;
}

}  // namespace

std::unique_ptr<QueryMemoryDescriptor> QueryMemoryDescriptor::init(
    const Executor* executor,
    const RelAlgExecutionUnit& ra_exe_unit,
    const std::vector<InputTableInfo>& query_infos,
    const ColRangeInfo& col_range_info,
    const KeylessInfo& keyless_info,
    const bool allow_multifrag,
    const ExecutorDeviceType device_type,
    const int8_t crt_min_byte_width,
    const bool sort_on_gpu_hint,
    const size_t shard_count,
    const size_t max_groups_buffer_entry_count,
    RenderInfo* render_info,
    const ApproxQuantileDescriptors& approx_quantile_descriptors,
    size_t nmode_targets,
    const CountDistinctDescriptors count_distinct_descriptors,
    const bool must_use_baseline_sort,
    const bool output_columnar_hint,
    const bool streaming_top_n_hint,
    const bool threads_can_reuse_group_by_buffers) {
  auto group_col_widths = get_col_byte_widths(ra_exe_unit.groupby_exprs);
  const bool is_group_by{!group_col_widths.empty()};

  auto col_slot_context = ColSlotContext(ra_exe_unit.target_exprs, {});

  // Heap and radix sorts address ordinary scalar keys. Keep the complete wide
  // state in the ordinary native layout even when it precedes a narrow sort key.
  const bool wide_targets =
      (sort_on_gpu_hint || streaming_top_n_hint) &&
      std::any_of(ra_exe_unit.target_exprs.begin(),
                  ra_exe_unit.target_exprs.end(),
                  [](const auto expr) {
                    return get_target_info(expr, g_bigint_count).wide_decimal_layout !=
                           WideDecimalLayout::None;
                  });
  const auto min_slot_size = QueryMemoryDescriptor::pick_target_compact_width(
      ra_exe_unit, query_infos, crt_min_byte_width);

  col_slot_context.setAllSlotsPaddedSize(min_slot_size);
  col_slot_context.validate();

  if (!is_group_by) {
    CHECK(!must_use_baseline_sort);

    return std::make_unique<QueryMemoryDescriptor>(
        executor,
        ra_exe_unit,
        query_infos,
        allow_multifrag,
        false,
        false,
        -1,
        ColRangeInfo{ra_exe_unit.estimator ? QueryDescriptionType::Estimator
                                           : QueryDescriptionType::NonGroupedAggregate,
                     0,
                     0,
                     0,
                     false},
        col_slot_context,
        std::vector<int8_t>{},
        /*group_col_compact_width=*/0,
        std::vector<int64_t>{},
        std::vector<int64_t>{},
        /*entry_count=*/1,
        approx_quantile_descriptors,
        nmode_targets,
        count_distinct_descriptors,
        false,
        output_columnar_hint,
        render_info && render_info->isInSitu(),
        must_use_baseline_sort,
        /*use_streaming_top_n=*/false,
        threads_can_reuse_group_by_buffers);
  }

  size_t entry_count = 1;
  auto actual_col_range_info = col_range_info;
  bool interleaved_bins_on_gpu = false;
  bool keyless_hash = false;
  bool streaming_top_n = false;
  int8_t group_col_compact_width = 0;
  int32_t idx_target_as_key = -1;
  auto output_columnar = output_columnar_hint;
  std::vector<int64_t> target_groupby_indices;

  switch (col_range_info.hash_type_) {
    case QueryDescriptionType::GroupByPerfectHash: {
      if (render_info) {
        // TODO(croot): this can be removed now thanks to the more centralized
        // NonInsituQueryClassifier code, but keeping it just in case
        render_info->setNonInSitu();
      }
      if (g_enable_result_reduction_pipeline) {
        const auto projected_groupby_indices = target_expr_group_by_indices(
            ra_exe_unit.groupby_exprs, ra_exe_unit.target_exprs);
        bool projects_dictionary_group_keys = false;
        bool projects_padded_group_keys = false;
        for (size_t target_idx = 0; target_idx < projected_groupby_indices.size();
             ++target_idx) {
          if (projected_groupby_indices[target_idx] >= 0) {
            if (ra_exe_unit.target_exprs[target_idx]
                    ->get_type_info()
                    .is_dict_encoded_string()) {
              projects_dictionary_group_keys = true;
            }
            const auto& target_slots = col_slot_context.getSlotsForCol(target_idx);
            if (!target_slots.empty()) {
              const auto& target_slot =
                  col_slot_context.getSlotInfo(target_slots.front());
              if (target_slot.logical_size > 0 &&
                  target_slot.logical_size != target_slot.padded_size) {
                projects_padded_group_keys = true;
              }
            }
          }
        }
        if (group_col_widths.size() > 1 || projects_dictionary_group_keys ||
            projects_padded_group_keys || must_use_baseline_sort) {
          target_groupby_indices = projected_groupby_indices;
          col_slot_context =
              ColSlotContext(ra_exe_unit.target_exprs, target_groupby_indices);
        }
      }
      const bool projects_group_keys =
          std::any_of(target_groupby_indices.begin(),
                      target_groupby_indices.end(),
                      [](const int64_t group_idx) { return group_idx >= 0; });
      // keyless hash: whether or not group columns are stored at the beginning of the
      // output buffer
      keyless_hash = (!sort_on_gpu_hint || !many_entries(col_range_info.max,
                                                         col_range_info.min,
                                                         col_range_info.bucket,
                                                         kLargeGroupbyEntryCount)) &&
                     !col_range_info.bucket && !must_use_baseline_sort &&
                     !projects_group_keys && keyless_info.keyless;

      // if keyless, then this target index indicates wheter an entry is empty or not
      // (acts as a key)
      idx_target_as_key = keyless_info.target_index;

      if (group_col_widths.size() > 1) {
        // col range info max contains the expected cardinality of the output
        entry_count = static_cast<size_t>(actual_col_range_info.max);
        actual_col_range_info.bucket = 0;
      } else {
        // single column perfect hash
        entry_count = std::max(
            GroupByAndAggregate::getBucketedCardinality(col_range_info), int64_t(1));
        const size_t interleaved_max_threshold{512};

        if (!g_enable_result_reduction_pipeline && must_use_baseline_sort) {
          target_groupby_indices = target_expr_group_by_indices(ra_exe_unit.groupby_exprs,
                                                                ra_exe_unit.target_exprs);
          col_slot_context =
              ColSlotContext(ra_exe_unit.target_exprs, target_groupby_indices);
        }

        bool has_varlen_sample_agg = false;
        for (const auto& target_expr : ra_exe_unit.target_exprs) {
          if (target_expr->get_contains_agg()) {
            const auto agg_expr = dynamic_cast<Analyzer::AggExpr*>(target_expr);
            CHECK(agg_expr);
            if (agg_expr->get_aggtype() == kSAMPLE &&
                agg_expr->get_type_info().is_varlen()) {
              has_varlen_sample_agg = true;
              break;
            }
          }
        }

        interleaved_bins_on_gpu = keyless_hash && !has_varlen_sample_agg &&
                                  (entry_count <= interleaved_max_threshold) &&
                                  (device_type == ExecutorDeviceType::GPU) &&
                                  QueryMemoryDescriptor::countDescriptorsLogicallyEmpty(
                                      count_distinct_descriptors) &&
                                  nmode_targets == 0u && !output_columnar;
      }
      break;
    }
    case QueryDescriptionType::GroupByBaselineHash: {
      if (render_info) {
        // TODO(croot): this can be removed now thanks to the more centralized
        // NonInsituQueryClassifier code, but keeping it just in case
        render_info->setNonInSitu();
      }
      entry_count = shard_count
                        ? (max_groups_buffer_entry_count + shard_count - 1) / shard_count
                        : max_groups_buffer_entry_count;
      target_groupby_indices = target_expr_group_by_indices(ra_exe_unit.groupby_exprs,
                                                            ra_exe_unit.target_exprs);
      col_slot_context = ColSlotContext(ra_exe_unit.target_exprs, target_groupby_indices);

      group_col_compact_width =
          output_columnar ? 8
                          : pick_baseline_key_width(ra_exe_unit, query_infos, executor);

      actual_col_range_info =
          ColRangeInfo{QueryDescriptionType::GroupByBaselineHash, 0, 0, 0, false};
      break;
    }
    case QueryDescriptionType::Projection: {
      CHECK(!must_use_baseline_sort);

      if (streaming_top_n_hint && !wide_targets &&
          use_streaming_top_n(ra_exe_unit, output_columnar)) {
        streaming_top_n = true;
        entry_count =
            ra_exe_unit.sort_info.offset + ra_exe_unit.sort_info.limit.value_or(0);
      } else if (ra_exe_unit.output_buffer_entry_count_hint ==
                 streaming_top_n::require_heap) {
        // Includes the retry after the actual heap exceeds the GPU slab.
        // Never launch an ordinary projection without sizing it first.
        throw streaming_top_n::ProjectionCountRequired{};
      } else {
        if (ra_exe_unit.use_bump_allocator) {
          output_columnar = false;
          entry_count = 0;
        } else {
          entry_count = ra_exe_unit.output_buffer_entry_count_hint.value_or(
              ra_exe_unit.scan_limit ? static_cast<size_t>(ra_exe_unit.scan_limit)
                                     : max_groups_buffer_entry_count);
        }
      }

      if (!g_enable_result_reduction_pipeline || group_col_widths.empty()) {
        target_groupby_indices = executor->plan_state_->allow_lazy_fetch_
                                     ? target_expr_proj_indices(ra_exe_unit)
                                     : std::vector<int64_t>{};
      } else {
        const auto has_real_groupby_expr =
            std::any_of(ra_exe_unit.groupby_exprs.begin(),
                        ra_exe_unit.groupby_exprs.end(),
                        [](const auto& groupby_expr) { return groupby_expr != nullptr; });
        if (has_real_groupby_expr) {
          target_groupby_indices = target_expr_group_by_indices(ra_exe_unit.groupby_exprs,
                                                                ra_exe_unit.target_exprs);
          if (std::none_of(target_groupby_indices.begin(),
                           target_groupby_indices.end(),
                           [](const int64_t group_idx) { return group_idx >= 0; })) {
            target_groupby_indices.clear();
          }
        } else {
          target_groupby_indices = executor->plan_state_->allow_lazy_fetch_
                                       ? target_expr_proj_indices(ra_exe_unit)
                                       : std::vector<int64_t>{};
        }
      }

      col_slot_context = ColSlotContext(ra_exe_unit.target_exprs, target_groupby_indices);
      break;
    }
    default:
      UNREACHABLE() << "Unknown query type";
  }

  return std::make_unique<QueryMemoryDescriptor>(
      executor,
      ra_exe_unit,
      query_infos,
      allow_multifrag,
      keyless_hash,
      interleaved_bins_on_gpu,
      idx_target_as_key,
      actual_col_range_info,
      col_slot_context,
      group_col_widths,
      group_col_compact_width,
      target_groupby_indices,
      g_enable_result_reduction_pipeline
          ? translated_groupby_nulls(
                ra_exe_unit, query_infos, col_range_info, group_col_widths, executor)
          : std::vector<int64_t>{},
      entry_count,
      approx_quantile_descriptors,
      nmode_targets,
      count_distinct_descriptors,
      sort_on_gpu_hint && !wide_targets,
      output_columnar,
      render_info && render_info->isInSitu(),
      must_use_baseline_sort,
      streaming_top_n,
      threads_can_reuse_group_by_buffers);
}

namespace {
template <SQLAgg... agg_types>
bool any_of(std::vector<Analyzer::Expr*> const& target_exprs) {
  return boost::algorithm::any_of(target_exprs, [=](Analyzer::Expr const* expr) {
    auto const* const agg = dynamic_cast<Analyzer::AggExpr const*>(expr);
    return agg && (... || (agg_types == agg->get_aggtype()));
  });
}
}  // namespace

QueryMemoryDescriptor::QueryMemoryDescriptor(
    const Executor* executor,
    const RelAlgExecutionUnit& ra_exe_unit,
    const std::vector<InputTableInfo>& query_infos,
    const bool allow_multifrag,
    const bool keyless_hash,
    const bool interleaved_bins_on_gpu,
    const int32_t idx_target_as_key,
    const ColRangeInfo& col_range_info,
    const ColSlotContext& col_slot_context,
    const std::vector<int8_t>& group_col_widths,
    const int8_t group_col_compact_width,
    const std::vector<int64_t>& target_groupby_indices,
    const std::vector<int64_t>& group_col_translated_nulls,
    const size_t entry_count,
    const ApproxQuantileDescriptors& approx_quantile_descriptors,
    const size_t nmode_targets,
    const CountDistinctDescriptors count_distinct_descriptors,
    const bool sort_on_gpu_hint,
    const bool output_columnar_hint,
    const bool render_output,
    const bool must_use_baseline_sort,
    const bool use_streaming_top_n,
    const bool threads_can_reuse_group_by_buffers)
    : executor_(executor)
    , allow_multifrag_(allow_multifrag)
    , query_desc_type_(col_range_info.hash_type_)
    , keyless_hash_(keyless_hash)
    , interleaved_bins_on_gpu_(interleaved_bins_on_gpu)
    , idx_target_as_key_(idx_target_as_key)
    , group_col_widths_(group_col_widths)
    , group_col_compact_width_(group_col_compact_width)
    , target_groupby_indices_(target_groupby_indices)
    , group_col_translated_nulls_(group_col_translated_nulls)
    , entry_count_(entry_count)
    , min_val_(col_range_info.min)
    , max_val_(col_range_info.max)
    , bucket_(col_range_info.bucket)
    , has_nulls_(col_range_info.has_nulls)
    , approx_quantile_descriptors_(approx_quantile_descriptors)
    , nmode_targets_(nmode_targets)
    , count_distinct_descriptors_(count_distinct_descriptors)
    , output_columnar_(false)
    , render_output_(render_output)
    , must_use_baseline_sort_(must_use_baseline_sort)
    , use_streaming_top_n_(use_streaming_top_n)
    , threads_can_reuse_group_by_buffers_(threads_can_reuse_group_by_buffers)
    , force_4byte_float_(false)
    , gpu_shared_mem_used_(false)
    , col_slot_context_(col_slot_context)
    , num_available_threads_(cpu_threads()) {
  CHECK(!(query_desc_type_ == QueryDescriptionType::TableFunction));
  col_slot_context_.setAllUnsetSlotsPaddedSize(8);
  col_slot_context_.validate();

  sort_on_gpu_ = sort_on_gpu_hint && canOutputColumnar() && !keyless_hash_;
  if (sort_on_gpu_) {
    CHECK(!ra_exe_unit.use_bump_allocator);
    output_columnar_ = true;
  } else {
    switch (query_desc_type_) {
      case QueryDescriptionType::Projection:
        output_columnar_ = output_columnar_hint;
        break;
      case QueryDescriptionType::GroupByPerfectHash:
        output_columnar_ = output_columnar_hint &&
                           QueryMemoryDescriptor::countDescriptorsLogicallyEmpty(
                               count_distinct_descriptors_) &&
                           !any_of<kAPPROX_QUANTILE, kMODE>(ra_exe_unit.target_exprs);
        break;
      case QueryDescriptionType::GroupByBaselineHash:
        output_columnar_ = output_columnar_hint;
        break;
      case QueryDescriptionType::NonGroupedAggregate:
        output_columnar_ = output_columnar_hint &&
                           QueryMemoryDescriptor::countDescriptorsLogicallyEmpty(
                               count_distinct_descriptors_) &&
                           !any_of<kAPPROX_QUANTILE, kMODE>(ra_exe_unit.target_exprs);
        break;
      default:
        output_columnar_ = false;
        break;
    }
  }

  if (isLogicalSizedColumnsAllowed()) {
    // TODO(adb): Ensure fixed size buffer allocations are correct with all logical column
    // sizes
    CHECK(!ra_exe_unit.use_bump_allocator);
    col_slot_context_.setAllSlotsPaddedSizeToLogicalSize();
    col_slot_context_.validate();
  }

#ifdef HAVE_CUDA
  // Check Streaming Top N heap usage, bail if > max slab size, CUDA ONLY
  if (use_streaming_top_n_ && executor->getDataMgr()->gpusPresent()) {
    const auto thread_count = executor->blockSize() * executor->gridSize();
    const auto total_buff_size =
        streaming_top_n::get_heap_size(getRowSize(), getEntryCount(), thread_count);
    if (total_buff_size > executor_->maxGpuSlabSize()) {
      throw StreamingTopNOOM(total_buff_size);
    }
  }
#endif
}

QueryMemoryDescriptor::QueryMemoryDescriptor()
    : executor_(nullptr)
    , allow_multifrag_(false)
    , query_desc_type_(QueryDescriptionType::Projection)
    , keyless_hash_(false)
    , interleaved_bins_on_gpu_(false)
    , idx_target_as_key_(0)
    , group_col_compact_width_(0)
    , entry_count_(0)
    , min_val_(0)
    , max_val_(0)
    , bucket_(0)
    , has_nulls_(false)
    , sort_on_gpu_(false)
    , output_columnar_(false)
    , render_output_(false)
    , must_use_baseline_sort_(false)
    , use_streaming_top_n_(false)
    , threads_can_reuse_group_by_buffers_(false)
    , force_4byte_float_(false)
    , gpu_shared_mem_used_(false) {}

QueryMemoryDescriptor::QueryMemoryDescriptor(const Executor* executor,
                                             const size_t entry_count,
                                             const QueryDescriptionType query_desc_type)
    : executor_(executor)
    , allow_multifrag_(false)
    , query_desc_type_(query_desc_type)
    , keyless_hash_(false)
    , interleaved_bins_on_gpu_(false)
    , idx_target_as_key_(0)
    , group_col_compact_width_(0)
    , entry_count_(entry_count)
    , min_val_(0)
    , max_val_(0)
    , bucket_(0)
    , has_nulls_(false)
    , sort_on_gpu_(false)
    , output_columnar_(false)
    , render_output_(false)
    , must_use_baseline_sort_(false)
    , use_streaming_top_n_(false)
    , threads_can_reuse_group_by_buffers_(false)
    , force_4byte_float_(false)
    , gpu_shared_mem_used_(false)
    , num_available_threads_(cpu_threads()) {
  if (query_desc_type == QueryDescriptionType::TableFunction) {
    // Table functions output columns are always columnar
    output_columnar_ = true;
  }
}

QueryMemoryDescriptor::QueryMemoryDescriptor(const QueryDescriptionType query_desc_type,
                                             const int64_t min_val,
                                             const int64_t max_val,
                                             const bool has_nulls,
                                             const std::vector<int8_t>& group_col_widths)
    : executor_(nullptr)
    , allow_multifrag_(false)
    , query_desc_type_(query_desc_type)
    , keyless_hash_(false)
    , interleaved_bins_on_gpu_(false)
    , idx_target_as_key_(0)
    , group_col_widths_(group_col_widths)
    , group_col_compact_width_(0)
    , entry_count_(0)
    , min_val_(min_val)
    , max_val_(max_val)
    , bucket_(0)
    , has_nulls_(false)
    , sort_on_gpu_(false)
    , output_columnar_(false)
    , render_output_(false)
    , must_use_baseline_sort_(false)
    , use_streaming_top_n_(false)
    , threads_can_reuse_group_by_buffers_(false)
    , force_4byte_float_(false)
    , gpu_shared_mem_used_(false)
    , num_available_threads_(cpu_threads()) {}

QueryMemoryDescriptor::QueryMemoryDescriptor(
    const TResultSetBufferDescriptor& thrift_query_mem_desc)
    : executor_(nullptr)
    , allow_multifrag_(false)
    , interleaved_bins_on_gpu_(false)
    , has_nulls_(false)
    , sort_on_gpu_(false)
    , output_columnar_(false)
    , render_output_(false)
    , must_use_baseline_sort_(false)
    , use_streaming_top_n_(false)
    , threads_can_reuse_group_by_buffers_(false)
    , num_available_threads_(cpu_threads()) {
  // TODO(adb): serialize use_streaming_top_n_ state
  query_desc_type_ = ThriftSerializers::layout_from_thrift(thrift_query_mem_desc.layout);

  keyless_hash_ = thrift_query_mem_desc.keyless;
  entry_count_ = thrift_query_mem_desc.entry_count;
  idx_target_as_key_ = thrift_query_mem_desc.idx_target_as_key;
  min_val_ = thrift_query_mem_desc.min_val;
  max_val_ = thrift_query_mem_desc.max_val;
  bucket_ = thrift_query_mem_desc.bucket;
  force_4byte_float_ = thrift_query_mem_desc.force_4byte_float;
  // shared mem setting init. is based on the assumption that all nodes have same GPU
  // architecture
  gpu_shared_mem_used_ = thrift_query_mem_desc.gpu_shared_mem_used;

  for (const auto group_col_width : thrift_query_mem_desc.group_col_widths) {
    group_col_widths_.push_back(group_col_width);
  }

  group_col_compact_width_ = thrift_query_mem_desc.key_bytewidth;

  col_slot_context_ = ColSlotContext(thrift_query_mem_desc.col_slot_context);

  for (const auto target_groupby_index : thrift_query_mem_desc.target_groupby_indices) {
    target_groupby_indices_.push_back(target_groupby_index);
  }

  for (const auto& thrift_count_distinct_descriptor :
       thrift_query_mem_desc.count_distinct_descriptors) {
    count_distinct_descriptors_.push_back(
        ThriftSerializers::count_distinct_descriptor_from_thrift(
            thrift_count_distinct_descriptor));
  }
}

TResultSetBufferDescriptor QueryMemoryDescriptor::toThrift(
    const QueryMemoryDescriptor& query_mem_desc) {
  TResultSetBufferDescriptor thrift_query_mem_desc;
  thrift_query_mem_desc.layout =
      ThriftSerializers::layout_to_thrift(query_mem_desc.query_desc_type_);
  thrift_query_mem_desc.keyless = query_mem_desc.keyless_hash_;
  thrift_query_mem_desc.entry_count = query_mem_desc.entry_count_;
  thrift_query_mem_desc.idx_target_as_key = query_mem_desc.getTargetIdxForKey();
  thrift_query_mem_desc.min_val = query_mem_desc.min_val_;
  thrift_query_mem_desc.max_val = query_mem_desc.max_val_;
  thrift_query_mem_desc.bucket = query_mem_desc.bucket_;
  thrift_query_mem_desc.force_4byte_float = query_mem_desc.forceFourByteFloat();
  thrift_query_mem_desc.gpu_shared_mem_used = query_mem_desc.gpu_shared_mem_used_;

  for (const auto group_col_width : query_mem_desc.group_col_widths_) {
    thrift_query_mem_desc.group_col_widths.push_back(group_col_width);
  }
  thrift_query_mem_desc.key_bytewidth = query_mem_desc.group_col_compact_width_;

  thrift_query_mem_desc.col_slot_context =
      ColSlotContext::toThrift(query_mem_desc.col_slot_context_);

  for (const auto target_groupby_index : query_mem_desc.target_groupby_indices_) {
    thrift_query_mem_desc.target_groupby_indices.push_back(target_groupby_index);
  }

  for (const auto& count_distinct_descriptor :
       query_mem_desc.count_distinct_descriptors_) {
    thrift_query_mem_desc.count_distinct_descriptors.push_back(
        ThriftSerializers::count_distinct_descriptor_to_thrift(
            count_distinct_descriptor));
  }

  return thrift_query_mem_desc;
}

bool QueryMemoryDescriptor::operator==(const QueryMemoryDescriptor& other) const {
  // Note that this method does not check ptr reference members (e.g. executor_) or
  // entry_count_
  if (query_desc_type_ != other.query_desc_type_) {
    return false;
  }
  if (keyless_hash_ != other.keyless_hash_) {
    return false;
  }
  if (interleaved_bins_on_gpu_ != other.interleaved_bins_on_gpu_) {
    return false;
  }
  if (idx_target_as_key_ != other.idx_target_as_key_) {
    return false;
  }
  if (force_4byte_float_ != other.force_4byte_float_) {
    return false;
  }
  if (gpu_shared_mem_used_ != other.gpu_shared_mem_used_) {
    return false;
  }
  if (group_col_widths_ != other.group_col_widths_) {
    return false;
  }
  if (group_col_compact_width_ != other.group_col_compact_width_) {
    return false;
  }
  if (target_groupby_indices_ != other.target_groupby_indices_) {
    return false;
  }
  if (group_col_translated_nulls_ != other.group_col_translated_nulls_) {
    return false;
  }
  if (min_val_ != other.min_val_) {
    return false;
  }
  if (max_val_ != other.max_val_) {
    return false;
  }
  if (bucket_ != other.bucket_) {
    return false;
  }
  if (has_nulls_ != other.has_nulls_) {
    return false;
  }
  if (count_distinct_descriptors_.size() != other.count_distinct_descriptors_.size()) {
    return false;
  } else {
    // Count distinct descriptors can legitimately differ in device only.
    for (size_t i = 0; i < count_distinct_descriptors_.size(); ++i) {
      auto ref_count_distinct_desc = other.count_distinct_descriptors_[i];
      auto count_distinct_desc = count_distinct_descriptors_[i];
      count_distinct_desc.device_type = ref_count_distinct_desc.device_type;
      if (ref_count_distinct_desc != count_distinct_desc) {
        return false;
      }
    }
  }
  if (sort_on_gpu_ != other.sort_on_gpu_) {
    return false;
  }
  if (output_columnar_ != other.output_columnar_) {
    return false;
  }
  if (col_slot_context_ != other.col_slot_context_) {
    return false;
  }
  if (threads_can_reuse_group_by_buffers_ != other.threads_can_reuse_group_by_buffers_) {
    return false;
  }
  return true;
}

std::unique_ptr<QueryExecutionContext> QueryMemoryDescriptor::getQueryExecutionContext(
    const RelAlgExecutionUnit& ra_exe_unit,
    const Executor* executor,
    const ExecutorDeviceType device_type,
    const ExecutorDispatchMode dispatch_mode,
    const int device_id,
    const shared::TableKey& outer_table_key,
    const int64_t num_rows,
    const std::vector<std::vector<const int8_t*>>& col_buffers,
    const ColumnBufferLayouts& col_buffer_layouts,
    const std::vector<std::vector<const int64_t*>>& selected_rowids,
    const std::vector<std::vector<uint64_t>>& frag_offsets,
    std::shared_ptr<RowSetMemoryOwner> row_set_mem_owner,
    const bool output_columnar,
    const bool sort_on_gpu,
    const size_t thread_idx,
    RenderInfo* render_info,
    const bool allow_runtime_query_interrupt,
    const bool defer_gpu_result_cpu_materialization) const {
  auto timer = DEBUG_TIMER(__func__);
  if (frag_offsets.empty()) {
    return nullptr;
  }
  return std::unique_ptr<QueryExecutionContext>(
      new QueryExecutionContext(ra_exe_unit,
                                *this,
                                executor,
                                device_type,
                                dispatch_mode,
                                device_id,
                                outer_table_key,
                                num_rows,
                                col_buffers,
                                col_buffer_layouts,
                                selected_rowids,
                                frag_offsets,
                                row_set_mem_owner,
                                output_columnar,
                                sort_on_gpu,
                                thread_idx,
                                render_info,
                                allow_runtime_query_interrupt,
                                defer_gpu_result_cpu_materialization));
}

int8_t QueryMemoryDescriptor::pick_target_compact_width(
    const RelAlgExecutionUnit& ra_exe_unit,
    const std::vector<InputTableInfo>& query_infos,
    const int8_t crt_min_byte_width) {
  if (g_bigint_count) {
    return sizeof(int64_t);
  }
  int8_t compact_width{0};
  auto col_it = ra_exe_unit.input_col_descs.begin();
  auto const end = ra_exe_unit.input_col_descs.end();
  int unnest_array_col_id{std::numeric_limits<int>::min()};
  for (const auto& groupby_expr : ra_exe_unit.groupby_exprs) {
    const auto uoper = dynamic_cast<Analyzer::UOper*>(groupby_expr.get());
    if (uoper && uoper->get_optype() == kUNNEST) {
      const auto& arg_ti = uoper->get_operand()->get_type_info();
      CHECK(arg_ti.is_array());
      const auto& elem_ti = arg_ti.get_elem_type();
      if (elem_ti.is_string() && elem_ti.get_compression() == kENCODING_DICT) {
        unnest_array_col_id = (*col_it)->getColId();
      } else {
        compact_width = crt_min_byte_width;
        break;
      }
    }
    if (col_it != end) {
      ++col_it;
    }
  }
  if (!compact_width &&
      (ra_exe_unit.groupby_exprs.size() != 1 || !ra_exe_unit.groupby_exprs.front())) {
    compact_width = crt_min_byte_width;
  }
  if (!compact_width) {
    col_it = ra_exe_unit.input_col_descs.begin();
    std::advance(col_it, ra_exe_unit.groupby_exprs.size());
    for (const auto target : ra_exe_unit.target_exprs) {
      const auto& ti = target->get_type_info();
      const auto agg = dynamic_cast<const Analyzer::AggExpr*>(target);
      if (agg && agg->get_arg()) {
        compact_width = crt_min_byte_width;
        break;
      }

      if (agg) {
        CHECK_EQ(kCOUNT, agg->get_aggtype());
        CHECK(!agg->get_is_distinct());
        if (col_it != end) {
          ++col_it;
        }
        continue;
      }

      if (is_int_and_no_bigger_than(ti, 4) ||
          (ti.is_string() && ti.get_compression() == kENCODING_DICT)) {
        if (col_it != end) {
          ++col_it;
        }
        continue;
      }

      const auto uoper = dynamic_cast<Analyzer::UOper*>(target);
      if (uoper && uoper->get_optype() == kUNNEST &&
          (*col_it)->getColId() == unnest_array_col_id) {
        const auto arg_ti = uoper->get_operand()->get_type_info();
        CHECK(arg_ti.is_array());
        const auto& elem_ti = arg_ti.get_elem_type();
        if (elem_ti.is_string() && elem_ti.get_compression() == kENCODING_DICT) {
          if (col_it != end) {
            ++col_it;
          }
          continue;
        }
      }

      compact_width = crt_min_byte_width;
      break;
    }
  }
  if (!compact_width) {
    size_t total_tuples{0};
    for (const auto& qi : query_infos) {
      total_tuples += qi.info.getNumTuples();
    }
    return total_tuples <= static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
                   unnest_array_col_id != std::numeric_limits<int>::min()
               ? 4
               : crt_min_byte_width;
  } else {
    // TODO(miyu): relax this condition to allow more cases just w/o padding
    for (auto wid : get_col_byte_widths(ra_exe_unit.target_exprs)) {
      compact_width = std::max(compact_width, wid);
    }
    return compact_width;
  }
}

size_t QueryMemoryDescriptor::getColsSize() const {
  return col_slot_context_.getAllSlotsAlignedPaddedSize();
}

size_t QueryMemoryDescriptor::getRowSize() const {
  CHECK(!output_columnar_);
  size_t total_bytes{0};
  if (keyless_hash_) {
    // ignore, there's no group column in the output buffer
    CHECK(query_desc_type_ == QueryDescriptionType::GroupByPerfectHash);
  } else {
    total_bytes += group_col_widths_.size() * getEffectiveKeyWidth();
    total_bytes = align_to_int64(total_bytes);
  }
  total_bytes += getColsSize();
  return align_to_int64(total_bytes);
}

size_t QueryMemoryDescriptor::getWarpCount() const {
  return (interleaved_bins_on_gpu_ ? executor_->warpSize() : 1);
}

size_t QueryMemoryDescriptor::getCompactByteWidth() const {
  return col_slot_context_.getCompactByteWidth();
}

/**
 * Returns the maximum total number of bytes (including required paddings) to store
 * all non-lazy columns' results for columnar cases.
 *
 */
size_t QueryMemoryDescriptor::getTotalBytesOfColumnarBuffers() const {
  CHECK(output_columnar_);
  return col_slot_context_.getTotalBytesOfColumnarBuffers(entry_count_);
}

/**
 * This is a helper function that returns the total number of bytes (including
 * required paddings) to store all non-lazy columns' results for columnar cases.
 */
size_t QueryMemoryDescriptor::getTotalBytesOfColumnarBuffers(
    const size_t num_entries_per_column) const {
  return col_slot_context_.getTotalBytesOfColumnarBuffers(num_entries_per_column);
}

/**
 * Returns the effective total number of bytes from columnar projections, which
 * includes 1) total number of bytes used to store all non-lazy columns 2) total
 * number of bytes used to store row indices (for lazy fetches, etc.)
 *
 * NOTE: this function does not represent the buffer sizes dedicated for the results,
 * but the required memory to fill all valid results into a compact new buffer (with
 * no holes in it)
 */
size_t QueryMemoryDescriptor::getTotalBytesOfColumnarProjections(
    const size_t projection_count) const {
  constexpr size_t row_index_width = sizeof(int64_t);
  return getTotalBytesOfColumnarBuffers(projection_count) +
         row_index_width * projection_count;
}

size_t QueryMemoryDescriptor::getColOnlyOffInBytes(const size_t col_idx) const {
  return col_slot_context_.getColOnlyOffInBytes(col_idx);
}

/*
 * Returns the memory offset in bytes for a specific agg column in the output
 * memory buffer. Depending on the query type, there may be some extra portion
 * of memory prepended at the beginning of the buffer. A brief description of
 * the memory layout is as follows:
 * 1. projections: index column (64bit) + all target columns
 * 2. group by: all group columns (64-bit each) + all agg columns
 * 2a. if keyless, there is no prepending group column stored at the beginning
 */
size_t QueryMemoryDescriptor::getColOffInBytes(const size_t col_idx) const {
  const auto warp_count = getWarpCount();
  if (output_columnar_) {
    CHECK_EQ(size_t(1), warp_count);
    size_t offset{0};
    if (!keyless_hash_) {
      offset += getPrependedGroupBufferSizeInBytes();
    }
    if (query_desc_type_ == QueryDescriptionType::TableFunction) {
      for (size_t index = 0; index < col_idx; ++index) {
        int8_t column_width = getPaddedSlotWidthBytes(index);
        if (column_width > 0) {
          offset += align_to_int64(column_width * entry_count_);
        } else {
          int64_t flatbuffer_size = getFlatBufferSize(index);
          CHECK_GT(flatbuffer_size, 0);
          offset += align_to_int64(flatbuffer_size);
        }
      }
    } else {
      for (size_t index = 0; index < col_idx; ++index) {
        offset += align_to_int64(getPaddedSlotWidthBytes(index) * entry_count_);
      }
    }
    return offset;
  }

  size_t offset{0};
  if (keyless_hash_) {
    // ignore, there's no group column in the output buffer
    CHECK(query_desc_type_ == QueryDescriptionType::GroupByPerfectHash);
  } else {
    offset += group_col_widths_.size() * getEffectiveKeyWidth();
    offset = align_to_int64(offset);
  }
  offset += getColOnlyOffInBytes(col_idx);
  return offset;
}

int64_t QueryMemoryDescriptor::getPaddedSlotBufferSize(const size_t slot_idx) const {
  if (checkSlotUsesFlatBufferFormat(slot_idx)) {
    return align_to_int64(getFlatBufferSize(slot_idx));
  }
  int8_t column_width = getPaddedSlotWidthBytes(slot_idx);
  return align_to_int64(column_width * entry_count_);
}

/*
 * Returns the memory offset for a particular group column in the prepended group
 * columns portion of the memory.
 */
size_t QueryMemoryDescriptor::getPrependedGroupColOffInBytes(
    const size_t group_idx) const {
  CHECK(output_columnar_);
  CHECK(group_idx < getGroupbyColCount());
  size_t offset{0};
  for (size_t col_idx = 0; col_idx < group_idx; col_idx++) {
    // TODO(Saman): relax that int64_bit part immediately
    offset += align_to_int64(
        std::max(groupColWidth(col_idx), static_cast<int8_t>(sizeof(int64_t))) *
        getEntryCount());
  }
  return offset;
}

/*
 * Returns total amount of memory prepended at the beginning of the output memory
 * buffer.
 */
size_t QueryMemoryDescriptor::getPrependedGroupBufferSizeInBytes() const {
  CHECK(output_columnar_);
  size_t buffer_size{0};
  for (size_t group_idx = 0; group_idx < getGroupbyColCount(); group_idx++) {
    buffer_size += align_to_int64(
        std::max(groupColWidth(group_idx), static_cast<int8_t>(sizeof(int64_t))) *
        getEntryCount());
  }
  return buffer_size;
}

size_t QueryMemoryDescriptor::getColOffInBytesInNextBin(const size_t col_idx) const {
  auto warp_count = getWarpCount();
  if (output_columnar_) {
    CHECK_EQ(size_t(1), group_col_widths_.size());
    CHECK_EQ(size_t(1), warp_count);
    return getPaddedSlotWidthBytes(col_idx);
  }

  return warp_count * getRowSize();
}

size_t QueryMemoryDescriptor::getNextColOffInBytes(const int8_t* col_ptr,
                                                   const size_t bin,
                                                   const size_t col_idx) const {
  CHECK(!output_columnar_ || bin < entry_count_);
  size_t offset{0};
  auto warp_count = getWarpCount();
  const auto chosen_bytes = getPaddedSlotWidthBytes(col_idx);
  const auto total_slot_count = getSlotCount();
  if (col_idx + 1 == total_slot_count) {
    if (output_columnar_) {
      return (entry_count_ - bin) * chosen_bytes;
    } else {
      return static_cast<size_t>(align_to_int64(col_ptr + chosen_bytes) - col_ptr);
    }
  }

  const auto next_chosen_bytes = getPaddedSlotWidthBytes(col_idx + 1);
  if (output_columnar_) {
    CHECK_EQ(size_t(1), group_col_widths_.size());
    CHECK_EQ(size_t(1), warp_count);

    offset = align_to_int64(entry_count_ * chosen_bytes);

    offset += bin * (next_chosen_bytes - chosen_bytes);
    return offset;
  }

  if (next_chosen_bytes == sizeof(int64_t)) {
    return static_cast<size_t>(align_to_int64(col_ptr + chosen_bytes) - col_ptr);
  } else {
    return chosen_bytes;
  }
}

size_t QueryMemoryDescriptor::getNextColOffInBytesRowOnly(const int8_t* col_ptr,
                                                          const size_t col_idx) const {
  const auto chosen_bytes = getPaddedSlotWidthBytes(col_idx);
  const auto total_slot_count = getSlotCount();
  if (col_idx + 1 == total_slot_count) {
    return static_cast<size_t>(align_to_int64(col_ptr + chosen_bytes) - col_ptr);
  }

  const auto next_chosen_bytes = getPaddedSlotWidthBytes(col_idx + 1);

  if (next_chosen_bytes == sizeof(int64_t)) {
    return static_cast<size_t>(align_to_int64(col_ptr + chosen_bytes) - col_ptr);
  } else {
    return chosen_bytes;
  }
}

size_t QueryMemoryDescriptor::getBufferSizeBytes(
    const RelAlgExecutionUnit& ra_exe_unit,
    const unsigned thread_count,
    const ExecutorDeviceType device_type) const {
  if (use_streaming_top_n_) {
    const size_t n =
        ra_exe_unit.sort_info.offset + ra_exe_unit.sort_info.limit.value_or(0);
    return streaming_top_n::get_heap_size(getRowSize(), n, thread_count);
  }
  return getBufferSizeBytes(device_type, entry_count_);
}

/**
 * Returns total output buffer memory for a layout with entry_count rows.
 * For columnar data, addressing that layout requires a descriptor with the
 * same entry count: this estimate does not change the column offsets.
 *
 * Columnar:
 *  if projection: it returns index buffer + columnar buffer (all non-lazy columns)
 *  if table function: only the columnar buffer
 *  if group by: it returns the amount required for each group column (assumes 64-bit
 * per group) + columnar buffer (all involved agg columns)
 *
 * Row-wise:
 *  returns required memory per row multiplied by number of entries
 */
size_t QueryMemoryDescriptor::getBufferSizeBytes(const ExecutorDeviceType device_type,
                                                 const size_t entry_count) const {
  if (keyless_hash_ && !output_columnar_) {
    CHECK_GE(group_col_widths_.size(), size_t(1));
    const auto row_bytes = align_to_int64(getColsSize());
    const auto bin_count =
        interleavedBins(device_type) ? static_cast<size_t>(executor_->warpSize()) : 1;
    return checked_size_multiply(
        checked_size_multiply(
            bin_count, entry_count, "Keyless ResultSet entry count overflow"),
        row_bytes,
        "Keyless ResultSet buffer size overflow");
  }
  constexpr size_t row_index_width = sizeof(int64_t);
  size_t total_bytes{0};
  if (output_columnar_) {
    switch (query_desc_type_) {
      case QueryDescriptionType::Projection:
        total_bytes = checked_size_add(
            checked_size_multiply(
                row_index_width, entry_count, "Projection ResultSet index size overflow"),
            getTotalBytesOfColumnarBuffers(entry_count),
            "Projection ResultSet buffer size overflow");
        break;
      case QueryDescriptionType::TableFunction:
        total_bytes = getTotalBytesOfColumnarBuffers(entry_count);
        break;
      default:
        total_bytes = checked_size_add(
            checked_size_multiply(
                checked_size_multiply(sizeof(int64_t),
                                      group_col_widths_.size(),
                                      "Columnar ResultSet group key size overflow"),
                entry_count,
                "Columnar ResultSet group key buffer overflow"),
            getTotalBytesOfColumnarBuffers(entry_count),
            "Columnar ResultSet buffer size overflow");
        break;
    }
  } else {
    total_bytes = checked_size_multiply(
        getRowSize(), entry_count, "Row-wise ResultSet buffer size overflow");
  }
  return total_bytes;
}

size_t QueryMemoryDescriptor::getBufferSizeBytes(
    const ExecutorDeviceType device_type) const {
  return getBufferSizeBytes(device_type, entry_count_);
}

size_t QueryMemoryDescriptor::getCountDistinctSetHeapBytes(
    const ExecutorDeviceType device_type) const {
  // The sets are only created for group-by output on CPU; a GPU step with a set-based
  // COUNT(DISTINCT) is retried on CPU (QueryMustRunOnCpu), where it is budgeted anew.
  if (device_type != ExecutorDeviceType::CPU || !isGroupBy()) {
    return 0;
  }
  const size_t set_targets =
      std::count_if(count_distinct_descriptors_.begin(),
                    count_distinct_descriptors_.end(),
                    [](const CountDistinctDescriptor& desc) {
                      return desc.impl_type_ == CountDistinctImplType::UnorderedSet;
                    });
  size_t sets, bytes;
  if (__builtin_mul_overflow(static_cast<size_t>(set_targets), entry_count_, &sets) ||
      __builtin_mul_overflow(sets, kCountDistinctSetHeapBytesPerEntry, &bytes)) {
    throw ExecutorResourceMgr_Namespace::QueryNeedsTooMuchCpuResultMem(
        "The CPU result memory required for set-based COUNT(DISTINCT) exceeds the "
        "addressable byte count.");
  }
  return bytes;
}

void QueryMemoryDescriptor::setOutputColumnar(const bool val) {
  output_columnar_ = val;
  if (isLogicalSizedColumnsAllowed()) {
    col_slot_context_.setAllSlotsPaddedSizeToLogicalSize();
  }
}

/*
 * Indicates the query types that are currently allowed to use the logical
 * sized columns instead of padded sized ones.
 */
bool QueryMemoryDescriptor::isLogicalSizedColumnsAllowed() const {
  // Result sets are serialized using rowwise iterators, so use consistent slot widths
  // for now.
  return output_columnar_ && (query_desc_type_ == QueryDescriptionType::Projection ||
                              query_desc_type_ == QueryDescriptionType::TableFunction);
}

size_t QueryMemoryDescriptor::getBufferColSlotCount() const {
  size_t total_slot_count = col_slot_context_.getSlotCount();

  if (target_groupby_indices_.empty()) {
    return total_slot_count;
  }
  return total_slot_count - std::count_if(target_groupby_indices_.begin(),
                                          target_groupby_indices_.end(),
                                          [](const int64_t i) { return i >= 0; });
}

bool QueryMemoryDescriptor::usesGetGroupValueFast() const {
  return (query_desc_type_ == QueryDescriptionType::GroupByPerfectHash &&
          getGroupbyColCount() == 1);
}

bool QueryMemoryDescriptor::threadsShareMemory() const {
  return query_desc_type_ != QueryDescriptionType::NonGroupedAggregate;
}

// todo (yoonmin) : need to improve the determination logic without using fixed constant
// `kLargeGroupbyEntryCount`, i.e., based on statistics such as histogram of groupby expr,
// table cardinality, and so on
bool QueryMemoryDescriptor::blocksShareMemory() const {
  // todo (yoonmin): remove `executor_->isCPUOnly()` if possible since this is GPU-related
  // logic
  auto const has_count_distinct_op =
      !countDescriptorsLogicallyEmpty(count_distinct_descriptors_);
  if (executor_->isCPUOnly() || render_output_ || isGpuSharedMemoryUsed() ||
      has_count_distinct_op) {
    return true;
  }
  if (query_desc_type_ == QueryDescriptionType::Projection ||
      query_desc_type_ == QueryDescriptionType::TableFunction) {
    return true;
  }
  if (query_desc_type_ == QueryDescriptionType::GroupByBaselineHash) {
    // create a single output buffer that is shared among all CUDA blocks
    // if entry_count is larger than our predefined threshold
    // we expect this entry_count will not cause memory contention even
    // all CUDA blocks concurrently access the shared output buffer
    // if not, let's prepare a dedicated output buffer for each CUDA block
    return many_entries(entry_count_, 0, bucket_, kLargeGroupbyEntryCount);
  }
  if (query_desc_type_ == QueryDescriptionType::GroupByPerfectHash) {
    return getGroupbyColCount() > 1 ||
           many_entries(max_val_, min_val_, bucket_, kLargeGroupbyEntryCount);
  }
  return false;
}

bool QueryMemoryDescriptor::lazyInitGroups(const ExecutorDeviceType device_type) const {
  return device_type == ExecutorDeviceType::GPU && !render_output_ &&
         countDescriptorsLogicallyEmpty(count_distinct_descriptors_) &&
         getNumModeTargets() == 0u;
}

bool QueryMemoryDescriptor::interleavedBins(const ExecutorDeviceType device_type) const {
  return interleaved_bins_on_gpu_ && device_type == ExecutorDeviceType::GPU;
}

// TODO(Saman): an implementation detail, so move this out of QMD
bool QueryMemoryDescriptor::isWarpSyncRequired(
    const ExecutorDeviceType device_type) const {
  if (device_type == ExecutorDeviceType::GPU) {
    return executor_->cudaMgr()->isArchVoltaOrGreaterForAll();
  }
  return false;
}

AggMode* QueryMemoryDescriptor::getAggMode(int64_t const ival) const {
  return executor_->getRowSetMemoryOwner()->getAggMode(ival);
}

size_t QueryMemoryDescriptor::getColCount() const {
  return col_slot_context_.getColCount();
}

size_t QueryMemoryDescriptor::getSlotCount() const {
  return col_slot_context_.getSlotCount();
}

const int8_t QueryMemoryDescriptor::getPaddedSlotWidthBytes(const size_t slot_idx) const {
  return col_slot_context_.getSlotInfo(slot_idx).padded_size;
}

void QueryMemoryDescriptor::setPaddedSlotWidthBytes(const size_t slot_idx,
                                                    const int8_t bytes) {
  col_slot_context_.setPaddedSlotWidthBytes(slot_idx, bytes);
}

const int8_t QueryMemoryDescriptor::getLogicalSlotWidthBytes(
    const size_t slot_idx) const {
  return col_slot_context_.getSlotInfo(slot_idx).logical_size;
}

size_t QueryMemoryDescriptor::getSlotIndexForSingleSlotCol(const size_t col_idx) const {
  const auto& col_slots = col_slot_context_.getSlotsForCol(col_idx);
  CHECK_EQ(col_slots.size(), size_t(1));
  return col_slots.front();
}

void QueryMemoryDescriptor::useConsistentSlotWidthSize(const int8_t slot_width_size) {
  col_slot_context_.setAllSlotsSize(slot_width_size);
}

size_t QueryMemoryDescriptor::getRowWidth() const {
  // Note: Actual row size may include padding (see ResultSetBufferAccessors.h)
  return col_slot_context_.getAllSlotsPaddedSize();
}

int8_t QueryMemoryDescriptor::updateActualMinByteWidth(
    const int8_t actual_min_byte_width) const {
  return col_slot_context_.getMinPaddedByteSize(actual_min_byte_width);
}

void QueryMemoryDescriptor::addColSlotInfo(
    const std::vector<std::tuple<int8_t, int8_t>>& slots_for_col) {
  col_slot_context_.addColumn(slots_for_col);
}

void QueryMemoryDescriptor::addColSlotInfoFlatBuffer(const int64_t flatbuffer_size) {
  col_slot_context_.addColumnFlatBuffer(flatbuffer_size);
}

void QueryMemoryDescriptor::clearSlotInfo() {
  col_slot_context_.clear();
}

void QueryMemoryDescriptor::alignPaddedSlots() {
  col_slot_context_.alignPaddedSlots(sortOnGpu());
}

bool QueryMemoryDescriptor::canOutputColumnar() const {
  return usesGetGroupValueFast() && threadsShareMemory() && blocksShareMemory() &&
         !interleavedBins(ExecutorDeviceType::GPU) &&
         countDescriptorsLogicallyEmpty(count_distinct_descriptors_) &&
         getNumModeTargets() == 0u;
}

std::string QueryMemoryDescriptor::queryDescTypeToString() const {
  switch (query_desc_type_) {
    case QueryDescriptionType::GroupByPerfectHash:
      return "Perfect Hash";
    case QueryDescriptionType::GroupByBaselineHash:
      return "Baseline Hash";
    case QueryDescriptionType::Projection:
      return "Projection";
    case QueryDescriptionType::TableFunction:
      return "Table Function";
    case QueryDescriptionType::NonGroupedAggregate:
      return "Non-grouped Aggregate";
    case QueryDescriptionType::Estimator:
      return "Estimator";
    default:
      UNREACHABLE();
  }
  return "";
}

std::string QueryMemoryDescriptor::toString() const {
  auto str = reductionKey();
  str += "\tAllow Multifrag: " + ::toString(allow_multifrag_) + "\n";
  str += "\tInterleaved Bins on GPU: " + ::toString(interleaved_bins_on_gpu_) + "\n";
  str += "\tBlocks Share Memory: " + ::toString(blocksShareMemory()) + "\n";
  str += "\tThreads Share Memory: " + ::toString(threadsShareMemory()) + "\n";
  str += "\tUses Fast Group Values: " + ::toString(usesGetGroupValueFast()) + "\n";
  str +=
      "\tLazy Init Groups (GPU): " + ::toString(lazyInitGroups(ExecutorDeviceType::GPU)) +
      "\n";
  str += "\tEntry Count: " + std::to_string(entry_count_) + "\n";
  str += "\tMin Val (perfect hash only): " + std::to_string(min_val_) + "\n";
  str += "\tMax Val (perfect hash only): " + std::to_string(max_val_) + "\n";
  str += "\tBucket Val (perfect hash only): " + std::to_string(bucket_) + "\n";
  str += "\tSort on GPU: " + ::toString(sort_on_gpu_) + "\n";
  str += "\tUse Streaming Top N: " + ::toString(use_streaming_top_n_) + "\n";
  str += "\tOutput Columnar: " + ::toString(output_columnar_) + "\n";
  auto const allow_lazy_fetch = executor_->plan_state_
                                    ? executor_->plan_state_->allow_lazy_fetch_
                                    : g_enable_lazy_fetch;
  str += "\tAllow Lazy Fetch: " + ::toString(allow_lazy_fetch) + "\n";
  str += "\tRender Output: " + ::toString(render_output_) + "\n";
  str += "\tUse Baseline Sort: " + ::toString(must_use_baseline_sort_) + "\n";
  return str;
}

std::string QueryMemoryDescriptor::reductionKey() const {
  std::string str;
  str += "Query Memory Descriptor State\n";
  str += "\tQuery Type: " + queryDescTypeToString() + "\n";
  str +=
      "\tKeyless Hash: " + ::toString(keyless_hash_) +
      (keyless_hash_ ? ", target index for key: " + std::to_string(getTargetIdxForKey())
                     : "") +
      "\n";
  str += "\tEffective key width: " + std::to_string(getEffectiveKeyWidth()) + "\n";
  str += "\tNumber of group columns: " + std::to_string(getGroupbyColCount()) + "\n";
  const auto group_indices_size = targetGroupbyIndicesSize();
  if (group_indices_size) {
    std::vector<std::string> group_indices_strings;
    for (size_t target_idx = 0; target_idx < group_indices_size; ++target_idx) {
      group_indices_strings.push_back(std::to_string(getTargetGroupbyIndex(target_idx)));
    }
    str += "\tTarget group by indices: " +
           boost::algorithm::join(group_indices_strings, ",") + "\n";
  }
  if (!group_col_translated_nulls_.empty()) {
    std::vector<std::string> translated_null_strings;
    for (const auto translated_null : group_col_translated_nulls_) {
      translated_null_strings.push_back(std::to_string(translated_null));
    }
    str += "\tTranslated group by nulls: " +
           boost::algorithm::join(translated_null_strings, ",") + "\n";
  }
  str += "\t" + col_slot_context_.toString();
  return str;
}

bool column_stores_dictionary_empty_marker(const TableDescriptor& table,
                                           const ColumnDescriptor& column) {
  if (table.isView || table.is_system_table || column.isVirtualCol ||
      !column.columnType.is_dict_encoded_string() || !column.columnType.get_notnull()) {
    return false;
  }
  if (table.storageType.empty()) {
    return true;
  }
  // These wrappers encode scalar text with StringDictionary::getOrAddBulk,
  // directly or via TypedImportBuffer. Their statistics are not native bounds.
  const auto* foreign = dynamic_cast<const foreign_storage::ForeignTable*>(&table);
  if (!foreign || !foreign->foreign_server) {
    return false;
  }
  using Wrapper = foreign_storage::DataWrapperType;
  const auto& type = foreign->foreign_server->data_wrapper_type;
#ifdef EE_FSI_ODBC
  if (type == Wrapper::ODBC) {
    return true;
  }
#endif
  return type == Wrapper::PARQUET || type == Wrapper::CSV ||
         type == Wrapper::REGEX_PARSER;
}

namespace {
bool is_physical_notnull_dictionary_column(const Analyzer::Expr* target,
                                           const bool native_only) {
  const auto& type = target->get_type_info();
  if (!type.is_dict_encoded_string() || !type.get_notnull()) {
    return false;
  }
  const auto* col = dynamic_cast<const Analyzer::ColumnVar*>(target);
  if (!col || col->get_rte_idx() < 0) {
    return false;
  }
  const auto& key = col->getColumnKey();
  if (key.table_id <= 0 || key.db_id <= 0 || key.column_id <= 0) {
    return false;
  }
  const auto catalog = Catalog_Namespace::SysCatalog::instance().getCatalog(key.db_id);
  const auto* td = catalog ? catalog->getMetadataForTable(key.table_id, false) : nullptr;
  // Foreign scans can use placeholder statistics rather than native chunk bounds.
  if (!td || (native_only && !td->storageType.empty())) {
    return false;
  }
  const auto* cd = catalog->getMetadataForColumn(key.table_id, key.column_id);
  return cd && column_stores_dictionary_empty_marker(*td, *cd) &&
         cd->columnType.get_size() == type.get_size() &&
         cd->columnType.getStringDictKey() == type.getStringDictKey();
}
}  // namespace

bool is_native_notnull_dictionary_column(const Analyzer::Expr* target) {
  return is_physical_notnull_dictionary_column(target, true);
}

std::optional<int32_t> stored_empty_id_for_logical_cast(const Analyzer::UOper* cast,
                                                        const Executor* executor) {
  const auto& to = cast->get_type_info();
  const auto* operand = cast->get_operand();
  const auto& from = operand->get_type_info();
  if (!to.is_dict_encoded_string() || to.get_notnull() ||
      !from.is_dict_encoded_string() ||
      to.getStringDictKey() != from.getStringDictKey() ||
      !is_stored_notnull_dictionary_target(operand, executor)) {
    return std::nullopt;
  }
  return executor->getStringDictionaryProxy(to.getStringDictKey(), true)
      ->getOrAddTransientEmpty();
}

namespace {
bool is_stored_dictionary_target(const Analyzer::Expr* target,
                                 const Executor* executor,
                                 const bool native_only) {
  const auto& type = target->get_type_info();
  if (!type.is_dict_encoded_string() || !type.get_notnull()) {
    return false;
  }
  const auto* col = dynamic_cast<const Analyzer::ColumnVar*>(target);
  if (!col || col->get_rte_idx() < 0) {
    return false;
  }
  const auto& key = col->getColumnKey();
  if (key.table_id >= 0) {
    return executor && is_physical_notnull_dictionary_column(target, native_only);
  }
  const auto* temporaries = executor ? executor->getTemporaryTables() : nullptr;
  if (!temporaries || key.column_id < 0) {
    return false;
  }
  const auto it = temporaries->find(key.table_id);
  if (it == temporaries->end()) {
    return false;
  }
  const auto& targets = it->second->getTargetInfos();
  const auto index = static_cast<size_t>(key.column_id);
  return index < targets.size() && targets[index].is_stored_notnull_dictionary;
}
}  // namespace

bool is_stored_notnull_dictionary_target(const Analyzer::Expr* target,
                                         const Executor* executor) {
  return is_stored_dictionary_target(target, executor, false);
}

std::vector<TargetInfo> target_exprs_to_infos(
    const std::vector<Analyzer::Expr*>& targets,
    const QueryMemoryDescriptor& query_mem_desc) {
  std::vector<TargetInfo> target_infos;
  size_t index = 0;
  for (const auto target_expr : targets) {
    auto target = get_target_info(target_expr, g_bigint_count);
    if (!target.is_agg) {
      // Narrow foreign scan projections expand the physical marker to NULL_INT;
      // do not promise this for a group key backed by foreign range metadata.
      const auto& type = target_expr->get_type_info();
      const bool native_only =
          query_mem_desc.getQueryDescriptionType() != QueryDescriptionType::Projection &&
          type.is_dict_encoded_string() && type.get_size() < type.get_logical_size();
      target.is_stored_notnull_dictionary = is_stored_dictionary_target(
          target_expr, query_mem_desc.getExecutor(), native_only);
    }
    if (query_mem_desc.getQueryDescriptionType() ==
        QueryDescriptionType::NonGroupedAggregate) {
      set_notnull(target, false);
      target.sql_type.set_notnull(false);
    }
    if (target.sql_type.supportsFlatBuffer()) {
      target.sql_type.setUsesFlatBuffer(
          query_mem_desc.checkSlotUsesFlatBufferFormat(index));
    }
    target_infos.push_back(target);
    index++;
  }
  return target_infos;
}

std::optional<size_t> QueryMemoryDescriptor::varlenOutputBufferElemSize() const {
  int64_t buffer_element_size{0};
  for (size_t i = 0; i < col_slot_context_.getSlotCount(); i++) {
    try {
      const auto slot_element_size = col_slot_context_.varlenOutputElementSize(i);
      if (slot_element_size < 0) {
        return std::nullopt;
      }
      buffer_element_size += slot_element_size;
    } catch (...) {
      continue;
    }
  }
  return buffer_element_size;
}

size_t QueryMemoryDescriptor::varlenOutputRowSizeToSlot(const size_t slot_idx) const {
  int64_t buffer_element_size{0};
  CHECK_LT(slot_idx, col_slot_context_.getSlotCount());
  for (size_t i = 0; i < slot_idx; i++) {
    try {
      const auto slot_element_size = col_slot_context_.varlenOutputElementSize(i);
      if (slot_element_size < 0) {
        continue;
      }
      buffer_element_size += slot_element_size;
    } catch (...) {
      continue;
    }
  }
  return buffer_element_size;
}

std::optional<size_t> QueryMemoryDescriptor::getMaxPerDeviceCardinality(
    const RelAlgExecutionUnit& ra_exe_unit) const {
  auto& pdc = ra_exe_unit.per_device_cardinality;
  auto by_cardinality = [](auto& a, auto& b) { return a.second < b.second; };
  auto itr = std::max_element(pdc.begin(), pdc.end(), by_cardinality);
  if (itr != pdc.end() && itr->second > 0) {
    return itr->second;
  }
  return std::nullopt;
}

bool QueryMemoryDescriptor::canUsePerDeviceCardinality(
    const RelAlgExecutionUnit& ra_exe_unit) const {
  // union-query needs to consider the "SUM" of each subquery's result
  if (query_desc_type_ != QueryDescriptionType::Projection ||
      !ra_exe_unit.target_exprs_union.empty()) {
    return false;
  }
  if (g_enable_result_reduction_pipeline) {
    // The pipeline can regroup fragments. Do not reuse a preflight count as a
    // smaller scan limit for an unbounded, sorted or amplifying projection.
    if (!ra_exe_unit.sort_info.limit || !ra_exe_unit.sort_info.order_entries.empty()) {
      return false;
    }
    const bool output_bounded_by_outer_table =
        ra_exe_unit.input_descs.size() == size_t(1) ||
        (!ra_exe_unit.join_quals.empty() &&
         std::all_of(ra_exe_unit.join_quals.begin(),
                     ra_exe_unit.join_quals.end(),
                     [](const auto& join_qual) {
                       return join_qual.type == JoinType::SEMI ||
                              join_qual.type == JoinType::ANTI;
                     }));
    if (!output_bounded_by_outer_table) {
      return false;
    }
  }
  auto is_left_join = [](auto& join_qual) { return join_qual.type == JoinType::LEFT; };
  auto& join_quals = ra_exe_unit.join_quals;
  return !std::any_of(join_quals.begin(), join_quals.end(), is_left_join);
}
