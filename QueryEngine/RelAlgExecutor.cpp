/*
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "QueryEngine/RelAlgExecutor.h"
#include "Catalog/TableConstraints.h"
#include "ConcurrentSumMatch.h"
#include "DataMgr/ForeignStorage/ForeignStorageException.h"
#include "DataMgr/ForeignStorage/FsiChunkUtils.h"
#include "Fragmenter/InsertDataLoader.h"
#include "Parser/ParserNode.h"
#include "QueryEngine/CalciteDeserializerUtils.h"
#include "QueryEngine/CardinalityEstimator.h"
#include "QueryEngine/ColumnFetcher.h"
#include "QueryEngine/CountDistinctRange.h"
#include "QueryEngine/EquiJoinCondition.h"
#include "QueryEngine/ErrorHandling.h"
#include "QueryEngine/ExpressionRewrite.h"
#include "QueryEngine/ExtensionFunctionsBinding.h"
#include "QueryEngine/ExternalExecutor.h"
#include "QueryEngine/FilteredCountCacheKey.h"
#include "QueryEngine/FragmentDispatchPolicy.h"
#include "QueryEngine/FromTableReordering.h"
#include "QueryEngine/GpuOomRetryPolicy.h"
#include "QueryEngine/QueryEngine.h"
#include "QueryEngine/QueryPhysicalInputsCollector.h"
#include "QueryEngine/QueryPlanDagExtractor.h"
#include "QueryEngine/RangeTableIndexVisitor.h"
#include "QueryEngine/RelAlgDag.h"
#include "QueryEngine/RelAlgFilterInputs.h"
#include "QueryEngine/RelAlgOptimizer.h"
#include "QueryEngine/RelAlgTranslator.h"
#include "QueryEngine/RelAlgVisitor.h"
#include "QueryEngine/ResultCacheLayout.h"
#include "QueryEngine/ResultSetBuilder.h"
#include "QueryEngine/RexVisitor.h"
#include "QueryEngine/TableOptimizer.h"
#include "QueryEngine/Visitors/CommonVisitors.h"
#include "QueryEngine/Visitors/RelAlgDagViewer.h"
#include "QueryEngine/WideDecimalAvgPlan.h"
#include "QueryEngine/WideDecimalProject.h"
#include "QueryEngine/WindowContext.h"
#include "Shared/ScalableDecimalOps.h"
#include "Shared/TypedDataAccessors.h"
#include "Shared/measure.h"
#include "Shared/misc.h"
#include "Shared/shard_key.h"

#include <boost/algorithm/cxx11/any_of.hpp>
#include <boost/algorithm/string/predicate.hpp>
#include <boost/range/adaptor/reversed.hpp>

#include <algorithm>
#include <functional>
#include <numeric>
#include <sstream>

bool g_enable_column_level_security{true};
bool g_skip_intermediate_count{true};
bool g_enable_interop{false};
bool g_enable_union{true};  // DEPRECATED
size_t g_estimator_failure_max_groupby_size{256000000};
double g_ndv_groups_estimator_multiplier{1.5};
bool g_columnar_large_projections{true};
size_t g_columnar_large_projections_threshold{1000000};
bool g_force_exact_count_for_approx_count_distinct{false};

extern bool g_enable_watchdog;
extern size_t g_watchdog_none_encoded_string_translation_limit;
extern size_t g_preflight_count_query_threshold;
extern bool g_enable_bump_allocator;
extern size_t g_max_memory_allocation_size;
extern size_t g_default_max_groups_buffer_entry_guess;
extern bool g_enable_system_tables;
extern bool g_enable_result_reduction_pipeline;
extern bool g_enable_gpu_concurrent_sum;
extern bool g_enable_ranked_bitmap_hashjoin;
extern bool g_enable_deferred_lazy_fetch;

namespace {

RegisteredQueryHint get_query_hint_for_work_unit(const RelAlgDag* query_dag,
                                                 const RelAlgNode* body);

std::string outer_fragment_cache_context(const std::vector<size_t>& fragments) {
  if (fragments.empty()) {
    return {};
  }
  auto ids = fragments;
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  std::ostringstream context;
  context << ",outer_fragments=";
  for (const auto id : ids) {
    context << id << ',';
  }
  return context.str();
}

std::string estimator_cache_context(const CompilationOptions& co,
                                    const Executor* executor,
                                    const std::vector<size_t>& outer_fragment_indices) {
  CHECK(executor);
  std::ostringstream context;
  context << "device=" << ::toString(co.device_type)
          << ",reduction_pipeline=" << g_enable_result_reduction_pipeline
          << ",ndv_multiplier=" << std::hexfloat << g_ndv_groups_estimator_multiplier
          << ",estimator_failure_cap=" << g_estimator_failure_max_groupby_size;
  if (co.device_type == ExecutorDeviceType::GPU) {
    context << ",slab=" << executor->maxGpuSlabSize() << ",devices=";
    for (const auto device_id : executor->getAvailableDevicesToProcessQuery()) {
      context << device_id << ',';
    }
  } else {
    context << ",slab=" << executor->maxCpuSlabSize();
  }
  context << outer_fragment_cache_context(outer_fragment_indices);
  return context.str();
}

bool node_is_aggregate(const RelAlgNode* ra) {
  const auto compound = dynamic_cast<const RelCompound*>(ra);
  const auto aggregate = dynamic_cast<const RelAggregate*>(ra);
  return ((compound && compound->isAggregate()) || aggregate);
}

std::unordered_set<PhysicalInput> get_physical_inputs_with_spi_col_id(
    const RelAlgNode* ra) {
  const auto phys_inputs = get_physical_inputs(ra);
  std::unordered_set<PhysicalInput> phys_inputs2;
  for (auto& phi : phys_inputs) {
    const auto catalog = Catalog_Namespace::SysCatalog::instance().getCatalog(phi.db_id);
    CHECK(catalog);
    phys_inputs2.insert(PhysicalInput{
        catalog->getColumnIdBySpi(phi.table_id, phi.col_id), phi.table_id, phi.db_id});
  }
  return phys_inputs2;
}

void set_parallelism_hints(const RelAlgNode& ra_node) {
  std::map<ChunkKey, std::set<foreign_storage::ForeignStorageMgr::ParallelismHint>>
      parallelism_hints_per_table;
  for (const auto& physical_input : get_physical_inputs(&ra_node)) {
    const auto table_id = physical_input.table_id;
    const auto catalog =
        Catalog_Namespace::SysCatalog::instance().getCatalog(physical_input.db_id);
    CHECK(catalog);
    const auto table = catalog->getMetadataForTable(table_id, true);
    if (table && table->storageType == StorageType::FOREIGN_TABLE &&
        !table->is_in_memory_system_table) {
      const auto col_id = catalog->getColumnIdBySpi(table_id, physical_input.col_id);
      const auto col_desc = catalog->getMetadataForColumn(table_id, col_id);
      const auto foreign_table = catalog->getForeignTable(table_id);
      for (const auto& fragment :
           foreign_table->fragmenter->getFragmentsForQuery().fragments) {
        Chunk_NS::Chunk chunk{col_desc};
        ChunkKey chunk_key = {
            physical_input.db_id, table_id, col_id, fragment.fragmentId};

        // do not include chunk hints that are in CPU memory
        if (!chunk.isChunkOnDevice(
                &catalog->getDataMgr(), chunk_key, Data_Namespace::CPU_LEVEL, 0)) {
          parallelism_hints_per_table[{physical_input.db_id, table_id}].insert(
              foreign_storage::ForeignStorageMgr::ParallelismHint{col_id,
                                                                  fragment.fragmentId});
        }
      }
    }
  }
  if (!parallelism_hints_per_table.empty()) {
    auto foreign_storage_mgr = Catalog_Namespace::SysCatalog::instance()
                                   .getDataMgr()
                                   .getPersistentStorageMgr()
                                   ->getForeignStorageMgr();
    CHECK(foreign_storage_mgr);
    foreign_storage_mgr->setParallelismHints(parallelism_hints_per_table);
  }
}

void prepare_string_dictionaries(const RelAlgNode& ra_node) {
  for (const auto [col_id, table_id, db_id] : get_physical_inputs(&ra_node)) {
    const auto catalog = Catalog_Namespace::SysCatalog::instance().getCatalog(db_id);
    CHECK(catalog);
    const auto table = catalog->getMetadataForTable(table_id, false);
    if (table && table->storageType == StorageType::FOREIGN_TABLE) {
      const auto spi_col_id = catalog->getColumnIdBySpi(table_id, col_id);
      foreign_storage::populate_string_dictionary(table_id, spi_col_id, db_id);
    }
  }
}

void validate_max_row_limit(const RelAlgNode& ra_node) {
  for (const auto [col_id, table_id, db_id] : get_physical_inputs(&ra_node)) {
    const auto catalog = Catalog_Namespace::SysCatalog::instance().getCatalog(db_id);
    CHECK(catalog);
    const auto table = catalog->getMetadataForTable(table_id, false);
    if (table && table->isForeignTable()) {
      Catalog_Namespace::SysCatalog::instance().getDataMgr().validateNumRows();
    }
  }
}

void prepare_foreign_table_for_execution(const RelAlgNode& ra_node) {
  // Iterate through ra_node inputs for types that need to be loaded pre-execution
  // If they do not have valid metadata, load them into CPU memory to generate
  // the metadata and leave them ready to be used by the query
  set_parallelism_hints(ra_node);
  prepare_string_dictionaries(ra_node);
  validate_max_row_limit(ra_node);
}

void prepare_for_system_table_execution(const RelAlgNode& ra_node,
                                        const CompilationOptions& co) {
  if (g_enable_system_tables) {
    const auto info_schema_catalog =
        Catalog_Namespace::SysCatalog::instance().getCatalog(shared::kInfoSchemaDbName);
    CHECK(info_schema_catalog);
    std::map<int32_t, std::vector<int32_t>> system_table_columns_by_table_id;
    for (const auto& physical_input : get_physical_inputs(&ra_node)) {
      if (info_schema_catalog->getDatabaseId() != physical_input.db_id) {
        continue;
      }
      const auto table_id = physical_input.table_id;
      const auto table = info_schema_catalog->getMetadataForTable(table_id, false);
      CHECK(table);
      if (table->is_in_memory_system_table) {
        const auto column_id =
            info_schema_catalog->getColumnIdBySpi(table_id, physical_input.col_id);
        system_table_columns_by_table_id[table_id].emplace_back(column_id);
      }
    }
    // Execute on CPU for queries involving system tables
    if (!system_table_columns_by_table_id.empty() &&
        co.device_type != ExecutorDeviceType::CPU) {
      throw QueryMustRunOnCpu();
    }

    for (const auto& [table_id, column_ids] : system_table_columns_by_table_id) {
      // Clear any previously cached data, since system tables depend on point in
      // time data snapshots.
      info_schema_catalog->getDataMgr().deleteChunksWithPrefix(
          ChunkKey{info_schema_catalog->getDatabaseId(), table_id},
          Data_Namespace::CPU_LEVEL);

      // TODO(Misiu): This prefetching can be removed if we can add support for
      // ExpressionRanges to reduce invalid with valid ranges (right now prefetching
      // causes us to fetch the chunks twice).  Right now if we do not prefetch (i.e. if
      // we remove the code below) some nodes will return valid ranges and others will
      // return unknown because they only use placeholder metadata and there is no
      // cross-node range reduction step to combine them.
      const auto td = info_schema_catalog->getMetadataForTable(table_id);
      CHECK(td);
      CHECK(td->fragmenter);
      auto fragment_count = td->fragmenter->getFragmentsForQuery().fragments.size();
      CHECK_LE(fragment_count, static_cast<size_t>(1))
          << "In-memory system tables are expected to have a single fragment.";
      if (fragment_count > 0) {
        for (auto column_id : column_ids) {
          // Prefetch system table chunks in order to force chunk statistics metadata
          // computation.
          const auto cd = info_schema_catalog->getMetadataForColumn(table_id, column_id);
          const ChunkKey chunk_key{
              info_schema_catalog->getDatabaseId(), table_id, column_id, 0};
          Chunk_NS::Chunk::getChunk(cd,
                                    &(info_schema_catalog->getDataMgr()),
                                    chunk_key,
                                    Data_Namespace::CPU_LEVEL,
                                    0,
                                    0,
                                    0);
        }
      }
    }
  }
}

bool has_valid_query_plan_dag(const RelAlgNode* node) {
  return node->getQueryPlanDagHash() != EMPTY_HASHED_PLAN_DAG_KEY;
}

QueryPlanHash get_structural_query_step_cache_key(const RelAlgNode* node) {
  CHECK(node);
  auto hash_value = node->toHash();
  boost::hash_combine(hash_value, "intra-query-structural-result");
  return hash_value;
}

std::vector<QueryPlanHash> get_simple_project_expr_hashes(const RelProject* project) {
  std::vector<QueryPlanHash> target_expr_hashes;
  if (!project || !project->isSimple()) {
    return target_expr_hashes;
  }
  target_expr_hashes.reserve(project->size());
  for (size_t i = 0; i < project->size(); ++i) {
    const auto rex_input = dynamic_cast<const RexInput*>(project->getProjectAt(i));
    CHECK(rex_input);
    target_expr_hashes.push_back(rex_input->toHash());
  }
  return target_expr_hashes;
}

std::vector<TargetMetaInfo> get_project_prefix_targets_meta(
    const RelProject* project,
    const std::vector<TargetMetaInfo>& cached_targets_meta) {
  CHECK_LE(project->size(), cached_targets_meta.size());
  std::vector<TargetMetaInfo> targets_meta;
  targets_meta.reserve(project->size());
  for (size_t i = 0; i < project->size(); ++i) {
    const auto& cached_target_meta = cached_targets_meta[i];
    targets_meta.emplace_back(project->getFieldName(i),
                              cached_target_meta.get_type_info(),
                              cached_target_meta.get_physical_type_info());
  }
  return targets_meta;
}

std::optional<QueryPlanHash> get_compound_projection_prefix_cache_key(
    const RelCompound* compound) {
  if (!compound || compound->isAggregate() || compound->isDeleteViaSelect() ||
      compound->isUpdateViaSelect() || compound->inputCount() == 0) {
    return std::nullopt;
  }

  auto hash_value = typeid(RelCompound).hash_code();
  boost::hash_combine(hash_value, "projection-prefix");
  if (compound->getFilterExpr()) {
    boost::hash_combine(hash_value, "filter");
    boost::hash_combine(hash_value, compound->getFilterExpr()->toHash());
  } else {
    boost::hash_combine(hash_value, "no-filter");
  }
  for (size_t input_idx = 0; input_idx < compound->inputCount(); ++input_idx) {
    boost::hash_combine(hash_value, compound->getInput(input_idx)->toHash());
  }
  return hash_value;
}

std::optional<QueryPlanHash> get_compound_aggregate_prefix_cache_key(
    const RelCompound* compound) {
  if (!compound || !compound->isAggregate() || compound->getGroupByCount() == 0 ||
      compound->inputCount() == 0) {
    return std::nullopt;
  }

  auto hash_value = typeid(RelCompound).hash_code();
  boost::hash_combine(hash_value, "aggregate-prefix");
  boost::hash_combine(hash_value, compound->getGroupByCount());
  if (compound->getFilterExpr()) {
    boost::hash_combine(hash_value, compound->getFilterExpr()->toHash());
  }
  for (size_t group_idx = 0; group_idx < compound->getGroupByCount(); ++group_idx) {
    boost::hash_combine(hash_value, compound->getScalarSource(group_idx)->toHash());
  }
  for (size_t input_idx = 0; input_idx < compound->inputCount(); ++input_idx) {
    boost::hash_combine(hash_value, compound->getInput(input_idx)->toHash());
  }
  return hash_value;
}

std::vector<QueryPlanHash> get_compound_target_expr_hashes(const RelCompound* compound) {
  std::vector<QueryPlanHash> target_expr_hashes;
  target_expr_hashes.reserve(compound->size());
  for (size_t i = 0; i < compound->size(); ++i) {
    target_expr_hashes.push_back(compound->getTargetExpr(i)->toHash());
  }
  return target_expr_hashes;
}

std::vector<TargetMetaInfo> get_compound_prefix_targets_meta(
    const RelCompound* compound,
    const std::vector<TargetMetaInfo>& cached_targets_meta) {
  CHECK_LE(compound->size(), cached_targets_meta.size());
  std::vector<TargetMetaInfo> targets_meta;
  targets_meta.reserve(compound->size());
  for (size_t i = 0; i < compound->size(); ++i) {
    const auto& cached_target_meta = cached_targets_meta[i];
    targets_meta.emplace_back(compound->getFieldName(i),
                              cached_target_meta.get_type_info(),
                              cached_target_meta.get_physical_type_info());
  }
  return targets_meta;
}

}  // namespace

void build_render_targets(RenderInfo& render_info,
                          const std::vector<Analyzer::Expr*>& work_unit_target_exprs,
                          const std::vector<TargetMetaInfo>& targets_meta) {
  CHECK_EQ(work_unit_target_exprs.size(), targets_meta.size());
  render_info.targets.clear();
  for (size_t i = 0; i < targets_meta.size(); ++i) {
    render_info.targets.emplace_back(std::make_shared<Analyzer::TargetEntry>(
        targets_meta[i].get_resname(),
        work_unit_target_exprs[i]->get_shared_ptr(),
        false));
  }
}

bool is_validate_or_explain_query(const ExecutionOptions& eo) {
  return eo.just_validate || eo.just_explain || eo.just_calcite_explain;
}

class RelLeftDeepTreeIdsCollector : public RelAlgVisitor<std::vector<unsigned>> {
 public:
  std::vector<unsigned> visitLeftDeepInnerJoin(
      const RelLeftDeepInnerJoin* left_deep_join_tree) const override {
    return {left_deep_join_tree->getId()};
  }

 protected:
  std::vector<unsigned> aggregateResult(
      const std::vector<unsigned>& aggregate,
      const std::vector<unsigned>& next_result) const override {
    auto result = aggregate;
    std::copy(next_result.begin(), next_result.end(), std::back_inserter(result));
    return result;
  }
};

struct TextEncodingCastCounts {
  size_t text_decoding_casts;
  size_t text_encoding_casts;
  TextEncodingCastCounts() : text_decoding_casts(0UL), text_encoding_casts(0UL) {}
  TextEncodingCastCounts(const size_t text_decoding_casts,
                         const size_t text_encoding_casts)
      : text_decoding_casts(text_decoding_casts)
      , text_encoding_casts(text_encoding_casts) {}
};

class TextEncodingCastCountVisitor : public ScalarExprVisitor<TextEncodingCastCounts> {
 public:
  TextEncodingCastCountVisitor(const bool default_disregard_casts_to_none_encoding)
      : default_disregard_casts_to_none_encoding_(
            default_disregard_casts_to_none_encoding) {}

 protected:
  TextEncodingCastCounts visitUOper(const Analyzer::UOper* u_oper) const override {
    TextEncodingCastCounts result = defaultResult();
    // Save state of input disregard_casts_to_none_encoding_ as child node traversal
    // will reset it
    const bool disregard_casts_to_none_encoding = disregard_casts_to_none_encoding_;
    result = aggregateResult(result, visit(u_oper->get_operand()));
    if (u_oper->get_optype() != kCAST) {
      return result;
    }
    const auto& operand_ti = u_oper->get_operand()->get_type_info();
    const auto& casted_ti = u_oper->get_type_info();
    if (!operand_ti.is_string() && casted_ti.is_dict_encoded_string()) {
      return aggregateResult(result, TextEncodingCastCounts(0UL, 1UL));
    }
    if (!casted_ti.is_string()) {
      return result;
    }
    const bool literals_only = u_oper->get_operand()->get_num_column_vars(true) == 0UL;
    if (literals_only) {
      return result;
    }
    if (operand_ti.is_none_encoded_string() && casted_ti.is_dict_encoded_string()) {
      return aggregateResult(result, TextEncodingCastCounts(0UL, 1UL));
    }
    if (operand_ti.is_dict_encoded_string() && casted_ti.is_none_encoded_string()) {
      if (!disregard_casts_to_none_encoding) {
        return aggregateResult(result, TextEncodingCastCounts(1UL, 0UL));
      } else {
        return result;
      }
    }
    return result;
  }

  TextEncodingCastCounts visitStringOper(
      const Analyzer::StringOper* string_oper) const override {
    TextEncodingCastCounts result = defaultResult();
    if (string_oper->getArity() > 0) {
      result = aggregateResult(result, visit(string_oper->getArg(0)));
    }
    if (string_op_returns_string(string_oper->get_kind()) &&
        string_oper->hasNoneEncodedTextArg()) {
      result = aggregateResult(result, TextEncodingCastCounts(0UL, 1UL));
    }
    return result;
  }

  TextEncodingCastCounts visitBinOper(const Analyzer::BinOper* bin_oper) const override {
    TextEncodingCastCounts result = defaultResult();
    // Currently the join framework handles casts between string types, and
    // casts to none-encoded strings should be considered spurious, except
    // when the join predicate is not a =/<> operator, in which case
    // for both join predicates and all other instances we have to decode
    // to a none-encoded string to do the comparison. The logic below essentially
    // overrides the logic such as to always count none-encoded casts on strings
    // that are children of binary operators other than =/<>
    if (bin_oper->get_optype() != kEQ && bin_oper->get_optype() != kNE) {
      // Override the global override so that join opers don't skip
      // the check when there is an actual cast to none-encoded string
      const auto prev_disregard_casts_to_none_encoding_state =
          disregard_casts_to_none_encoding_;
      const auto left_u_oper =
          dynamic_cast<const Analyzer::UOper*>(bin_oper->get_left_operand());
      if (left_u_oper && left_u_oper->get_optype() == kCAST) {
        disregard_casts_to_none_encoding_ = false;
        result = aggregateResult(result, visitUOper(left_u_oper));
      } else {
        disregard_casts_to_none_encoding_ = prev_disregard_casts_to_none_encoding_state;
        result = aggregateResult(result, visit(bin_oper->get_left_operand()));
      }

      const auto right_u_oper =
          dynamic_cast<const Analyzer::UOper*>(bin_oper->get_left_operand());
      if (right_u_oper && right_u_oper->get_optype() == kCAST) {
        disregard_casts_to_none_encoding_ = false;
        result = aggregateResult(result, visitUOper(right_u_oper));
      } else {
        disregard_casts_to_none_encoding_ = prev_disregard_casts_to_none_encoding_state;
        result = aggregateResult(result, visit(bin_oper->get_right_operand()));
      }
      disregard_casts_to_none_encoding_ = prev_disregard_casts_to_none_encoding_state;
    } else {
      result = aggregateResult(result, visit(bin_oper->get_left_operand()));
      result = aggregateResult(result, visit(bin_oper->get_right_operand()));
    }
    return result;
  }

  TextEncodingCastCounts visitLikeExpr(const Analyzer::LikeExpr* like) const override {
    TextEncodingCastCounts result = defaultResult();
    const auto u_oper = dynamic_cast<const Analyzer::UOper*>(like->get_arg());
    const auto prev_disregard_casts_to_none_encoding_state =
        disregard_casts_to_none_encoding_;
    if (u_oper && u_oper->get_optype() == kCAST) {
      disregard_casts_to_none_encoding_ = true;
      result = aggregateResult(result, visitUOper(u_oper));
      disregard_casts_to_none_encoding_ = prev_disregard_casts_to_none_encoding_state;
    } else {
      result = aggregateResult(result, visit(like->get_arg()));
    }
    result = aggregateResult(result, visit(like->get_like_expr()));
    if (like->get_escape_expr()) {
      result = aggregateResult(result, visit(like->get_escape_expr()));
    }
    return result;
  }

  TextEncodingCastCounts aggregateResult(
      const TextEncodingCastCounts& aggregate,
      const TextEncodingCastCounts& next_result) const override {
    auto result = aggregate;
    result.text_decoding_casts += next_result.text_decoding_casts;
    result.text_encoding_casts += next_result.text_encoding_casts;
    return result;
  }

  void visitBegin() const override {
    disregard_casts_to_none_encoding_ = default_disregard_casts_to_none_encoding_;
  }

  TextEncodingCastCounts defaultResult() const override {
    return TextEncodingCastCounts();
  }

 private:
  mutable bool disregard_casts_to_none_encoding_ = false;
  const bool default_disregard_casts_to_none_encoding_;
};

TextEncodingCastCounts get_text_cast_counts(const RelAlgExecutionUnit& ra_exe_unit) {
  TextEncodingCastCounts cast_counts;

  auto check_node_for_text_casts = [&cast_counts](
                                       const Analyzer::Expr* expr,
                                       const bool disregard_casts_to_none_encoding) {
    if (!expr) {
      return;
    }
    TextEncodingCastCountVisitor visitor(disregard_casts_to_none_encoding);
    const auto this_node_cast_counts = visitor.visit(expr);
    cast_counts.text_encoding_casts += this_node_cast_counts.text_encoding_casts;
    cast_counts.text_decoding_casts += this_node_cast_counts.text_decoding_casts;
  };

  for (const auto& qual : ra_exe_unit.quals) {
    check_node_for_text_casts(qual.get(), false);
  }
  for (const auto& simple_qual : ra_exe_unit.simple_quals) {
    check_node_for_text_casts(simple_qual.get(), false);
  }
  for (const auto& groupby_expr : ra_exe_unit.groupby_exprs) {
    check_node_for_text_casts(groupby_expr.get(), false);
  }
  for (const auto& target_expr : ra_exe_unit.target_exprs) {
    check_node_for_text_casts(target_expr, false);
  }
  for (const auto& join_condition : ra_exe_unit.join_quals) {
    for (const auto& join_qual : join_condition.quals) {
      // We currently need to not count casts to none-encoded strings for join quals,
      // as analyzer will generate these but our join framework disregards them.
      // Some investigation was done on having analyzer issue the correct inter-string
      // dictionary casts, but this actually causes them to get executed and so the same
      // work gets done twice.
      check_node_for_text_casts(join_qual.get(),
                                true /* disregard_casts_to_none_encoding */);
    }
  }
  return cast_counts;
}

namespace {

void check_none_encoded_string_cast_tuple_limit(
    const std::vector<InputTableInfo>& query_infos,
    const RelAlgExecutionUnit& ra_exe_unit) {
  if (!g_enable_watchdog) {
    return;
  }
  auto const tuples_upper_bound =
      std::accumulate(query_infos.cbegin(),
                      query_infos.cend(),
                      size_t(0),
                      [](auto max, auto const& query_info) {
                        return std::max(max, query_info.info.getNumTuples());
                      });
  if (tuples_upper_bound <= g_watchdog_none_encoded_string_translation_limit) {
    return;
  }

  const auto& text_cast_counts = get_text_cast_counts(ra_exe_unit);
  const bool has_text_casts =
      text_cast_counts.text_decoding_casts + text_cast_counts.text_encoding_casts > 0UL;

  if (!has_text_casts) {
    return;
  }
  std::ostringstream oss;
  oss << "Query requires one or more casts between none-encoded and dictionary-encoded "
      << "strings, and the estimated table size (" << tuples_upper_bound << " rows) "
      << "exceeds the configured watchdog none-encoded string translation limit of "
      << g_watchdog_none_encoded_string_translation_limit << " rows.";
  throw std::runtime_error(oss.str());
}

}  // namespace

bool RelAlgExecutor::canUseResultsetCache(const ExecutionOptions& eo) const {
  auto validate_or_explain_query = is_validate_or_explain_query(eo);
  auto query_for_partial_outer_frag = !eo.outer_fragment_indices.empty();
  return g_enable_data_recycler && g_use_query_resultset_cache &&
         !validate_or_explain_query && !hasStepForUnion() &&
         !query_for_partial_outer_frag;
}

void RelAlgExecutor::addTemporaryTable(const int node_id,
                                       const ResultSetPtr& result,
                                       const RelAlgNode* source_node) {
  CHECK(result);
  CHECK_LT(node_id, 0);
  const auto inserted = temporary_tables_.emplace(node_id, result).second;
  CHECK(inserted) << "Failed to add temporary table (node_id: " << node_id << ")";
  if (source_node) {
    const auto needs_join_source = [&] {
      // Foreign dictionary ids need scan provenance. A stored slot type alone
      // also cannot describe, for example, both sides of a logical coercion.
      const auto& meta = source_node->getOutputMetainfo();
      const bool same_owner =
          result->getRowSetMemOwner() &&
          result->getRowSetMemOwner() == executor_->getRowSetMemoryOwner();
      for (size_t i = 0; i < result->colCount(); ++i) {
        const auto stored = result->getColType(i);
        if ((!same_owner && stored.is_dict_encoded_string()) ||
            (i < meta.size() && (meta[i].get_type_info() != stored ||
                                 meta[i].get_physical_type_info() != stored))) {
          return true;
        }
      }
      return false;
    };
    if (g_enable_result_reduction_pipeline || g_enable_ranked_bitmap_hashjoin ||
        needs_join_source()) {
      auto snapshot = source_node->deepCopy();
      CHECK(snapshot);
      snapshot->clearContextData();
      CHECK(temporary_table_source_nodes_.emplace(node_id, std::move(snapshot)).second);
    }
    CHECK(temporary_table_source_info_
              .emplace(node_id,
                       TemporaryTableSourceInfo{source_node->toHash(),
                                                source_node->getQueryPlanDagHash(),
                                                get_physical_table_inputs(source_node)})
              .second);
  }
  VLOG(1) << "Add temporary table (node_id: " << node_id << ")";
}

void RelAlgExecutor::eraseFromTemporaryTables(const int node_id) {
  if (temporary_tables_.erase(node_id)) {
    temporary_table_source_nodes_.erase(node_id);
    temporary_table_source_info_.erase(node_id);
    VLOG(1) << "Erase temporary table (node_id: " << node_id << ")";
  }
}

void RelAlgExecutor::addTemporaryTableSourceNodes(
    TableIdToNodeMap& table_id_to_node_map) const {
  for (const auto& [node_id, source_node] : temporary_table_source_nodes_) {
    if (source_node) {
      table_id_to_node_map.insert_or_assign(shared::TableKey{0, -node_id},
                                            source_node.get());
    }
  }
}

size_t RelAlgExecutor::getOuterFragmentCount(const CompilationOptions& co,
                                             const ExecutionOptions& eo) {
  if (eo.find_push_down_candidates) {
    return 0;
  }

  if (eo.just_explain) {
    return 0;
  }

  CHECK(query_dag_);

  query_dag_->resetQueryExecutionState();
  const auto& ra = query_dag_->getRootNode();

  auto lock = executor_->acquireExecuteMutex();
  ScopeGuard finish_query = [this] { cleanupPostExecution(); };
  setupCaching(&ra);

  auto ed_seq = RaExecutionSequence(&ra, executor_, eo.just_validate);

  if (!getSubqueries().empty()) {
    return 0;
  }

  CHECK(!ed_seq.empty());
  if (ed_seq.size() > 1) {
    return 0;
  }

  decltype(temporary_tables_)().swap(temporary_tables_);
  temporary_table_source_nodes_.clear();
  temporary_table_source_info_.clear();
  decltype(target_exprs_owned_)().swap(target_exprs_owned_);
  executor_->temporary_tables_ = &temporary_tables_;

  auto exec_desc_ptr = ed_seq.getDescriptor(0);
  CHECK(exec_desc_ptr);
  auto& exec_desc = *exec_desc_ptr;
  const auto body = exec_desc.getBody();
  if (body->isNop()) {
    return 0;
  }

  const auto project = dynamic_cast<const RelProject*>(body);
  if (project) {
    auto work_unit = createProjectWorkUnit(project, SortInfo(), eo);
    return get_frag_count_of_table(work_unit.exe_unit.input_descs[0].getTableKey(),
                                   executor_);
  }

  const auto compound = dynamic_cast<const RelCompound*>(body);
  if (compound) {
    if (compound->isDeleteViaSelect()) {
      return 0;
    } else if (compound->isUpdateViaSelect()) {
      return 0;
    } else {
      if (compound->isAggregate()) {
        return 0;
      }

      const auto work_unit = createCompoundWorkUnit(compound, SortInfo(), eo);

      return get_frag_count_of_table(work_unit.exe_unit.input_descs[0].getTableKey(),
                                     executor_);
    }
  }

  return 0;
}

ExecutionResult RelAlgExecutor::executeRelAlgQuery(const CompilationOptions& co,
                                                   const ExecutionOptions& eo,
                                                   const bool just_explain_plan,
                                                   const bool explain_verbose,
                                                   RenderInfo* render_info) {
  CHECK(query_dag_);
  CHECK(query_dag_->getBuildState() == RelAlgDag::BuildState::kBuiltOptimized)
      << static_cast<int>(query_dag_->getBuildState());

  auto timer = DEBUG_TIMER(__func__);
  INJECT_TIMER(executeRelAlgQuery);

  auto run_query = [&](const CompilationOptions& co_in) {
    auto execution_result = executeRelAlgQueryNoRetry(
        co_in, eo, just_explain_plan, explain_verbose, render_info);

    constexpr bool vlog_result_set_summary{false};
    if constexpr (vlog_result_set_summary) {
      VLOG(1) << execution_result.getRows()->summaryToString();
    }

    if (post_execution_callback_) {
      VLOG(1) << "Running post execution callback.";
      (*post_execution_callback_)();
    }
    return execution_result;
  };

  try {
    return run_query(co);
  } catch (const QueryMustRunOnCpu&) {
    if (!g_allow_cpu_retry) {
      throw;
    }
  }
  LOG(INFO) << "Query unable to run in GPU mode, retrying on CPU";
  auto co_cpu = CompilationOptions::makeCpuOnly(co);

  if (render_info) {
    render_info->forceNonInSitu();
  }
  return run_query(co_cpu);
}

namespace {
using concurrent_sum::RetrySeparateSum;

// The comparison is translated normally after the scalar has been set.
// Accept only an exact scale-preserving widening followed by a fixed-point
// multiplication whose coefficient fits the ordinary one-word layout.
std::optional<int64_t> project_concurrent_sum(const Analyzer::Expr* target,
                                              const SQLTypeInfo& type,
                                              const SQLTypeInfo& source,
                                              const int64_t total) {
  const auto* product = dynamic_cast<const Analyzer::BinOper*>(target);
  if (!product || product->get_optype() != kMULTIPLY ||
      get_target_info(product, false).wide_decimal_layout != WideDecimalLayout::None ||
      !type.is_decimal() || type.get_size() != 8 || type.get_scale() <= 0 ||
      type != product->get_type_info()) {
    return std::nullopt;
  }
  const auto* lhs = product->get_left_operand();
  if (const auto* cast = dynamic_cast<const Analyzer::UOper*>(lhs);
      cast && cast->get_optype() == kCAST) {
    const auto& from = cast->get_operand()->get_type_info();
    const auto& to = cast->get_type_info();
    if (from.is_decimal() && to.is_decimal() && from.get_size() == 8 &&
        to.get_size() == 8 && from.get_scale() == to.get_scale() &&
        from.get_dimension() <= to.get_dimension()) {
      lhs = cast->get_operand();
    }
  }
  const auto* factor =
      dynamic_cast<const Analyzer::Constant*>(product->get_right_operand());
  if (!dynamic_cast<const Analyzer::ColumnVar*>(lhs) || !factor ||
      factor->get_is_null() || !factor->get_type_info().is_decimal() ||
      !lhs->get_type_info().is_decimal() || lhs->get_type_info().get_size() != 8 ||
      lhs->get_type_info().get_scale() != source.get_scale() ||
      type.get_scale() != source.get_scale() + factor->get_type_info().get_scale()) {
    return std::nullopt;
  }
  const auto multiplier = factor->get_constval().bigintval;
  int64_t value;
  if (multiplier <= 0 || __builtin_mul_overflow(total, multiplier, &value)) {
    return std::nullopt;
  }
  return value;
}
}  // namespace

struct RelAlgExecutor::DeferredScalar {
  std::shared_ptr<RexSubQuery> subquery;
  std::shared_ptr<ConcurrentSum> partial;
  std::unique_ptr<RelAlgExecutor> preview;
  std::optional<WorkUnit> scalar_work;
};

bool RelAlgExecutor::resolveDeferredScalar(const ExecutionResult& grouped,
                                           const ExecutionOptions& eo) try {
  auto deferred = std::move(deferred_scalar_);
  const auto& partial = deferred->partial;
  if (!partial || grouped.isFilterPushDownEnabled()) {
    return false;
  }
  const auto signature = partial->signatureFor(grouped.getDataPtr());
  const auto total = partial->result();
  if (!signature || !total || !deferred->scalar_work ||
      !signature->matches(deferred->scalar_work->exe_unit)) {
    return false;
  }

  auto& subquery = deferred->subquery;
  const auto* root = static_cast<const RelProject*>(subquery->getRelAlg());
  const auto* scalar = static_cast<const RelCompound*>(root->getInput(0));
  auto& preview = *deferred->preview;
  const auto* saved_tables = executor_->temporary_tables_;
  ScopeGuard restore_tables = [&] { executor_->temporary_tables_ = saved_tables; };
  executor_->temporary_tables_ = &preview.temporary_tables_;
  const auto literal = [&](const TargetMetaInfo& meta, const int64_t value) {
    const auto& type = meta.get_type_info();
    std::vector<RelLogicalValues::RowValues> rows(1);
    rows[0].push_back(std::make_unique<RexLiteral>(value,
                                                   kDECIMAL,
                                                   kDECIMAL,
                                                   type.get_scale(),
                                                   type.get_dimension(),
                                                   type.get_scale(),
                                                   type.get_dimension()));
    RelLogicalValues values({meta}, rows);
    return preview.executeLogicalValues(&values, eo);
  };

  // Lower exactly the normal projection, including any rewrites. The
  // one-row input is private to this preview and never runs a query kernel.
  const auto& sum_meta = scalar->getOutputMetainfo().front();
  const auto& source = sum_meta.get_type_info();
  if (!source.is_decimal() || source.get_scale() <= 0 || source.get_size() != 8 ||
      source.get_scale() != signature->type.get_scale()) {
    return false;
  }
  auto aggregate = literal(sum_meta, total->value);
  preview.addTemporaryTable(-scalar->getId(), aggregate.getDataPtr(), scalar);
  const auto projection = preview.createProjectWorkUnit(root, SortInfo(), eo);
  const auto& targets = projection.exe_unit.target_exprs;
  const auto& meta = root->getOutputMetainfo();
  if (targets.size() != 1 || meta.size() != 1 ||
      meta.front().get_physical_type_info() != meta.front().get_type_info()) {
    return false;
  }
  const auto& type = meta.front().get_type_info();
  const auto value = project_concurrent_sum(targets.front(), type, source, total->value);
  if (!value) {
    return false;
  }
  auto result = literal(meta.front(), *value);
  if (result.getDataPtr()->getColType(0) != type) {
    return false;
  }
  subquery->setExecutionResult(std::make_shared<ExecutionResult>(result));
  concurrent_sum::substitutions.fetch_add(1, std::memory_order_relaxed);
  VLOG(1) << "Concurrent scalar SUM used across " << total->launches
          << " GPU launches for " << total->rows << " rows";
  return true;
} catch (const QueryExecutionError&) {
  throw;
} catch (const std::runtime_error&) {
  // A failed preview is not an execution error. Retry the actual plan.
  return false;
}

ExecutionResult RelAlgExecutor::executeRelAlgQueryNoRetry(const CompilationOptions& co,
                                                          const ExecutionOptions& eo,
                                                          const bool just_explain_plan,
                                                          const bool explain_verbose,
                                                          RenderInfo* render_info) {
  INJECT_TIMER(executeRelAlgQueryNoRetry);
  auto timer = DEBUG_TIMER(__func__);
  auto timer_setup = DEBUG_TIMER("Query pre-execution steps");

  query_dag_->resetQueryExecutionState();
  const auto& ra = query_dag_->getRootNode();

  // capture the lock acquistion time
  auto clock_begin = timer_start();
  if (g_enable_dynamic_watchdog || g_enable_runtime_query_interrupt) {
    executor_->resetInterrupt();
  }
  std::string query_session{""};
  std::string query_str{"N/A"};
  std::string query_submitted_time{""};
  // gather necessary query's info
  if (query_state_ != nullptr && query_state_->getConstSessionInfo() != nullptr) {
    query_session = query_state_->getConstSessionInfo()->get_session_id();
    query_str = hide_sensitive_data_from_query(query_state_->getQueryStr());
    query_submitted_time = query_state_->getQuerySubmittedTime();
  }

  auto validate_or_explain_query =
      just_explain_plan || eo.just_validate || eo.just_explain || eo.just_calcite_explain;
  auto interruptable = !render_info && !query_session.empty() &&
                       eo.allow_runtime_query_interrupt && !validate_or_explain_query;
  if (interruptable) {
    try {
      executor_->checkPendingQueryStatus(query_session);
    } catch (QueryExecutionError& e) {
      executor_->clearQuerySessionStatus(query_session, query_submitted_time);
      if (e.hasErrorCode(ErrorCode::INTERRUPTED)) {
        throw std::runtime_error("Query execution has been interrupted (pending query).");
      }
      throw e;
    }
    // if we reach here, the current query which was waiting an idle executor
    // within the dispatch queue is now scheduled to the specific executor
    // (not UNITARY_EXECUTOR)
    // so we update the query session's status with the executor that takes this query
    std::tie(query_session, query_str) = executor_->attachExecutorToQuerySession(
        query_session, query_str, query_submitted_time);

    // now the query is going to be executed, so update the status as
    // "RUNNING_QUERY_KERNEL"
    executor_->updateQuerySessionStatus(
        query_session,
        query_submitted_time,
        QuerySessionStatus::QueryStatus::RUNNING_QUERY_KERNEL);
  }

  // so it should do cleanup session info after finishing its execution
  ScopeGuard clearQuerySessionInfo =
      [this, &query_session, &interruptable, &query_submitted_time] {
        // reset the runtime query interrupt status after the end of query execution
        if (interruptable) {
          // cleanup running session's info
          executor_->clearQuerySessionStatus(query_session, query_submitted_time);
        }
      };

  auto acquire_execute_mutex = [](Executor * executor) -> auto{
    auto ret = executor->acquireExecuteMutex();
    return ret;
  };
  // now we acquire executor lock in here to make sure that this executor holds
  // all necessary resources and at the same time protect them against other executor
  auto lock = acquire_execute_mutex(executor_);

  if (interruptable) {
    // check whether this query session is "already" interrupted
    // this case occurs when there is very short gap between being interrupted and
    // taking the execute lock
    // if so we have to remove "all" queries initiated by this session and we do in here
    // without running the query
    try {
      executor_->checkPendingQueryStatus(query_session);
    } catch (QueryExecutionError& e) {
      if (e.hasErrorCode(ErrorCode::INTERRUPTED)) {
        throw std::runtime_error("Query execution has been interrupted (pending query)");
      }
      throw e;
    } catch (...) {
      throw std::runtime_error("Checking pending query status failed: unknown error");
    }
  }
  int64_t queue_time_ms = timer_stop(clock_begin);

  validate_wide_decimal_avg_plan(*query_dag_);
  prepare_for_system_table_execution(ra, co);

  // Notify foreign tables to load prior to caching
  prepare_foreign_table_for_execution(ra);

  ScopeGuard finish_query = [this] { cleanupPostExecution(); };
  setupCaching(&ra);
  // The local CTAS/ITAS SELECT uses executor zero. Its executor id alone is
  // not proof that an unrelated reduction belongs to this submission.
  std::shared_ptr<const std::atomic_bool> unitary_interrupt;
  if (interruptable && executor_->getExecutorId() == Executor::UNITARY_EXECUTOR_ID) {
    unitary_interrupt =
        executor_->registerUnitaryReductionInterrupt(query_session, query_submitted_time);
    executor_->getRowSetMemoryOwner()->setUnitaryReductionInterrupt(unitary_interrupt);
  }
  // A KILL can arrive after the last reduction poll. Retire the SELECT under
  // the session lock before observing its token: an accepted cancellation must
  // not disappear when CTAS/ITAS enrolls the subsequent importer.
  const auto finish_unitary_select = [&] {
    if (unitary_interrupt && g_enable_non_kernel_time_query_interrupt) {
      executor_->clearQuerySessionStatus(query_session, query_submitted_time);
      interruptable = false;
      if (unitary_interrupt->load()) {
        throw QueryExecutionError(ErrorCode::INTERRUPTED);
      }
    }
  };

  auto ed_seq = RaExecutionSequence(&ra, executor_, eo.just_validate);

  if (just_explain_plan) {
    const auto& ra = getRootRelAlgNode();
    auto ed_seq = RaExecutionSequence(&ra, executor_, eo.just_validate);
    std::vector<const RelAlgNode*> steps;
    for (size_t i = 0; i < ed_seq.size(); i++) {
      steps.emplace_back(ed_seq.getDescriptor(i)->getBody());
      steps.back()->setStepNumber(i + 1);
    }
    std::stringstream ss;
    auto& nodes = getRelAlgDag()->getNodes();
    RelAlgDagViewer dagv(false, explain_verbose);
    dagv.handleQueryEngineVector(nodes);
    ss << dagv;
    auto rs = std::make_shared<ResultSet>(ss.str());
    return {rs, {}};
  }

  if (eo.find_push_down_candidates) {
    // this extra logic is mainly due to current limitations on multi-step queries
    // and/or subqueries.
    auto result =
        executeRelAlgQueryWithFilterPushDown(ed_seq, co, eo, render_info, queue_time_ms);
    finish_unitary_select();
    return result;
  }
  timer_setup.stop();

  // Dispatch the subqueries first
  const auto global_hints = getGlobalQueryHint();
  // For one independent grouped producer, try to collect a simultaneous
  // scalar SUM. The native matcher still has to prove both inputs identical.
  const auto candidate = [&] {
    if (!g_enable_gpu_concurrent_sum || !query_dag_ ||
        eo.executor_type != ExecutorType::Native || render_info ||
        co.device_type != ExecutorDeviceType::GPU || eo.just_validate ||
        eo.just_explain || eo.just_calcite_explain ||
        !eo.outer_fragment_indices.empty() || eo.keep_result ||
        !ed_seq.getSkippedQueryStepCacheKeys().empty() ||
        (global_hints && global_hints->isAnyQueryHintDelivered()) || ed_seq.size() != 2 ||
        getSubqueries().size() != 1) {
      return false;
    }
    const auto* producer =
        dynamic_cast<const RelCompound*>(ed_seq.getDescriptor(0)->getBody());
    const auto* root = getSubqueries().front()->getRelAlg();
    const auto* scalar =
        root && dynamic_cast<const RelProject*>(root) && root->inputCount() == 1
            ? dynamic_cast<const RelCompound*>(root->getInput(0))
            : nullptr;
    const auto simple_sum = [](const RelCompound* node, size_t groups) {
      return node && node->getGroupByCount() == groups && node->getAggExprSize() == 1 &&
             node->getAggExpr(0)->getKind() == kSUM &&
             !node->getAggExpr(0)->isDistinct() &&
             node->getAggExpr(0)->getType().is_decimal() && !node->isUpdateViaSelect() &&
             !node->isDeleteViaSelect() && node->inputCount() == 1 &&
             dynamic_cast<const RelLeftDeepInnerJoin*>(node->getInput(0));
    };
    if (!simple_sum(producer, 1) || producer->size() != 2 || !simple_sum(scalar, 0) ||
        root->hasContextData() || getParsedQueryHint(root) ||
        getParsedQueryHint(producer) || getParsedQueryHint(scalar)) {
      return false;
    }
    const auto* project = static_cast<const RelProject*>(root);
    if (project->size() != 1 || project->isUpdateViaSelect() ||
        project->isDeleteViaSelect() || scalar->size() != 1) {
      return false;
    }
    const auto* op = dynamic_cast<const RexOperator*>(project->getProjectAt(0));
    if (!op || typeid(*op) != typeid(RexOperator) || op->getOperator() != kMULTIPLY ||
        op->size() != 2) {
      return false;
    }
    const auto* ref = dynamic_cast<const RexInput*>(op->getOperand(0));
    const auto* factor = dynamic_cast<const RexLiteral*>(op->getOperand(1));
    if (!ref || ref->getSourceNode() != scalar || ref->getIndex() != 0 || !factor ||
        factor->getType() != kDECIMAL || factor->getTargetType() != kDECIMAL) {
      return false;
    }
    struct Independent final : RelAlgDagNode::Visitor {
      bool ok{true};
      bool visitAny(const RelAlgDagNode* n, std::string) override {
        ok &= dynamic_cast<const RelCompound*>(n) || dynamic_cast<const RelScan*>(n) ||
              dynamic_cast<const RelLeftDeepInnerJoin*>(n) ||
              dynamic_cast<const RexInput*>(n) || dynamic_cast<const RexLiteral*>(n) ||
              dynamic_cast<const RexAgg*>(n) || dynamic_cast<const RexRef*>(n) ||
              typeid(*n) == typeid(RexOperator);
        return ok && !dynamic_cast<const RexInput*>(n);
      }
    } check;
    producer->accept(check, "producer");
    scalar->accept(check, "scalar");
    return check.ok;
  }();
  if (candidate) {
    ScopeGuard clear_scalar = [this] { deferred_scalar_.reset(); };
    deferred_scalar_ = std::make_shared<DeferredScalar>();
    deferred_scalar_->subquery = getSubqueries().front();
    try {
      auto result = executeRelAlgSeq(ed_seq, co, eo, nullptr, queue_time_ms);
      finish_unitary_select();
      return result;
    } catch (const RetrySeparateSum&) {
      // Drop all intermediate results before the ordinary subquery-first
      // path. Stay in this request's interrupt and resource-management scope.
      VLOG(1) << "Concurrent scalar SUM restarting in original order";
      resetSequenceState();
      target_exprs_owned_.clear();
      left_deep_join_info_.clear();
      query_dag_->resetQueryExecutionState();
      ed_seq = RaExecutionSequence(&ra, executor_, eo.just_validate);
    }
  }
  for (auto subquery : getSubqueries()) {
    const auto subquery_ra = subquery->getRelAlg();
    CHECK(subquery_ra);
    if (subquery_ra->hasContextData()) {
      continue;
    }
    // Execute the subquery and cache the result.
    RelAlgExecutor subquery_executor(executor_, query_state_, gfx_context_);
    // Propagate global and local query hint if necessary
    const auto local_hints = getParsedQueryHint(subquery_ra);
    if (global_hints || local_hints) {
      const auto subquery_rel_alg_dag = subquery_executor.getRelAlgDag();
      if (global_hints) {
        subquery_rel_alg_dag->setGlobalQueryHints(*global_hints);
      }
      if (local_hints) {
        subquery_rel_alg_dag->registerQueryHint(subquery_ra, *local_hints);
      }
    }
    RaExecutionSequence subquery_seq(subquery_ra, executor_, eo.just_validate);
    auto result = subquery_executor.executeRelAlgSeq(subquery_seq, co, eo, nullptr, 0);
    subquery->setExecutionResult(std::make_shared<ExecutionResult>(result));
  }
  auto result = executeRelAlgSeq(ed_seq, co, eo, render_info, queue_time_ms);
  finish_unitary_select();
  return result;
}

AggregatedColRange RelAlgExecutor::computeColRangesCache() {
  AggregatedColRange agg_col_range_cache;
  const auto phys_inputs = get_physical_inputs_with_spi_col_id(&getRootRelAlgNode());
  return executor_->computeColRangesCache(phys_inputs);
}

StringDictionaryGenerations RelAlgExecutor::computeStringDictionaryGenerations() {
  const auto phys_inputs = get_physical_inputs_with_spi_col_id(&getRootRelAlgNode());
  return executor_->computeStringDictionaryGenerations(phys_inputs);
}

TableGenerations RelAlgExecutor::computeTableGenerations() {
  const auto phys_table_ids = get_physical_table_inputs(&getRootRelAlgNode());
  return executor_->computeTableGenerations(phys_table_ids);
}

Executor* RelAlgExecutor::getExecutor() const {
  return executor_;
}

void RelAlgExecutor::cleanupPostExecution() {
  CHECK(executor_);
  executor_->clearMetaInfoCache();
  executor_->row_set_mem_owner_ = nullptr;
}

std::pair<std::vector<unsigned>, std::unordered_map<unsigned, JoinQualsPerNestingLevel>>
RelAlgExecutor::getJoinInfo(const RelAlgNode* root_node) {
  auto sort_node = dynamic_cast<const RelSort*>(root_node);
  if (sort_node) {
    // we assume that test query that needs join info does not contain any sort node
    return {};
  }
  auto work_unit = createWorkUnit(root_node, {}, ExecutionOptions::defaults());
  RelLeftDeepTreeIdsCollector visitor;
  auto left_deep_tree_ids = visitor.visit(root_node);
  return {left_deep_tree_ids, getLeftDeepJoinTreesInfo()};
}

namespace {

inline void check_sort_node_source_constraint(const RelSort* sort) {
  CHECK_EQ(size_t(1), sort->inputCount());
  const auto source = sort->getInput(0);
  if (dynamic_cast<const RelSort*>(source)) {
    throw std::runtime_error("Sort node not supported as input to another sort");
  }
  if (dynamic_cast<const RelJoin*>(source) ||
      dynamic_cast<const RelLeftDeepInnerJoin*>(source)) {
    throw std::runtime_error("Sort over a join requires an executable projection");
  }
}

class RexUsedInputsVisitor : public RexVisitor<std::unordered_set<const RexInput*>> {
 public:
  RexUsedInputsVisitor() : RexVisitor() {}

  const std::vector<std::shared_ptr<RexInput>>& get_inputs_owned() const {
    return synthesized_physical_inputs_owned_;
  }

  std::unordered_set<const RexInput*> visitInput(
      const RexInput* rex_input) const override {
    const auto input_ra = rex_input->getSourceNode();
    CHECK(input_ra);
    const auto scan_ra = dynamic_cast<const RelScan*>(input_ra);
    if (scan_ra) {
      const auto td = scan_ra->getTableDescriptor();
      if (td) {
        const auto col_id = rex_input->getIndex();
        const auto cd =
            scan_ra->getCatalog().getMetadataForColumnBySpi(td->tableId, col_id + 1);
        if (cd && cd->columnType.get_physical_cols() > 0) {
          CHECK(IS_GEO(cd->columnType.get_type()));
          std::unordered_set<const RexInput*> synthesized_physical_inputs;
          for (auto i = 0; i < cd->columnType.get_physical_cols(); ++i) {
            // RexInput indexes are zero-based SPIs. collect_used_input_desc converts
            // them back to SPIs with +1, so hidden geo ordinal i + 1 is represented
            // here by passing i to SPIMAP_GEO_PHYSICAL_INPUT.
            auto physical_input =
                new RexInput(scan_ra, SPIMAP_GEO_PHYSICAL_INPUT(col_id, i));
            synthesized_physical_inputs_owned_.emplace_back(physical_input);
            synthesized_physical_inputs.insert(physical_input);
          }
          return synthesized_physical_inputs;
        }
      }
    }
    return {rex_input};
  }

 protected:
  std::unordered_set<const RexInput*> aggregateResult(
      const std::unordered_set<const RexInput*>& aggregate,
      const std::unordered_set<const RexInput*>& next_result) const override {
    auto result = aggregate;
    result.insert(next_result.begin(), next_result.end());
    return result;
  }

 private:
  mutable std::vector<std::shared_ptr<RexInput>> synthesized_physical_inputs_owned_;
};

const RelAlgNode* get_data_sink(const RelAlgNode* ra_node) {
  if (auto table_func = dynamic_cast<const RelTableFunction*>(ra_node)) {
    return table_func;
  }
  if (auto join = dynamic_cast<const RelJoin*>(ra_node)) {
    CHECK_EQ(size_t(2), join->inputCount());
    return join;
  }
  if (!dynamic_cast<const RelLogicalUnion*>(ra_node)) {
    CHECK_EQ(size_t(1), ra_node->inputCount());
  }
  auto only_src = ra_node->getInput(0);
  const bool is_join = dynamic_cast<const RelJoin*>(only_src) ||
                       dynamic_cast<const RelLeftDeepInnerJoin*>(only_src);
  return is_join ? only_src : ra_node;
}

std::unordered_map<const RelAlgNode*, int> get_input_nest_levels(
    const RelAlgNode* ra_node,
    const std::vector<size_t>& input_permutation) {
  const auto data_sink_node = get_data_sink(ra_node);
  std::unordered_map<const RelAlgNode*, int> input_to_nest_level;
  for (size_t input_idx = 0; input_idx < data_sink_node->inputCount(); ++input_idx) {
    const auto input_node_idx =
        input_permutation.empty() ? input_idx : input_permutation[input_idx];
    const auto input_ra = data_sink_node->getInput(input_node_idx);
    // Having a non-zero mapped value (input_idx) results in the query being interpretted
    // as a JOIN within CodeGenerator::codegenColVar() due to rte_idx being set to the
    // mapped value (input_idx) which originates here. This would be incorrect for UNION.
    size_t const idx = dynamic_cast<const RelLogicalUnion*>(ra_node) ? 0 : input_idx;
    const auto it_ok = input_to_nest_level.emplace(input_ra, idx);
    CHECK(it_ok.second);
    LOG_IF(DEBUG1, !input_permutation.empty())
        << "Assigned input " << input_ra->toString(RelRexToStringConfig::defaults())
        << " to nest level " << input_idx;
  }
  return input_to_nest_level;
}

RexInput resolve_output_reference_for_descriptor(const RelAlgNode* node,
                                                 const unsigned index) {
  CHECK(node);
  auto output = get_node_output(node);
  CHECK_LT(static_cast<size_t>(index), output.size());
  auto ref = output[index];

  while (true) {
    const auto source = ref.getSourceNode();
    CHECK(source);
    const auto ref_index = ref.getIndex();

    if (const auto project = dynamic_cast<const RelProject*>(source)) {
      if (!project->isSimple()) {
        return ref;
      }
      CHECK_LT(static_cast<size_t>(ref_index), project->size());
      const auto project_input =
          dynamic_cast<const RexInput*>(project->getProjectAt(ref_index));
      CHECK(project_input);
      ref = *project_input;
      continue;
    }

    if (const auto compound = dynamic_cast<const RelCompound*>(source)) {
      if (compound->isAggregate()) {
        return ref;
      }
      CHECK_LT(static_cast<size_t>(ref_index), compound->getScalarSourcesSize());
      const auto compound_input =
          dynamic_cast<const RexInput*>(compound->getScalarSource(ref_index));
      if (!compound_input) {
        return ref;
      }
      ref = *compound_input;
      continue;
    }

    if (const auto filter = dynamic_cast<const RelFilter*>(source)) {
      output = get_node_output(filter->getInput(0));
      CHECK_LT(static_cast<size_t>(ref_index), output.size());
      ref = output[ref_index];
      continue;
    }

    if (const auto sort = dynamic_cast<const RelSort*>(source)) {
      output = get_node_output(sort->getInput(0));
      CHECK_LT(static_cast<size_t>(ref_index), output.size());
      ref = output[ref_index];
      continue;
    }

    if (dynamic_cast<const RelLeftDeepInnerJoin*>(source)) {
      output = get_node_output(source);
      CHECK_LT(static_cast<size_t>(ref_index), output.size());
      ref = output[ref_index];
      continue;
    }

    if (dynamic_cast<const RelJoin*>(source)) {
      output = get_node_output(source);
      CHECK_LT(static_cast<size_t>(ref_index), output.size());
      ref = output[ref_index];
      continue;
    }

    return ref;
  }
}

std::optional<RexInput> find_direct_input_reference(
    const RexInput* used_input,
    const std::unordered_map<const RelAlgNode*, int>& input_to_nest_level) {
  CHECK(used_input);
  const auto resolved_used_input = resolve_output_reference_for_descriptor(
      used_input->getSourceNode(), used_input->getIndex());

  std::optional<RexInput> matched_ref;
  for (const auto& input_nest_level : input_to_nest_level) {
    const auto input = input_nest_level.first;
    CHECK(input);
    for (size_t output_idx = 0; output_idx < input->size(); ++output_idx) {
      const auto input_ref = resolve_output_reference_for_descriptor(
          input, static_cast<unsigned>(output_idx));
      if (input_ref.getSourceNode() != resolved_used_input.getSourceNode() ||
          input_ref.getIndex() != resolved_used_input.getIndex()) {
        continue;
      }
      if (matched_ref) {
        return std::nullopt;
      }
      matched_ref = RexInput(input, output_idx);
    }
  }
  return matched_ref;
}

std::pair<std::unordered_set<const RexInput*>, std::vector<std::shared_ptr<RexInput>>>
get_used_inputs(const RelCompound* compound) {
  RexUsedInputsVisitor visitor;
  const auto filter_expr = compound->getFilterExpr();
  std::unordered_set<const RexInput*> used_inputs =
      filter_expr ? visitor.visit(filter_expr) : std::unordered_set<const RexInput*>{};
  const auto sources_size = compound->getScalarSourcesSize();
  for (size_t i = 0; i < sources_size; ++i) {
    const auto source_inputs = visitor.visit(compound->getScalarSource(i));
    used_inputs.insert(source_inputs.begin(), source_inputs.end());
  }
  std::vector<std::shared_ptr<RexInput>> used_inputs_owned(visitor.get_inputs_owned());
  return std::make_pair(used_inputs, used_inputs_owned);
}

std::pair<std::unordered_set<const RexInput*>, std::vector<std::shared_ptr<RexInput>>>
get_used_inputs(const RelAggregate* aggregate) {
  CHECK_EQ(size_t(1), aggregate->inputCount());
  std::unordered_set<const RexInput*> used_inputs;
  std::vector<std::shared_ptr<RexInput>> used_inputs_owned;
  const auto source = aggregate->getInput(0);
  const auto& in_metainfo = source->getOutputMetainfo();
  const auto group_count = aggregate->getGroupByCount();
  CHECK_GE(in_metainfo.size(), group_count);
  for (size_t i = 0; i < group_count; ++i) {
    auto synthesized_used_input = new RexInput(source, i);
    used_inputs_owned.emplace_back(synthesized_used_input);
    used_inputs.insert(synthesized_used_input);
  }
  for (const auto& agg_expr : aggregate->getAggExprs()) {
    for (size_t i = 0; i < agg_expr->size(); ++i) {
      const auto operand_idx = agg_expr->getOperand(i);
      CHECK_GE(in_metainfo.size(), static_cast<size_t>(operand_idx));
      if (g_enable_experimental_query_rewrites && i == 0 &&
          agg_expr->getKind() == kCOUNT && !agg_expr->isDistinct() &&
          in_metainfo[operand_idx].get_type_info().get_notnull()) {
        continue;
      }
      auto synthesized_used_input = new RexInput(source, operand_idx);
      used_inputs_owned.emplace_back(synthesized_used_input);
      used_inputs.insert(synthesized_used_input);
    }
  }
  return std::make_pair(used_inputs, used_inputs_owned);
}

std::pair<std::unordered_set<const RexInput*>, std::vector<std::shared_ptr<RexInput>>>
get_used_inputs(const RelProject* project) {
  RexUsedInputsVisitor visitor;
  std::unordered_set<const RexInput*> used_inputs;
  for (size_t i = 0; i < project->size(); ++i) {
    const auto proj_inputs = visitor.visit(project->getProjectAt(i));
    used_inputs.insert(proj_inputs.begin(), proj_inputs.end());
  }
  std::vector<std::shared_ptr<RexInput>> used_inputs_owned(visitor.get_inputs_owned());
  return std::make_pair(used_inputs, used_inputs_owned);
}

std::pair<std::unordered_set<const RexInput*>, std::vector<std::shared_ptr<RexInput>>>
get_used_inputs(const RelTableFunction* table_func) {
  RexUsedInputsVisitor visitor;
  std::unordered_set<const RexInput*> used_inputs;
  for (size_t i = 0; i < table_func->getTableFuncInputsSize(); ++i) {
    const auto table_func_inputs = visitor.visit(table_func->getTableFuncInputAt(i));
    used_inputs.insert(table_func_inputs.begin(), table_func_inputs.end());
  }
  std::vector<std::shared_ptr<RexInput>> used_inputs_owned(visitor.get_inputs_owned());
  return std::make_pair(used_inputs, used_inputs_owned);
}

}  // namespace

std::pair<std::unordered_set<const RexInput*>, std::vector<std::shared_ptr<RexInput>>>
collect_filter_inputs(const RelFilter* filter) {
  std::unordered_set<const RexInput*> used_inputs;
  std::vector<std::shared_ptr<RexInput>> used_inputs_owned;
  RexUsedInputsVisitor visitor;
  const auto data_sink_node = get_data_sink(filter);
  for (size_t nest_level = 0; nest_level < data_sink_node->inputCount(); ++nest_level) {
    const auto source = data_sink_node->getInput(nest_level);
    const auto scan_source = dynamic_cast<const RelScan*>(source);
    if (scan_source) {
      CHECK(source->getOutputMetainfo().empty());
      for (size_t i = 0; i < scan_source->size(); ++i) {
        auto synthesized_used_input = new RexInput(scan_source, i);
        used_inputs_owned.emplace_back(synthesized_used_input);
        const auto source_inputs = visitor.visit(synthesized_used_input);
        used_inputs.insert(source_inputs.begin(), source_inputs.end());
      }
    } else {
      const auto& partial_in_metadata = source->getOutputMetainfo();
      for (size_t i = 0; i < partial_in_metadata.size(); ++i) {
        auto synthesized_used_input = new RexInput(source, i);
        used_inputs_owned.emplace_back(synthesized_used_input);
        used_inputs.insert(synthesized_used_input);
      }
    }
  }
  // get_inputs_meta consumes the logical inputs of every nest in order.
  const auto& physical_inputs = visitor.get_inputs_owned();
  used_inputs_owned.insert(
      used_inputs_owned.end(), physical_inputs.begin(), physical_inputs.end());
  return std::make_pair(used_inputs, used_inputs_owned);
}

namespace {

std::pair<std::unordered_set<const RexInput*>, std::vector<std::shared_ptr<RexInput>>>
get_used_inputs(const RelLogicalUnion* logical_union) {
  std::unordered_set<const RexInput*> used_inputs(logical_union->inputCount());
  std::vector<std::shared_ptr<RexInput>> used_inputs_owned;
  used_inputs_owned.reserve(logical_union->inputCount());
  VLOG(3) << "logical_union->inputCount()=" << logical_union->inputCount();
  auto const n_inputs = logical_union->inputCount();
  for (size_t nest_level = 0; nest_level < n_inputs; ++nest_level) {
    auto input = logical_union->getInput(nest_level);
    for (size_t i = 0; i < input->size(); ++i) {
      used_inputs_owned.emplace_back(std::make_shared<RexInput>(input, i));
      used_inputs.insert(used_inputs_owned.back().get());
    }
  }
  return std::make_pair(std::move(used_inputs), std::move(used_inputs_owned));
}

std::pair<std::unordered_set<const RexInput*>, std::vector<std::shared_ptr<RexInput>>>
get_used_inputs(const RelAlgNode* node) {
  if (auto compound = dynamic_cast<const RelCompound*>(node)) {
    return get_used_inputs(compound);
  } else if (auto aggregate = dynamic_cast<const RelAggregate*>(node)) {
    return get_used_inputs(aggregate);
  } else if (auto project = dynamic_cast<const RelProject*>(node)) {
    return get_used_inputs(project);
  } else if (auto table_func = dynamic_cast<const RelTableFunction*>(node)) {
    return get_used_inputs(table_func);
  } else if (auto filter = dynamic_cast<const RelFilter*>(node)) {
    return collect_filter_inputs(filter);
  } else if (auto logical_union = dynamic_cast<const RelLogicalUnion*>(node)) {
    return get_used_inputs(logical_union);
  } else {
    return {};
  }
}

shared::TableKey table_key_from_ra(const RelAlgNode* ra_node) {
  const auto scan_ra = dynamic_cast<const RelScan*>(ra_node);
  shared::TableKey table_key{0, int32_t(-ra_node->getId())};
  if (scan_ra) {
    table_key.db_id = scan_ra->getCatalog().getDatabaseId();
    const auto td = scan_ra->getTableDescriptor();
    CHECK(td);
    table_key.table_id = td->tableId;
  }
  return table_key;
}

std::pair<std::unordered_set<const RexInput*>, std::vector<std::shared_ptr<RexInput>>>
get_join_source_used_inputs(const RelAlgNode* ra_node) {
  const auto data_sink_node = get_data_sink(ra_node);
  if (auto join = dynamic_cast<const RelJoin*>(data_sink_node)) {
    CHECK_EQ(join->inputCount(), 2u);
    const auto condition = join->getCondition();
    RexUsedInputsVisitor visitor;
    auto condition_inputs = visitor.visit(condition);
    std::vector<std::shared_ptr<RexInput>> condition_inputs_owned(
        visitor.get_inputs_owned());
    return std::make_pair(condition_inputs, condition_inputs_owned);
  }

  if (auto left_deep_join = dynamic_cast<const RelLeftDeepInnerJoin*>(data_sink_node)) {
    CHECK_GE(left_deep_join->inputCount(), 2u);
    const auto condition = left_deep_join->getInnerCondition();
    RexUsedInputsVisitor visitor;
    auto result = visitor.visit(condition);
    for (size_t nesting_level = 1; nesting_level <= left_deep_join->inputCount() - 1;
         ++nesting_level) {
      const auto outer_condition = left_deep_join->getOuterCondition(nesting_level);
      if (outer_condition) {
        const auto outer_result = visitor.visit(outer_condition);
        result.insert(outer_result.begin(), outer_result.end());
      }
    }
    std::vector<std::shared_ptr<RexInput>> used_inputs_owned(visitor.get_inputs_owned());
    return std::make_pair(result, used_inputs_owned);
  }

  if (dynamic_cast<const RelLogicalUnion*>(ra_node)) {
    CHECK_GT(ra_node->inputCount(), 1u)
        << ra_node->toString(RelRexToStringConfig::defaults());
  } else if (dynamic_cast<const RelTableFunction*>(ra_node)) {
    // no-op
    CHECK_GE(ra_node->inputCount(), 0u)
        << ra_node->toString(RelRexToStringConfig::defaults());
  } else {
    CHECK_EQ(ra_node->inputCount(), 1u)
        << ra_node->toString(RelRexToStringConfig::defaults());
  }
  return std::make_pair(std::unordered_set<const RexInput*>{},
                        std::vector<std::shared_ptr<RexInput>>{});
}

void collect_used_input_desc(
    std::vector<InputDescriptor>& input_descs,
    std::unordered_set<std::shared_ptr<const InputColDescriptor>>& input_col_descs_unique,
    const RelAlgNode* ra_node,
    const std::unordered_set<const RexInput*>& source_used_inputs,
    const std::unordered_map<const RelAlgNode*, int>& input_to_nest_level) {
  VLOG(3) << "ra_node=" << ra_node->toString(RelRexToStringConfig::defaults())
          << " input_col_descs_unique.size()=" << input_col_descs_unique.size()
          << " source_used_inputs.size()=" << source_used_inputs.size();
  for (const auto used_input : source_used_inputs) {
    const auto input_ra = used_input->getSourceNode();
    const auto table_key = table_key_from_ra(input_ra);
    auto col_id = used_input->getIndex();
    auto it = input_to_nest_level.find(input_ra);
    if (it != input_to_nest_level.end()) {
      const int nest_level = it->second;
      if (auto rel_scan = dynamic_cast<const RelScan*>(input_ra)) {
        const auto& catalog = rel_scan->getCatalog();
        col_id = catalog.getColumnIdBySpi(table_key.table_id, col_id + 1);
      }
      input_col_descs_unique.insert(std::make_shared<const InputColDescriptor>(
          col_id, table_key.table_id, table_key.db_id, nest_level));
    } else if (!dynamic_cast<const RelLogicalUnion*>(ra_node)) {
      const auto direct_ref =
          find_direct_input_reference(used_input, input_to_nest_level);
      if (!direct_ref) {
        VLOG(1) << "Unable to map RexInput "
                << used_input->toString(RelRexToStringConfig::defaults())
                << " while collecting descriptors for "
                << ra_node->toString(RelRexToStringConfig::defaults())
                << "; available direct inputs:";
        for (const auto& input_nest_level : input_to_nest_level) {
          VLOG(1) << "  nest " << input_nest_level.second << ": "
                  << input_nest_level.first->toString(RelRexToStringConfig::defaults());
        }
        throw std::runtime_error("Bushy joins not supported");
      }
      const auto direct_input = direct_ref->getSourceNode();
      const auto direct_table_key = table_key_from_ra(direct_input);
      const auto direct_it = input_to_nest_level.find(direct_input);
      CHECK(direct_it != input_to_nest_level.end());
      auto direct_col_id = direct_ref->getIndex();
      if (auto rel_scan = dynamic_cast<const RelScan*>(direct_input)) {
        direct_col_id = rel_scan->getCatalog().getColumnIdBySpi(direct_table_key.table_id,
                                                                direct_col_id + 1);
      }
      input_col_descs_unique.insert(
          std::make_shared<const InputColDescriptor>(direct_col_id,
                                                     direct_table_key.table_id,
                                                     direct_table_key.db_id,
                                                     direct_it->second));
    }
  }
}

template <class RA>
std::pair<std::vector<InputDescriptor>,
          std::list<std::shared_ptr<const InputColDescriptor>>>
get_input_desc_impl(const RA* ra_node,
                    const std::unordered_set<const RexInput*>& used_inputs,
                    const std::unordered_map<const RelAlgNode*, int>& input_to_nest_level,
                    const std::vector<size_t>& input_permutation) {
  std::vector<InputDescriptor> input_descs;
  const auto data_sink_node = get_data_sink(ra_node);
  for (size_t input_idx = 0; input_idx < data_sink_node->inputCount(); ++input_idx) {
    const auto input_node_idx =
        input_permutation.empty() ? input_idx : input_permutation[input_idx];
    auto input_ra = data_sink_node->getInput(input_node_idx);
    const auto table_key = table_key_from_ra(input_ra);
    input_descs.emplace_back(table_key.db_id, table_key.table_id, input_idx);
  }
  std::unordered_set<std::shared_ptr<const InputColDescriptor>> input_col_descs_unique;
  collect_used_input_desc(input_descs,
                          input_col_descs_unique,  // modified
                          ra_node,
                          used_inputs,
                          input_to_nest_level);
  std::unordered_set<const RexInput*> join_source_used_inputs;
  std::vector<std::shared_ptr<RexInput>> join_source_used_inputs_owned;
  std::tie(join_source_used_inputs, join_source_used_inputs_owned) =
      get_join_source_used_inputs(ra_node);
  collect_used_input_desc(input_descs,
                          input_col_descs_unique,  // modified
                          ra_node,
                          join_source_used_inputs,
                          input_to_nest_level);
  std::vector<std::shared_ptr<const InputColDescriptor>> input_col_descs(
      input_col_descs_unique.begin(), input_col_descs_unique.end());

  std::sort(input_col_descs.begin(),
            input_col_descs.end(),
            [](std::shared_ptr<const InputColDescriptor> const& lhs,
               std::shared_ptr<const InputColDescriptor> const& rhs) {
              return std::make_tuple(lhs->getScanDesc().getNestLevel(),
                                     lhs->getColId(),
                                     lhs->getScanDesc().getTableKey()) <
                     std::make_tuple(rhs->getScanDesc().getNestLevel(),
                                     rhs->getColId(),
                                     rhs->getScanDesc().getTableKey());
            });
  return {input_descs,
          std::list<std::shared_ptr<const InputColDescriptor>>(input_col_descs.begin(),
                                                               input_col_descs.end())};
}

template <class RA>
std::tuple<std::vector<InputDescriptor>,
           std::list<std::shared_ptr<const InputColDescriptor>>,
           std::vector<std::shared_ptr<RexInput>>>
get_input_desc(const RA* ra_node,
               const std::unordered_map<const RelAlgNode*, int>& input_to_nest_level,
               const std::vector<size_t>& input_permutation) {
  std::unordered_set<const RexInput*> used_inputs;
  std::vector<std::shared_ptr<RexInput>> used_inputs_owned;
  std::tie(used_inputs, used_inputs_owned) = get_used_inputs(ra_node);
  VLOG(3) << "used_inputs.size() = " << used_inputs.size();
  auto input_desc_pair =
      get_input_desc_impl(ra_node, used_inputs, input_to_nest_level, input_permutation);
  return std::make_tuple(
      input_desc_pair.first, input_desc_pair.second, used_inputs_owned);
}

bool is_gpu_window_function_kind_supported(const SqlWindowFunctionKind kind) {
  switch (kind) {
    case SqlWindowFunctionKind::ROW_NUMBER:
    case SqlWindowFunctionKind::RANK:
    case SqlWindowFunctionKind::DENSE_RANK:
    case SqlWindowFunctionKind::NTILE:
    case SqlWindowFunctionKind::MIN:
    case SqlWindowFunctionKind::MAX:
      return true;
    default:
      return false;
  }
}

struct RexWindowFunctionGpuSupport {
  bool saw_window{false};
  bool supported{true};
};

class RexWindowFunctionGpuSupportVisitor
    : public RexVisitor<RexWindowFunctionGpuSupport> {
 public:
  RexWindowFunctionGpuSupport visitOperator(
      const RexOperator* rex_operator) const override {
    auto result = RexVisitor<RexWindowFunctionGpuSupport>::visitOperator(rex_operator);
    const auto window_func = dynamic_cast<const RexWindowFunctionOperator*>(rex_operator);
    if (!window_func) {
      return result;
    }
    result.saw_window = true;
    result.supported =
        result.supported && is_gpu_window_function_kind_supported(window_func->getKind());
    return result;
  }

 protected:
  RexWindowFunctionGpuSupport aggregateResult(
      const RexWindowFunctionGpuSupport& aggregate,
      const RexWindowFunctionGpuSupport& next_result) const override {
    return {aggregate.saw_window || next_result.saw_window,
            aggregate.supported && next_result.supported};
  }

  RexWindowFunctionGpuSupport defaultResult() const override { return {}; }
};

bool project_has_gpu_supported_window_functions(const RelProject& project) {
  const RexWindowFunctionGpuSupportVisitor visitor;
  RexWindowFunctionGpuSupport support;
  for (size_t i = 0; i < project.size(); ++i) {
    const auto next = visitor.visit(project.getProjectAt(i));
    support.saw_window = support.saw_window || next.saw_window;
    support.supported = support.supported && next.supported;
  }
  return support.saw_window && support.supported;
}

bool is_update_or_delete_query_step(const RelAlgNode* root) {
  if (auto project = dynamic_cast<const RelProject*>(root)) {
    if (project->isDeleteViaSelect() || project->isUpdateViaSelect()) {
      return true;
    }
  } else if (auto compound = dynamic_cast<const RelCompound*>(root)) {
    if (compound->isDeleteViaSelect() || compound->isUpdateViaSelect()) {
      return true;
    }
  }
  return false;
}

bool should_force_cpu_for_query_step(const RelAlgNode* root) {
  if (is_update_or_delete_query_step(root)) {
    return true;
  }
  const auto project = dynamic_cast<const RelProject*>(root);
  return project && project->hasWindowFunctionExpr() &&
         (!g_enable_result_reduction_pipeline ||
          !project_has_gpu_supported_window_functions(*project));
}

bool can_fuse_aggregate_input_project(const RelAggregate* aggregate,
                                      const RelProject* project);

const RelAlgNode* get_body_for_device_selection_metadata(const RelAlgNode* body) {
  if (dynamic_cast<const RelSort*>(body)) {
    // RelSort is handled without executing kernel, but device selection needs
    // the metadata of the input that will actually be processed.
    return body->getInput(0);
  }
  if (const auto aggregate = dynamic_cast<const RelAggregate*>(body)) {
    const auto input_project = dynamic_cast<const RelProject*>(aggregate->getInput(0));
    if (can_fuse_aggregate_input_project(aggregate, input_project)) {
      return input_project;
    }
  }
  return body;
}

}  // namespace

QueryStepExecutionResult RelAlgExecutor::executeRelAlgQuerySingleStep(
    const RaExecutionSequence& seq,
    const size_t step_idx,
    const CompilationOptions& co,
    const ExecutionOptions& eo_in,
    RenderInfo* render_info) {
  INJECT_TIMER(executeRelAlgQueryStep);
  auto eo = eo_in;
  eo.accepts_wide_decimal_result = false;
  eo.allow_local_distinct_planning = false;

  auto exe_desc_ptr = seq.getDescriptor(step_idx);
  CHECK(exe_desc_ptr);
  auto body = exe_desc_ptr->getBody();
  // determine a set of device ids that this query will use
  std::vector<InputDescriptor> input_descs;
  std::list<std::shared_ptr<const InputColDescriptor>> input_col_descs;
  executor_->clearDevicesToUse();
  auto co_copied = co;
  if (co_copied.device_type == ExecutorDeviceType::GPU &&
      should_force_cpu_for_query_step(body)) {
    co_copied.device_type = ExecutorDeviceType::CPU;
  }
  if (!(dynamic_cast<const RelLogicalValues*>(body) ||
        dynamic_cast<const RelModify*>(body))) {
    auto body_for_metadata_gen = get_body_for_device_selection_metadata(body);
    CHECK(body_for_metadata_gen);
    auto input_to_nest_level = get_input_nest_levels(body_for_metadata_gen, {});
    std::tie(input_descs, input_col_descs, std::ignore) =
        get_input_desc(body_for_metadata_gen, input_to_nest_level, {});
    const auto input_table_info = get_table_infos(input_descs, executor_);
    executor_->determineAvailableDevicesToProcessQuery(
        body, input_table_info, step_idx, co_copied.device_type);
  }
#if HAVE_CUDA
  const bool initialized_cuda_allocator =
      co_copied.device_type == ExecutorDeviceType::GPU;
  if (initialized_cuda_allocator) {
    executor_->initializeCudaAllocator();
  }
  ScopeGuard resetCudaAllocator = [this, initialized_cuda_allocator]() {
    if (initialized_cuda_allocator) {
      executor_->clearCudaAllocator();
    }
  };
#endif

  bool const skip_device_id_selection = true;
  size_t shard_count{0};
  auto merge_type = [&shard_count](const RelAlgNode* body) -> MergeType {
    return node_is_aggregate(body) && !shard_count ? MergeType::Reduce : MergeType::Union;
  };
  const auto sort = dynamic_cast<const RelSort*>(body);
  if (sort) {
    check_sort_node_source_constraint(sort);
    auto order_entries = sort->getOrderEntries();
    const auto source_work_unit = createSortInputWorkUnit(sort, order_entries, eo);
    shard_count =
        GroupByAndAggregate::shard_count_for_top_groups(source_work_unit.exe_unit);
    if (!shard_count) {
      // Skip sorting here; execute only the sort input node and sort later.
      CHECK_EQ(size_t(1), sort->inputCount());
      const auto source = sort->getInput(0);
      if (sort->collationCount() || node_is_aggregate(source)) {
        auto temp_seq = RaExecutionSequence(std::make_unique<RaExecutionDesc>(source));
        CHECK_EQ(temp_seq.size(), size_t(1));
        ExecutionOptions eo_copy = eo;
        eo_copy.just_validate = eo.just_validate || sort->isEmptyResult();
        const auto merge = merge_type(source);
        // A local Top-N is not a bound on the groups that win after reduction.
        return {executeRelAlgSubSeq(temp_seq,
                                    std::make_pair(0, 1),
                                    co_copied,
                                    eo_copy,
                                    skip_device_id_selection,
                                    nullptr,
                                    0,
                                    merge == MergeType::Reduce
                                        ? SortInfo()
                                        : source_work_unit.exe_unit.sort_info),
                merge,
                source->getId(),
                false};
      }
    }
  }
  QueryStepExecutionResult query_step_result{
      ExecutionResult{}, merge_type(body), body->getId(), false};
  try {
    query_step_result.result = executeRelAlgSubSeq(seq,
                                                   std::make_pair(step_idx, step_idx + 1),
                                                   co_copied,
                                                   eo,
                                                   skip_device_id_selection,
                                                   render_info,
                                                   queue_time_ms_);
  } catch (QueryMustRunOnCpu const& e) {
    CHECK_EQ(co_copied.device_type, ExecutorDeviceType::GPU);
    co_copied.device_type = ExecutorDeviceType::CPU;
    LOG(INFO) << "Retry the query via CPU mode";
    bool const skip_device_id_selection_for_cpu_retry = false;
    query_step_result.result = executeRelAlgSubSeq(seq,
                                                   std::make_pair(step_idx, step_idx + 1),
                                                   co_copied,
                                                   eo,
                                                   skip_device_id_selection_for_cpu_retry,
                                                   render_info,
                                                   queue_time_ms_);
  }
  if (post_execution_callback_) {
    VLOG(1) << "Running post execution callback.";
    (*post_execution_callback_)();
  }
  return query_step_result;
}

void RelAlgExecutor::prepareLeafExecution(
    const AggregatedColRange& agg_col_range,
    const StringDictionaryGenerations& string_dictionary_generations,
    const TableGenerations& table_generations) {
  // capture the lock acquistion time
  auto clock_begin = timer_start();
  if (g_enable_dynamic_watchdog || g_enable_runtime_query_interrupt) {
    executor_->resetInterrupt();
  }
  queue_time_ms_ = timer_stop(clock_begin);
  executor_->row_set_mem_owner_ = std::make_shared<RowSetMemoryOwner>(
      Executor::getArenaBlockSize(), executor_->executor_id_);
  executor_->row_set_mem_owner_->setDictionaryGenerations(string_dictionary_generations);
  executor_->table_generations_ = table_generations;
  executor_->agg_col_range_cache_ = agg_col_range;
  intra_query_result_cache_.clear();
  projection_result_cache_.clear();
  compound_projection_result_cache_.clear();
  aggregate_prefix_result_cache_.clear();
  prefiltered_filter_result_cache_.clear();
  column_cache_.clear();
  result_set_column_cache_.clear();
}

void RelAlgExecutor::resetSequenceState() {
  decltype(temporary_tables_)().swap(temporary_tables_);
  temporary_table_source_nodes_.clear();
  temporary_table_source_info_.clear();
  intra_query_result_cache_.clear();
  projection_result_cache_.clear();
  compound_projection_result_cache_.clear();
  aggregate_prefix_result_cache_.clear();
  prefiltered_filter_result_cache_.clear();
  column_cache_.clear();
  result_set_column_cache_.clear();
}

ExecutionResult RelAlgExecutor::executeRelAlgSeq(const RaExecutionSequence& seq,
                                                 const CompilationOptions& co,
                                                 const ExecutionOptions& eo,
                                                 RenderInfo* render_info,
                                                 const int64_t queue_time_ms,
                                                 const bool with_existing_temp_tables) {
  INJECT_TIMER(executeRelAlgSeq);
  auto timer = DEBUG_TIMER(__func__);
  if (!with_existing_temp_tables) {
    resetSequenceState();
  }
  ScopeGuard clear_result_set_column_cache = [this] { result_set_column_cache_.clear(); };
  decltype(target_exprs_owned_)().swap(target_exprs_owned_);
  decltype(left_deep_join_info_)().swap(left_deep_join_info_);
  executor_->temporary_tables_ = &temporary_tables_;

  time(&now_);
  CHECK(!seq.empty());

  auto get_descriptor_count = [&seq, &eo]() -> size_t {
    if (eo.just_explain) {
      if (dynamic_cast<const RelLogicalValues*>(seq.getDescriptor(0)->getBody())) {
        // run the logical values descriptor to generate the result set, then the next
        // descriptor to generate the explain
        CHECK_GE(seq.size(), size_t(2));
        return 2;
      } else {
        return 1;
      }
    } else {
      return seq.size();
    }
  };

  const auto exec_desc_count = get_descriptor_count();
  auto eo_copied = eo;
  if (seq.hasQueryStepForUnion()) {
    // we currently do not support resultset recycling when an input query
    // contains union (all) operation
    eo_copied.keep_result = false;
  }

  // we have to register resultset(s) of the skipped query step(s) as temporary table
  // before executing the remaining query steps
  // since they may be required during the query processing
  // i.e., get metadata of the target expression from the skipped query step
  if (g_allow_query_step_skipping) {
    for (const auto& kv : seq.getSkippedQueryStepCacheKeys()) {
      const auto cached_res =
          executor_->getResultSetRecyclerHolder().getCachedQueryResultSet(kv.second);
      CHECK(cached_res);
      addTemporaryTable(kv.first, cached_res);
    }
  }

  const auto num_steps = exec_desc_count - 1;
  const bool skip_device_id_selection = false;
  for (size_t i = 0; i < exec_desc_count; i++) {
    auto const node_id = seq.getDescriptor(i)->getBody()->getId();
    VLOG(1) << "Executing query step " << i << " / " << num_steps
            << " (node_id: " << node_id << ")";
    try {
      executeRelAlgStep(seq,
                        i,
                        co,
                        eo_copied,
                        skip_device_id_selection,
                        (i == num_steps) ? render_info : nullptr,
                        queue_time_ms,
                        SortInfo());
    } catch (const QueryMustRunOnCpu&) {
      // Do not allow per-step retry unless the flag is enabled.
      CHECK(co.device_type == ExecutorDeviceType::GPU);
      if (!g_allow_query_step_cpu_retry) {
        throw;
      }
      LOG(INFO) << "Retrying current query step " << i << " / " << num_steps
                << " on CPU (node_id: " << node_id << ")";
      const auto co_cpu = CompilationOptions::makeCpuOnly(co);
      if (render_info && i == num_steps) {
        // only render on the last step
        render_info->forceNonInSitu();
      }
      bool const skip_device_id_selection_for_cpu_retry = false;
      executeRelAlgStep(seq,
                        i,
                        co_cpu,
                        eo_copied,
                        skip_device_id_selection_for_cpu_retry,
                        (i == num_steps) ? render_info : nullptr,
                        queue_time_ms,
                        SortInfo());
    } catch (const NativeExecutionError&) {
      if (!g_enable_interop) {
        throw;
      }
      auto eo_extern = eo_copied;
      eo_extern.executor_type = ::ExecutorType::Extern;
      auto exec_desc_ptr = seq.getDescriptor(i);
      const auto body = exec_desc_ptr->getBody();
      const auto compound = dynamic_cast<const RelCompound*>(body);
      if (compound && (compound->getGroupByCount() || compound->isAggregate())) {
        LOG(INFO) << "Also failed to run the query using interoperability";
        throw;
      }
      executeRelAlgStep(seq,
                        i,
                        co,
                        eo_extern,
                        skip_device_id_selection,
                        (i == num_steps) ? render_info : nullptr,
                        queue_time_ms,
                        SortInfo());
    }
    if (i == 0 && deferred_scalar_ &&
        !resolveDeferredScalar(seq.getDescriptor(i)->getResult(), eo)) {
      throw RetrySeparateSum{};
    }
  }

  return seq.getDescriptor(num_steps)->getResult();
}

ExecutionResult RelAlgExecutor::executeRelAlgSubSeq(
    const RaExecutionSequence& seq,
    const std::pair<size_t, size_t> interval,
    const CompilationOptions& co,
    const ExecutionOptions& eo,
    const bool skip_device_id_selection,
    RenderInfo* render_info,
    const int64_t queue_time_ms,
    const SortInfo& root_sort_info) {
  INJECT_TIMER(executeRelAlgSubSeq);
  executor_->temporary_tables_ = &temporary_tables_;
  decltype(left_deep_join_info_)().swap(left_deep_join_info_);
  time(&now_);
  const SortInfo empty_sort_info;
  for (size_t i = interval.first; i < interval.second; i++) {
    const SortInfo& step_sort_info =
        i == interval.second - 1 ? root_sort_info : empty_sort_info;
    // only render on the last step
    try {
      executeRelAlgStep(seq,
                        i,
                        co,
                        eo,
                        skip_device_id_selection,
                        (i == interval.second - 1) ? render_info : nullptr,
                        queue_time_ms,
                        step_sort_info);
    } catch (const QueryMustRunOnCpu&) {
      // Do not allow per-step retry unless the flag is enabled.
      CHECK(co.device_type == ExecutorDeviceType::GPU);
      if (!g_allow_query_step_cpu_retry) {
        throw;
      }
      LOG(INFO) << "Retrying current query step " << i << " on CPU";
      const auto co_cpu = CompilationOptions::makeCpuOnly(co);
      if (render_info && i == interval.second - 1) {
        render_info->forceNonInSitu();
      }
      bool const skip_device_id_selection_for_cpu_retry = false;
      executeRelAlgStep(seq,
                        i,
                        co_cpu,
                        eo,
                        skip_device_id_selection_for_cpu_retry,
                        (i == interval.second - 1) ? render_info : nullptr,
                        queue_time_ms,
                        step_sort_info);
    }
  }

  return seq.getDescriptor(interval.second - 1)->getResult();
}

namespace {
bool can_fuse_aggregate_input_project(const RelAggregate* aggregate,
                                      const RelProject* project);
std::optional<ResultSetEntryFilter> make_result_set_entry_filter(
    const RelFilter* filter,
    const RelAlgNode* source_node);
std::optional<ResultSetEntryFilter> make_result_set_entry_filter_for_next_node(
    const RelAlgNode* next_node,
    const RelAlgNode* source_node);

bool execution_unit_requires_materialized_temporary_result_columns(
    const RelAlgExecutionUnit& ra_exe_unit,
    const TemporaryTables& temporary_tables) {
  for (const auto& input_desc : ra_exe_unit.input_descs) {
    if (input_desc.getSourceType() != InputSourceType::RESULT) {
      continue;
    }
    const auto input_table_id = input_desc.getTableKey().table_id;
    const auto input_result_it = temporary_tables.find(input_table_id);
    if (input_result_it == temporary_tables.end() || !input_result_it->second) {
      continue;
    }
    const auto& input_result = input_result_it->second;
    const auto& target_infos = input_result->getTargetInfos();
    const auto all_targets_are_aggregates =
        !target_infos.empty() &&
        std::all_of(target_infos.begin(), target_infos.end(), [](const auto& target) {
          return target.is_agg;
        });
    if (all_targets_are_aggregates) {
      return true;
    }
  }
  return false;
}

void handle_query_hint(RegisteredQueryHint const& query_hints,
                       ExecutionOptions& eo,
                       CompilationOptions& co) {
  auto columnar_output_hint_enabled = false;
  auto rowwise_output_hint_enabled = false;
  if (query_hints.isHintRegistered(QueryHint::kCpuMode)) {
    VLOG(1) << "A user forces to run the query on the CPU execution mode";
    co.device_type = ExecutorDeviceType::CPU;
  }
  if (query_hints.isHintRegistered(QueryHint::kKeepResult)) {
    if (!g_enable_data_recycler) {
      VLOG(1) << "A user enables keeping query resultset but is skipped since data "
                 "recycler is disabled";
    }
    if (!g_use_query_resultset_cache) {
      VLOG(1) << "A user enables keeping query resultset but is skipped since query "
                 "resultset recycler is disabled";
    } else {
      VLOG(1) << "A user enables keeping query resultset";
      eo.keep_result = true;
    }
  }
  if (query_hints.isHintRegistered(QueryHint::kKeepTableFuncResult)) {
    // we use this hint within the function 'executeTableFunction`
    if (!g_enable_data_recycler) {
      VLOG(1) << "A user enables keeping table function's resultset but is skipped "
                 "since data recycler is disabled";
    }
    if (!g_use_query_resultset_cache) {
      VLOG(1) << "A user enables keeping table function's resultset but is skipped "
                 "since query resultset recycler is disabled";
    } else {
      VLOG(1) << "A user enables keeping table function's resultset";
      eo.keep_result = true;
    }
  }
  if (query_hints.isHintRegistered(QueryHint::kWatchdog)) {
    if (!eo.with_watchdog) {
      VLOG(1) << "A user enables watchdog for this query";
      eo.with_watchdog = true;
    }
  }
  if (query_hints.isHintRegistered(QueryHint::kWatchdogOff)) {
    if (eo.with_watchdog) {
      VLOG(1) << "A user disables watchdog for this query";
      eo.with_watchdog = false;
    }
  }
  if (query_hints.isHintRegistered(QueryHint::kDynamicWatchdog)) {
    if (!eo.with_dynamic_watchdog) {
      VLOG(1) << "A user enables dynamic watchdog for this query";
      eo.with_watchdog = true;
    }
  }
  if (query_hints.isHintRegistered(QueryHint::kDynamicWatchdogOff)) {
    if (eo.with_dynamic_watchdog) {
      VLOG(1) << "A user disables dynamic watchdog for this query";
      eo.with_watchdog = false;
    }
  }
  if (query_hints.isHintRegistered(QueryHint::kQueryTimeLimit)) {
    std::ostringstream oss;
    oss << "A user sets query time limit to " << query_hints.query_time_limit << " ms";
    eo.dynamic_watchdog_time_limit = query_hints.query_time_limit;
    if (!eo.with_dynamic_watchdog) {
      eo.with_dynamic_watchdog = true;
      oss << " (and system automatically enables dynamic watchdog to activate the "
             "given \"query_time_limit\" hint)";
    }
    VLOG(1) << oss.str();
  }
  if (query_hints.isHintRegistered(QueryHint::kAllowLoopJoin)) {
    VLOG(1) << "A user enables loop join";
    eo.allow_loop_joins = true;
  }
  if (query_hints.isHintRegistered(QueryHint::kDisableLoopJoin)) {
    VLOG(1) << "A user disables loop join";
    eo.allow_loop_joins = false;
  }
  if (query_hints.isHintRegistered(QueryHint::kMaxJoinHashTableSize)) {
    eo.max_join_hash_table_size = query_hints.max_join_hash_table_size;
    VLOG(1) << "A user forces the maximum size of a join hash table as "
            << eo.max_join_hash_table_size << " bytes";
  }
  if (query_hints.isHintRegistered(QueryHint::kOptCudaBlockAndGridSizes)) {
    if (query_hints.isHintRegistered(QueryHint::kCudaGridSize) ||
        query_hints.isHintRegistered(QueryHint::kCudaBlockSize)) {
      VLOG(1) << "Skip query hint \"opt_cuda_grid_and_block_size\" when at least one "
                 "of the following query hints are given simultaneously: "
                 "\"cuda_block_size\" and \"cuda_grid_size_multiplier\"";
    } else {
      VLOG(1) << "A user enables optimization of cuda block and grid sizes";
      eo.optimize_cuda_block_and_grid_sizes = true;
    }
  }
  if (query_hints.isHintRegistered(QueryHint::kTableReorderingOff)) {
    // disable table reordering if `table_reordering_off` is enabled
    VLOG(1) << "A user disables table reordering listed in the FROM clause";
    eo.table_reordering = false;
  }
  if (query_hints.isHintRegistered(QueryHint::kColumnarOutput)) {
    VLOG(1) << "A user forces the query to run with columnar output";
    columnar_output_hint_enabled = true;
  } else if (query_hints.isHintRegistered(QueryHint::kRowwiseOutput)) {
    VLOG(1) << "A user forces the query to run with rowwise output";
    rowwise_output_hint_enabled = true;
  }
  auto columnar_output_enabled = eo.output_columnar_hint ? !rowwise_output_hint_enabled
                                                         : columnar_output_hint_enabled;
  eo.output_columnar_hint = columnar_output_enabled;
}

}  // namespace

void RelAlgExecutor::executeRelAlgStep(const RaExecutionSequence& seq,
                                       const size_t step_idx,
                                       const CompilationOptions& co,
                                       const ExecutionOptions& eo,
                                       bool skip_device_id_selection,
                                       RenderInfo* render_info,
                                       const int64_t queue_time_ms,
                                       const SortInfo& root_sort_info) {
  INJECT_TIMER(executeRelAlgStep);
  auto timer = DEBUG_TIMER(__func__);
  auto exec_desc_ptr = seq.getDescriptor(step_idx);
  CHECK(exec_desc_ptr);
  auto& exec_desc = *exec_desc_ptr;
  const auto body = exec_desc.getBody();
  if (body->isNop()) {
    handleNop(exec_desc);
    return;
  }
  ExecutionOptions eo_copied = eo;
  CompilationOptions co_copied = co;
  eo_copied.accepts_wide_decimal_result = eo.accepts_wide_decimal_result && !render_info;
  const bool materializes_for_later_step = step_idx + 1 < seq.size();
  if (g_enable_result_reduction_pipeline && materializes_for_later_step &&
      co_copied.device_type == ExecutorDeviceType::GPU && co_copied.allow_lazy_fetch &&
      (g_enable_deferred_lazy_fetch || dynamic_cast<const RelCompound*>(body) ||
       dynamic_cast<const RelProject*>(body))) {
    co_copied.allow_lazy_fetch = false;
  }
  eo_copied.defer_gpu_result_cpu_materialization =
      g_enable_result_reduction_pipeline && materializes_for_later_step &&
      co_copied.device_type == ExecutorDeviceType::GPU &&
      (dynamic_cast<const RelCompound*>(body) || dynamic_cast<const RelProject*>(body));
  eo_copied.materializes_for_later_step = materializes_for_later_step;
  eo_copied.with_watchdog =
      eo.with_watchdog && (step_idx == 0 || dynamic_cast<const RelProject*>(body));
  eo_copied.outer_fragment_indices =
      step_idx == 0 ? eo.outer_fragment_indices : std::vector<size_t>();

  auto target_node = body;
  auto query_plan_dag_hash = body->getQueryPlanDagHash();
  const auto sort_body = dynamic_cast<const RelSort*>(body);
  if (sort_body) {
    check_sort_node_source_constraint(sort_body);
    target_node = sort_body->getInput(0);
    query_plan_dag_hash = QueryPlanDagExtractor::applyLimitClauseToCacheKey(
        target_node->getQueryPlanDagHash(), SortInfo::createFromSortNode(sort_body));
  } else {
    query_plan_dag_hash = QueryPlanDagExtractor::applyLimitClauseToCacheKey(
        target_node->getQueryPlanDagHash(), SortInfo());
  }
  auto query_hints = get_query_hint_for_work_unit(query_dag_.get(), target_node);
  if (sort_body) {
    const auto sort_hints = get_query_hint_for_work_unit(query_dag_.get(), sort_body);
    if (sort_hints.isAnyQueryHintDelivered()) {
      query_hints = query_hints.isAnyQueryHintDelivered() ? (query_hints || sort_hints)
                                                          : sort_hints;
    }
  }
  if (query_hints.isAnyQueryHintDelivered()) {
    handle_query_hint(query_hints, eo_copied, co_copied);
  }

  setHasStepForUnion(seq.hasQueryStepForUnion());
  const bool recycler_enabled = canUseResultsetCache(eo);
  const bool local_reuse_enabled = g_enable_result_reduction_pipeline &&
                                   !eo.just_explain && !eo.just_validate && !render_info;
  const bool layout_reusable = !(recycler_enabled || local_reuse_enabled) ||
                               !has_context_dependent_decimal_output(body);
  const bool can_use_local_result_reuse = local_reuse_enabled && layout_reusable;
  const bool can_use_intra_query_cache = can_use_local_result_reuse;
  const auto can_reuse_shape = [&](const ExecutionResult& result) {
    // A subsequence can return early and a no-op aggregate forwards its input.
    // Trimming targets_meta does not trim the physical result they publish.
    return result.getDataPtr() && result.getDataPtr()->colCount() == body->size();
  };
  std::vector<QueryPlanHash> intra_query_cache_keys;
  if (can_use_intra_query_cache) {
    if (has_valid_query_plan_dag(body)) {
      intra_query_cache_keys.push_back(query_plan_dag_hash);
    }
    const auto structural_cache_key = get_structural_query_step_cache_key(body);
    if (structural_cache_key != query_plan_dag_hash) {
      intra_query_cache_keys.push_back(structural_cache_key);
    }
  }
  if (can_use_intra_query_cache) {
    for (const auto cache_key : intra_query_cache_keys) {
      const auto cached_result_it = intra_query_result_cache_.find(cache_key);
      if (cached_result_it != intra_query_result_cache_.end() &&
          can_reuse_shape(cached_result_it->second)) {
        body->setOutputMetainfo(cached_result_it->second.getTargetsMeta());
        exec_desc.setResult(cached_result_it->second);
        addTemporaryTable(-body->getId(), exec_desc.getResult().getDataPtr(), body);
        return;
      }
    }
  }
  const auto remember_query_step_result = [&]() {
    if (can_use_intra_query_cache && exec_desc.getResult().getDataPtr()) {
      for (const auto cache_key : intra_query_cache_keys) {
        intra_query_result_cache_.emplace(cache_key, exec_desc.getResult());
      }
    }
  };
  if (dynamic_cast<const RelFilter*>(body)) {
    const auto prefiltered_it = prefiltered_filter_result_cache_.find(body->getId());
    if (prefiltered_it != prefiltered_filter_result_cache_.end() &&
        can_reuse_shape(prefiltered_it->second)) {
      body->setOutputMetainfo(prefiltered_it->second.getTargetsMeta());
      exec_desc.setResult(prefiltered_it->second);
      prefiltered_filter_result_cache_.erase(prefiltered_it);
      addTemporaryTable(-body->getId(), exec_desc.getResult().getDataPtr(), body);
      remember_query_step_result();
      return;
    }
  }
  const auto remember_simple_project_result = [&]() {
    const auto project = dynamic_cast<const RelProject*>(body);
    if (!can_use_intra_query_cache || !project || !project->isSimple() ||
        !exec_desc.getResult().getDataPtr() || project->inputCount() != 1) {
      return;
    }
    auto target_expr_hashes = get_simple_project_expr_hashes(project);
    if (target_expr_hashes.empty() && project->size() > 0) {
      return;
    }
    projection_result_cache_[project->getInput(0)->toHash()].push_back(
        {std::move(target_expr_hashes),
         exec_desc.getResult().getTargetsMeta(),
         exec_desc.getResult()});
  };
  const auto find_prefix_project_result = [&]() -> std::optional<ExecutionResult> {
    const auto project = dynamic_cast<const RelProject*>(body);
    if (!can_use_intra_query_cache || !project || !project->isSimple() ||
        project->inputCount() != 1) {
      return std::nullopt;
    }
    const auto target_expr_hashes = get_simple_project_expr_hashes(project);
    if (target_expr_hashes.empty() && project->size() > 0) {
      return std::nullopt;
    }
    const auto cache_it = projection_result_cache_.find(project->getInput(0)->toHash());
    if (cache_it == projection_result_cache_.end()) {
      return std::nullopt;
    }
    const ProjectionResultCacheEntry* best_match = nullptr;
    for (const auto& entry : cache_it->second) {
      if (!can_reuse_shape(entry.result) ||
          entry.target_expr_hashes.size() < target_expr_hashes.size() ||
          entry.targets_meta.size() < entry.target_expr_hashes.size() ||
          !std::equal(target_expr_hashes.begin(),
                      target_expr_hashes.end(),
                      entry.target_expr_hashes.begin())) {
        continue;
      }
      if (!best_match ||
          entry.target_expr_hashes.size() < best_match->target_expr_hashes.size()) {
        best_match = &entry;
      }
    }
    if (!best_match) {
      return std::nullopt;
    }
    auto targets_meta =
        get_project_prefix_targets_meta(project, best_match->targets_meta);
    return ExecutionResult(best_match->result.getDataPtr(), targets_meta);
  };
  const auto remember_compound_projection_prefix_result =
      [&](const RelCompound* compound, const ExecutionResult& result) {
        if (!can_use_intra_query_cache || !compound || compound->isAggregate() ||
            !result.getDataPtr()) {
          return;
        }
        const auto cache_key = get_compound_projection_prefix_cache_key(compound);
        if (!cache_key) {
          return;
        }
        compound_projection_result_cache_[*cache_key].push_back(
            {get_compound_target_expr_hashes(compound), result.getTargetsMeta(), result});
      };
  const auto find_compound_projection_prefix_result =
      [&]() -> std::optional<ExecutionResult> {
    const auto compound = dynamic_cast<const RelCompound*>(body);
    if (!can_use_intra_query_cache || !compound || compound->isAggregate()) {
      return std::nullopt;
    }
    const auto cache_key = get_compound_projection_prefix_cache_key(compound);
    if (!cache_key) {
      return std::nullopt;
    }
    const auto cache_it = compound_projection_result_cache_.find(*cache_key);
    if (cache_it == compound_projection_result_cache_.end()) {
      return std::nullopt;
    }
    const auto target_expr_hashes = get_compound_target_expr_hashes(compound);
    const ProjectionResultCacheEntry* best_match = nullptr;
    for (const auto& entry : cache_it->second) {
      if (!can_reuse_shape(entry.result) ||
          entry.target_expr_hashes.size() < target_expr_hashes.size() ||
          entry.targets_meta.size() < entry.target_expr_hashes.size() ||
          !std::equal(target_expr_hashes.begin(),
                      target_expr_hashes.end(),
                      entry.target_expr_hashes.begin())) {
        continue;
      }
      if (!best_match ||
          entry.target_expr_hashes.size() < best_match->target_expr_hashes.size()) {
        best_match = &entry;
      }
    }
    if (!best_match) {
      return std::nullopt;
    }
    auto targets_meta =
        get_compound_prefix_targets_meta(compound, best_match->targets_meta);
    return ExecutionResult(best_match->result.getDataPtr(), targets_meta);
  };
  const auto remember_aggregate_prefix_result = [&](const RelCompound* compound,
                                                    const ExecutionResult& result) {
    if (!can_use_local_result_reuse || !compound || !compound->isAggregate() ||
        !result.getDataPtr()) {
      return;
    }
    const auto cache_key = get_compound_aggregate_prefix_cache_key(compound);
    if (!cache_key) {
      return;
    }
    aggregate_prefix_result_cache_[*cache_key].push_back(
        {get_compound_target_expr_hashes(compound), result.getTargetsMeta(), result});
  };
  const auto find_aggregate_prefix_result = [&]() -> std::optional<ExecutionResult> {
    const auto compound = dynamic_cast<const RelCompound*>(body);
    if (!can_use_local_result_reuse || !compound || !compound->isAggregate()) {
      return std::nullopt;
    }
    const auto cache_key = get_compound_aggregate_prefix_cache_key(compound);
    if (!cache_key) {
      return std::nullopt;
    }
    const auto cache_it = aggregate_prefix_result_cache_.find(*cache_key);
    if (cache_it == aggregate_prefix_result_cache_.end()) {
      return std::nullopt;
    }
    const auto target_expr_hashes = get_compound_target_expr_hashes(compound);
    const AggregatePrefixResultCacheEntry* best_match = nullptr;
    for (const auto& entry : cache_it->second) {
      if (!can_reuse_shape(entry.result) ||
          entry.target_expr_hashes.size() < target_expr_hashes.size() ||
          entry.targets_meta.size() < entry.target_expr_hashes.size() ||
          !std::equal(target_expr_hashes.begin(),
                      target_expr_hashes.end(),
                      entry.target_expr_hashes.begin())) {
        continue;
      }
      if (!best_match ||
          entry.target_expr_hashes.size() < best_match->target_expr_hashes.size()) {
        best_match = &entry;
      }
    }
    if (!best_match) {
      return std::nullopt;
    }
    auto targets_meta =
        get_compound_prefix_targets_meta(compound, best_match->targets_meta);
    return ExecutionResult(best_match->result.getDataPtr(), targets_meta);
  };
  // let's check whether we have a cached query resultset of the input query
  // note that the resultset recycling for a top sort node query will be handled
  // within executeSort(body) function
  if (layout_reusable && recycler_enabled && has_valid_query_plan_dag(body) &&
      !dynamic_cast<const RelSort*>(body)) {
    if (auto cached_resultset =
            executor_->getResultSetRecyclerHolder().getCachedQueryResultSet(
                query_plan_dag_hash)) {
      VLOG(1) << "recycle resultset of the root node " << body->getId()
              << " from resultset cache";
      body->setOutputMetainfo(cached_resultset->getTargetMetaInfo());
      if (render_info) {
        std::vector<std::shared_ptr<Analyzer::Expr>>& cached_target_exprs =
            executor_->getResultSetRecyclerHolder().getTargetExprs(query_plan_dag_hash);
        std::vector<Analyzer::Expr*> copied_target_exprs;
        for (const auto& expr : cached_target_exprs) {
          copied_target_exprs.push_back(expr.get());
        }
        build_render_targets(
            *render_info, copied_target_exprs, cached_resultset->getTargetMetaInfo());
      }
      exec_desc.setResult({cached_resultset, cached_resultset->getTargetMetaInfo()});
      addTemporaryTable(-body->getId(), exec_desc.getResult().getDataPtr(), body);
      return;
    }
  }
  if (auto prefix_project_result = find_prefix_project_result()) {
    body->setOutputMetainfo(prefix_project_result->getTargetsMeta());
    exec_desc.setResult(*prefix_project_result);
    addTemporaryTable(-body->getId(), exec_desc.getResult().getDataPtr(), body);
    remember_query_step_result();
    return;
  }
  if (auto compound_projection_result = find_compound_projection_prefix_result()) {
    body->setOutputMetainfo(compound_projection_result->getTargetsMeta());
    exec_desc.setResult(*compound_projection_result);
    addTemporaryTable(-body->getId(), exec_desc.getResult().getDataPtr(), body);
    remember_query_step_result();
    return;
  }
  if (auto aggregate_prefix_result = find_aggregate_prefix_result()) {
    body->setOutputMetainfo(aggregate_prefix_result->getTargetsMeta());
    exec_desc.setResult(*aggregate_prefix_result);
    addTemporaryTable(-body->getId(), exec_desc.getResult().getDataPtr(), body);
    remember_query_step_result();
    return;
  }
  if (const auto project_body = dynamic_cast<const RelProject*>(body)) {
    const auto next_step_idx = step_idx + 1;
    const auto next_aggregate = next_step_idx < seq.size()
                                    ? dynamic_cast<const RelAggregate*>(
                                          seq.getDescriptor(next_step_idx)->getBody())
                                    : nullptr;
    if (can_fuse_aggregate_input_project(next_aggregate, project_body)) {
      createProjectWorkUnit(project_body, SortInfo(), eo_copied);
      return;
    }
  }

  // determine a set of device ids that this query will use for single-node env
  // note that dist-mode determines device_ids before entering this function
  // i.e., RelAlgExecutor::executeRelAlgQuerySingleStep
  // in such case, `skip_device_id_selection` is set to true and we skip this process
  if (co_copied.device_type == ExecutorDeviceType::GPU &&
      should_force_cpu_for_query_step(body)) {
    co_copied.device_type = ExecutorDeviceType::CPU;
  }
  if (!skip_device_id_selection) {
    std::vector<InputDescriptor> input_descs;
    std::list<std::shared_ptr<const InputColDescriptor>> input_col_descs;
    executor_->clearDevicesToUse();
    if (!(dynamic_cast<const RelLogicalValues*>(body) ||
          dynamic_cast<const RelModify*>(body))) {
      auto body_for_metadata_gen = get_body_for_device_selection_metadata(body);
      CHECK(body_for_metadata_gen);
      auto input_to_nest_level = get_input_nest_levels(body_for_metadata_gen, {});
      std::tie(input_descs, input_col_descs, std::ignore) =
          get_input_desc(body_for_metadata_gen, input_to_nest_level, {});
      const auto input_table_info = get_table_infos(input_descs, executor_);
      executor_->determineAvailableDevicesToProcessQuery(
          body, input_table_info, step_idx, co_copied.device_type);
    }
#if HAVE_CUDA
    if (co_copied.device_type == ExecutorDeviceType::GPU) {
      executor_->initializeCudaAllocator();
    }
#endif
  }
#if HAVE_CUDA
  const bool initialized_cuda_allocator =
      !skip_device_id_selection && co_copied.device_type == ExecutorDeviceType::GPU;
  ScopeGuard resetCudaAllocator = [this, initialized_cuda_allocator]() {
    if (initialized_cuda_allocator) {
      executor_->clearCudaAllocator();
    }
  };
#endif

  const auto make_next_filter_for_aggregate = [&](const RelAlgNode* aggregate_node)
      -> std::pair<const RelAlgNode*, std::optional<ResultSetEntryFilter>> {
    const auto next_step_idx = step_idx + 1;
    const auto next_node = next_step_idx < seq.size()
                               ? seq.getDescriptor(next_step_idx)->getBody()
                               : nullptr;
    if (!g_enable_result_reduction_pipeline) {
      return {next_node, std::nullopt};
    }
    auto entry_filter =
        make_result_set_entry_filter_for_next_node(next_node, aggregate_node);
    return {next_node, std::move(entry_filter)};
  };
  const auto next_node_consumes_source = [](const RelAlgNode* next_node,
                                            const RelAlgNode* source_node) {
    if (!next_node || !source_node) {
      return false;
    }
    const auto same_node = [](const RelAlgNode* lhs, const RelAlgNode* rhs) {
      return lhs && rhs && (lhs == rhs || lhs->getId() == rhs->getId());
    };
    std::vector<const RelAlgNode*> stack{next_node};
    std::unordered_set<const RelAlgNode*> visited;
    while (!stack.empty()) {
      const auto current_node = stack.back();
      stack.pop_back();
      if (!current_node || !visited.insert(current_node).second) {
        continue;
      }
      if (same_node(current_node, source_node)) {
        return true;
      }
      for (size_t input_idx = 0; input_idx < current_node->inputCount(); ++input_idx) {
        stack.push_back(current_node->getInput(input_idx));
      }
    }
    return false;
  };
  std::function<bool(const RelAlgNode*, const RelAlgNode*)>
      next_node_can_consume_device_resident_result =
          [&](const RelAlgNode* next_node, const RelAlgNode* source_node) {
            if (!next_node_consumes_source(next_node, source_node)) {
              return false;
            }
            const auto sort = dynamic_cast<const RelSort*>(next_node);
            if (sort) {
              if (sort->getLimit().has_value()) {
                return true;
              }
              CHECK_EQ(size_t(1), sort->inputCount());
              return next_node_can_consume_device_resident_result(sort->getInput(0),
                                                                  source_node);
            }
            return dynamic_cast<const RelFilter*>(next_node) ||
                   dynamic_cast<const RelProject*>(next_node) ||
                   dynamic_cast<const RelAggregate*>(next_node) ||
                   dynamic_cast<const RelCompound*>(next_node) ||
                   dynamic_cast<const RelJoin*>(next_node) ||
                   dynamic_cast<const RelLeftDeepInnerJoin*>(next_node);
          };
  const auto downstream_node_can_consume_device_resident_result =
      [&](const RelAlgNode* source_node) {
        if (!g_enable_result_reduction_pipeline) {
          return false;
        }
        for (auto future_step_idx = step_idx + 1; future_step_idx < seq.size();
             ++future_step_idx) {
          const auto future_node = seq.getDescriptor(future_step_idx)->getBody();
          if (!next_node_consumes_source(future_node, source_node)) {
            continue;
          }
          if (next_node_can_consume_device_resident_result(future_node, source_node)) {
            return true;
          }
        }
        return false;
      };
  const auto downstream_device_resident_output_columns =
      [&](const RelAlgNode* source_node) {
        std::vector<size_t> column_indices;
        if (!g_enable_result_reduction_pipeline || !source_node) {
          return column_indices;
        }
        const auto source_table_id = -static_cast<int32_t>(source_node->getId());
        for (auto future_step_idx = step_idx + 1; future_step_idx < seq.size();
             ++future_step_idx) {
          const auto future_node = seq.getDescriptor(future_step_idx)->getBody();
          if (!next_node_can_consume_device_resident_result(future_node, source_node) ||
              should_force_cpu_for_query_step(future_node) ||
              dynamic_cast<const RelLogicalValues*>(future_node) ||
              dynamic_cast<const RelModify*>(future_node)) {
            continue;
          }
          const auto metadata_node = get_body_for_device_selection_metadata(future_node);
          if (!metadata_node) {
            continue;
          }
          if (const auto aggregate = dynamic_cast<const RelAggregate*>(metadata_node)) {
            CHECK_EQ(size_t(1), aggregate->inputCount());
            const auto aggregate_input = aggregate->getInput(0);
            const auto append_source_column = [&](const unsigned input_idx) {
              const auto resolved_input =
                  resolve_output_reference_for_descriptor(aggregate_input, input_idx);
              const auto resolved_source = resolved_input.getSourceNode();
              if (resolved_source && (resolved_source == source_node ||
                                      resolved_source->getId() == source_node->getId())) {
                column_indices.push_back(resolved_input.getIndex());
              }
            };
            for (size_t group_idx = 0; group_idx < aggregate->getGroupByCount();
                 ++group_idx) {
              append_source_column(static_cast<unsigned>(group_idx));
            }
            for (const auto& agg_expr : aggregate->getAggExprs()) {
              for (size_t operand_idx = 0; operand_idx < agg_expr->size();
                   ++operand_idx) {
                const auto input_idx = agg_expr->getOperand(operand_idx);
                CHECK_GE(input_idx, 0);
                append_source_column(static_cast<unsigned>(input_idx));
              }
            }
            continue;
          }
          const auto input_to_nest_level = get_input_nest_levels(metadata_node, {});
          std::list<std::shared_ptr<const InputColDescriptor>> input_columns;
          std::tie(std::ignore, input_columns, std::ignore) =
              get_input_desc(metadata_node, input_to_nest_level, {});
          for (const auto& input_column : input_columns) {
            CHECK(input_column);
            if (input_column->getScanDesc().getTableKey().table_id == source_table_id &&
                input_column->getColId() >= 0) {
              column_indices.push_back(static_cast<size_t>(input_column->getColId()));
            }
          }
        }
        std::sort(column_indices.begin(), column_indices.end());
        column_indices.erase(std::unique(column_indices.begin(), column_indices.end()),
                             column_indices.end());
        return column_indices;
      };

  const auto prefilter_aggregate_result_for_next_filter =
      [&](const RelAlgNode* next_node,
          const std::optional<ResultSetEntryFilter>& entry_filter,
          ExecutionResult aggregate_result) -> ExecutionResult {
    if (entry_filter) {
      auto rows = aggregate_result.getDataPtr();
      if (rows) {
        if (rows->isEntryFilterApplied()) {
          if (dynamic_cast<const RelFilter*>(next_node)) {
            prefiltered_filter_result_cache_[next_node->getId()] = aggregate_result;
          }
        } else if (auto filtered_rows =
                       rows->compactBaselineHashForReduction(0, &*entry_filter)) {
          aggregate_result = ExecutionResult(std::move(filtered_rows),
                                             aggregate_result.getTargetsMeta());
          if (dynamic_cast<const RelFilter*>(next_node)) {
            prefiltered_filter_result_cache_[next_node->getId()] = aggregate_result;
          }
        } else if (auto compacted_rows = rows->compactBaselineHashForReduction(0)) {
          aggregate_result = ExecutionResult(std::move(compacted_rows),
                                             aggregate_result.getTargetsMeta());
        }
      }
    }
    return aggregate_result;
  };

  const auto compound = dynamic_cast<const RelCompound*>(body);
  if (compound) {
    if (compound->isDeleteViaSelect()) {
      executeDelete(compound, co_copied, eo_copied, queue_time_ms);
    } else if (compound->isUpdateViaSelect()) {
      executeUpdate(compound, co_copied, eo_copied, queue_time_ms);
    } else {
      // Do not translate a downstream predicate until its scalar is available.
      const auto [next_filter_node, entry_filter] =
          compound->isAggregate() && !deferred_scalar_
              ? make_next_filter_for_aggregate(compound)
              : std::pair<const RelAlgNode*, std::optional<ResultSetEntryFilter>>{
                    nullptr, std::nullopt};
      const auto defer_gpu_host_storage =
          downstream_node_can_consume_device_resident_result(compound);
      // The structural check above only visits input edges and node kinds.
      // Keep both producer columns (key and SUM) without looking through
      // the consumer's unresolved expressions to prune either one.
      const auto device_resident_output_columns =
          deferred_scalar_ ? (defer_gpu_host_storage ? std::vector<size_t>{0, 1}
                                                     : std::vector<size_t>{})
                           : downstream_device_resident_output_columns(compound);
      auto compound_result = executeCompound(compound,
                                             co_copied,
                                             eo_copied,
                                             render_info,
                                             queue_time_ms,
                                             entry_filter ? &*entry_filter : nullptr,
                                             defer_gpu_host_storage,
                                             device_resident_output_columns,
                                             root_sort_info);
      if (!compound_result.isFilterPushDownEnabled() && compound->isAggregate()) {
        compound_result = prefilter_aggregate_result_for_next_filter(
            next_filter_node, entry_filter, std::move(compound_result));
      }
      exec_desc.setResult(compound_result);
      VLOG(3) << "Returned from executeCompound(), addTemporaryTable("
              << static_cast<int>(-compound->getId()) << ", ...)"
              << " exec_desc.getResult().getDataPtr()->rowCount()="
              << exec_desc.getResult().getDataPtr()->rowCount();
      if (exec_desc.getResult().isFilterPushDownEnabled()) {
        return;
      }
      addTemporaryTable(-compound->getId(), exec_desc.getResult().getDataPtr(), compound);
      remember_query_step_result();
      if (!entry_filter.has_value()) {
        remember_compound_projection_prefix_result(compound, exec_desc.getResult());
        remember_aggregate_prefix_result(compound, exec_desc.getResult());
      }
    }
    return;
  }
  const auto project = dynamic_cast<const RelProject*>(body);
  if (project) {
    if (project->isDeleteViaSelect()) {
      executeDelete(project, co_copied, eo_copied, queue_time_ms);
    } else if (project->isUpdateViaSelect()) {
      executeUpdate(project, co_copied, eo_copied, queue_time_ms);
    } else {
      std::optional<size_t> prev_count;
      // Skip the intermediate count optimization when the previous execution descriptor
      // may not hold the aggregated result.
      if (g_skip_intermediate_count && step_idx > 0) {
        // If the previous node produced a reliable count, skip the pre-flight count.
        RelAlgNode const* const prev_body = project->getInput(0);
        if (shared::dynamic_castable_to_any<RelCompound, RelLogicalValues>(prev_body)) {
          if (RaExecutionDesc const* const prev_exec_desc =
                  prev_body->hasContextData()
                      ? prev_body->getContextData()
                      : seq.getDescriptorByBodyId(prev_body->getId(), step_idx - 1)) {
            const auto& prev_exe_result = prev_exec_desc->getResult();
            const auto prev_result = prev_exe_result.getRows();
            if (prev_result) {
              prev_count = prev_result->rowCount();
              VLOG(3) << "Setting output row count for projection node to previous node ("
                      << prev_exec_desc->getBody()->toString(
                             RelRexToStringConfig::defaults())
                      << ") to " << *prev_count;
            }
          }
        }
      }
      const auto device_resident_output_columns =
          downstream_device_resident_output_columns(project);
      exec_desc.setResult(executeProject(project,
                                         co_copied,
                                         eo_copied,
                                         render_info,
                                         queue_time_ms,
                                         prev_count,
                                         device_resident_output_columns));
      VLOG(3) << "Returned from executeProject(), addTemporaryTable("
              << static_cast<int>(-project->getId()) << ", ...)"
              << " exec_desc.getResult().getDataPtr()->rowCount()="
              << exec_desc.getResult().getDataPtr()->rowCount();
      if (exec_desc.getResult().isFilterPushDownEnabled()) {
        return;
      }
      addTemporaryTable(-project->getId(), exec_desc.getResult().getDataPtr(), project);
      remember_query_step_result();
      remember_simple_project_result();
    }
    return;
  }
  const auto aggregate = dynamic_cast<const RelAggregate*>(body);
  if (aggregate) {
    const auto [next_filter_node, entry_filter] =
        make_next_filter_for_aggregate(aggregate);
    const auto defer_gpu_host_storage =
        downstream_node_can_consume_device_resident_result(aggregate);
    const auto device_resident_output_columns =
        downstream_device_resident_output_columns(aggregate);
    auto aggregate_result = executeAggregate(aggregate,
                                             co_copied,
                                             eo_copied,
                                             render_info,
                                             queue_time_ms,
                                             entry_filter ? &*entry_filter : nullptr,
                                             defer_gpu_host_storage,
                                             device_resident_output_columns,
                                             root_sort_info);
    exec_desc.setResult(prefilter_aggregate_result_for_next_filter(
        next_filter_node, entry_filter, std::move(aggregate_result)));
    addTemporaryTable(-aggregate->getId(), exec_desc.getResult().getDataPtr(), aggregate);
    remember_query_step_result();
    return;
  }
  const auto filter = dynamic_cast<const RelFilter*>(body);
  if (filter) {
    exec_desc.setResult(
        executeFilter(filter, co_copied, eo_copied, render_info, queue_time_ms));
    addTemporaryTable(-filter->getId(), exec_desc.getResult().getDataPtr(), filter);
    remember_query_step_result();
    return;
  }
  const auto sort = dynamic_cast<const RelSort*>(body);
  if (sort) {
    exec_desc.setResult(
        executeSort(sort, co_copied, eo_copied, render_info, queue_time_ms));
    if (exec_desc.getResult().isFilterPushDownEnabled()) {
      return;
    }
    addTemporaryTable(-sort->getId(), exec_desc.getResult().getDataPtr(), sort);
    remember_query_step_result();
    return;
  }
  const auto logical_values = dynamic_cast<const RelLogicalValues*>(body);
  if (logical_values) {
    exec_desc.setResult(executeLogicalValues(logical_values, eo_copied));
    addTemporaryTable(
        -logical_values->getId(), exec_desc.getResult().getDataPtr(), logical_values);
    remember_query_step_result();
    return;
  }
  const auto modify = dynamic_cast<const RelModify*>(body);
  if (modify) {
    exec_desc.setResult(executeModify(modify, eo_copied));
    return;
  }
  const auto logical_union = dynamic_cast<const RelLogicalUnion*>(body);
  if (logical_union) {
    exec_desc.setResult(executeUnion(
        logical_union, seq, co_copied, eo_copied, render_info, queue_time_ms));
    addTemporaryTable(
        -logical_union->getId(), exec_desc.getResult().getDataPtr(), logical_union);
    remember_query_step_result();
    return;
  }
  const auto table_func = dynamic_cast<const RelTableFunction*>(body);
  if (table_func) {
    exec_desc.setResult(
        executeTableFunction(table_func, co_copied, eo_copied, queue_time_ms));
    addTemporaryTable(
        -table_func->getId(), exec_desc.getResult().getDataPtr(), table_func);
    remember_query_step_result();
    return;
  }
  LOG(FATAL) << "Unhandled body type: "
             << body->toString(RelRexToStringConfig::defaults());
}

void RelAlgExecutor::handleNop(RaExecutionDesc& ed) {
  // just set the result of the previous node as the result of no op
  auto body = ed.getBody();
  CHECK(dynamic_cast<const RelAggregate*>(body));
  CHECK_EQ(size_t(1), body->inputCount());
  const auto input = body->getInput(0);
  body->setOutputMetainfo(input->getOutputMetainfo());
  const auto it = temporary_tables_.find(-input->getId());
  CHECK(it != temporary_tables_.end());
  // set up temp table as it could be used by the outer query or next step
  addTemporaryTable(-body->getId(), it->second, body);

  ed.setResult({it->second, input->getOutputMetainfo()});
}

namespace {

size_t get_scalar_sources_size(const RelCompound* compound) {
  return compound->getScalarSourcesSize();
}

size_t get_scalar_sources_size(const RelProject* project) {
  return project->size();
}

size_t get_scalar_sources_size(const RelTableFunction* table_func) {
  return table_func->getTableFuncInputsSize();
}

const RexScalar* scalar_at(const size_t i, const RelCompound* compound) {
  return compound->getScalarSource(i);
}

const RexScalar* scalar_at(const size_t i, const RelProject* project) {
  return project->getProjectAt(i);
}

const RexScalar* scalar_at(const size_t i, const RelTableFunction* table_func) {
  return table_func->getTableFuncInputAt(i);
}

std::shared_ptr<Analyzer::Expr> set_transient_dict(
    const std::shared_ptr<Analyzer::Expr> expr) {
  const auto& ti = expr->get_type_info();
  if (!ti.is_string() || ti.get_compression() != kENCODING_NONE) {
    return expr;
  }
  auto transient_dict_ti = ti;
  transient_dict_ti.set_compression(kENCODING_DICT);
  transient_dict_ti.set_comp_param(TRANSIENT_DICT_ID);
  transient_dict_ti.setStringDictKey(shared::StringDictKey::kTransientDictKey);
  transient_dict_ti.set_fixed_size();
  return expr->add_cast(transient_dict_ti);
}

void set_transient_dict_maybe(
    std::vector<std::shared_ptr<Analyzer::Expr>>& scalar_sources,
    const std::shared_ptr<Analyzer::Expr>& expr) {
  try {
    scalar_sources.push_back(set_transient_dict(fold_expr(expr.get())));
  } catch (...) {
    scalar_sources.push_back(fold_expr(expr.get()));
  }
}

std::shared_ptr<Analyzer::Expr> cast_dict_to_none(
    const std::shared_ptr<Analyzer::Expr>& input) {
  const auto& input_ti = input->get_type_info();
  if (input_ti.is_string() && input_ti.get_compression() == kENCODING_DICT) {
    return input->add_cast(SQLTypeInfo(kTEXT, input_ti.get_notnull()));
  }
  return input;
}

const RelAlgNode* terminal_node(RelAlgDag* dag) {
  // Single-step execution and nested subqueries can have a hint-only DAG.
  return dag && !dag->getNodes().empty() ? dag->getNodes().back().get() : nullptr;
}

bool is_final_result_input(const RelAlgNode* root, const RelAlgNode* node) {
  const auto* sort = dynamic_cast<const RelSort*>(root);
  return root == node || (sort && sort->inputCount() == 1 && sort->getInput(0) == node);
}

// Build the product from the original factors, before ordinary arithmetic
// translation coerces them to a common type. SQL casts remain part of each factor.
std::shared_ptr<Analyzer::BinOper> wide_decimal_product(
    const RexScalar* rex,
    const RelAlgTranslator& translator,
    const bool for_sum,
    const unsigned depth = 0) {
  const auto* op = dynamic_cast<const RexOperator*>(rex);
  if (!op || op->getOperator() != kMULTIPLY || op->size() != 2 || depth >= 2) {
    return nullptr;
  }
  const auto factor = [&](const RexScalar* source) -> std::shared_ptr<Analyzer::Expr> {
    if (const auto* child = dynamic_cast<const RexOperator*>(source);
        child && child->getOperator() == kMULTIPLY) {
      return wide_decimal_product(source, translator, for_sum, depth + 1);
    }
    return translator.translate(source);
  };
  auto lhs = factor(op->getOperand(0));
  auto rhs = factor(op->getOperand(1));
  if (!Analyzer::BinOper::supports_wide_decimal_product(lhs.get(), rhs.get())) {
    return nullptr;
  }
  if (!for_sum && !depth &&
      lhs->get_type_info().get_dimension() + rhs->get_type_info().get_dimension() <=
          std::numeric_limits<int64_t>::digits10) {
    return nullptr;
  }
  return Analyzer::BinOper::make_wide_decimal_product(std::move(lhs), std::move(rhs));
}

std::shared_ptr<Analyzer::Expr> wide_decimal_target(const RexScalar* rex,
                                                    const RelAlgTranslator& translator,
                                                    bool for_sum) {
  const auto* op = dynamic_cast<const RexOperator*>(rex);
  if (op && op->getOperator() == kCAST && op->size() == 1) {
    auto dest = op->getType();
    if (dest.is_decimal() && dest.get_dimension() > 0 &&
        dest.get_dimension() <= std::numeric_limits<int64_t>::digits10) {
      if (auto product = wide_decimal_product(op->getOperand(0), translator, for_sum)) {
        dest.set_notnull(product->get_type_info().get_notnull());
        return makeExpr<Analyzer::UOper>(dest, false, kCAST, std::move(product));
      }
    }
    return nullptr;
  }
  return wide_decimal_product(rex, translator, for_sum);
}

bool is_decimal_product_input(const RexScalar* rex, const RelAlgTranslator& translator) {
  auto op = dynamic_cast<const RexOperator*>(rex);
  if (op && op->getOperator() == kCAST && op->size() == 1 && op->getType().is_decimal()) {
    op = dynamic_cast<const RexOperator*>(op->getOperand(0));
  }
  return op && op->getOperator() == kMULTIPLY && op->size() == 2 &&
         translator.translate(op->getOperand(0))->get_type_info().is_decimal() &&
         translator.translate(op->getOperand(1))->get_type_info().is_decimal();
}

template <class RA>
std::vector<std::shared_ptr<Analyzer::Expr>> translate_scalar_sources(
    const RA* ra_node,
    const RelAlgTranslator& translator,
    const ::ExecutorType executor_type,
    const bool terminal_projection = false) {
  std::vector<std::shared_ptr<Analyzer::Expr>> scalar_sources;
  const size_t scalar_sources_size = get_scalar_sources_size(ra_node);
  VLOG(3) << "get_scalar_sources_size("
          << ra_node->toString(RelRexToStringConfig::defaults())
          << ") = " << scalar_sources_size;
  for (size_t i = 0; i < scalar_sources_size; ++i) {
    const auto scalar_rex = scalar_at(i, ra_node);
    if (dynamic_cast<const RexRef*>(scalar_rex)) {
      // RexRef are synthetic scalars we append at the end of the real ones
      // for the sake of taking memory ownership, no real work needed here.
      continue;
    }

    if (terminal_projection) {
      if (auto product = wide_decimal_target(scalar_rex, translator, false)) {
        scalar_sources.push_back(std::move(product));
        continue;
      }
    }
    const auto scalar_expr =
        rewrite_array_elements(translator.translate(scalar_rex).get());
    const auto rewritten_expr = rewrite_expr(scalar_expr.get());
    if (executor_type == ExecutorType::Native) {
      set_transient_dict_maybe(scalar_sources, rewritten_expr);
    } else if (executor_type == ExecutorType::TableFunctions) {
      scalar_sources.push_back(fold_expr(rewritten_expr.get()));
    } else {
      scalar_sources.push_back(cast_dict_to_none(fold_expr(rewritten_expr.get())));
    }
  }

  return scalar_sources;
}

template <class RA>
std::vector<std::shared_ptr<Analyzer::Expr>> translate_scalar_sources_for_update(
    const RA* ra_node,
    const RelAlgTranslator& translator,
    int32_t tableId,
    const Catalog_Namespace::Catalog& cat,
    const ColumnNameList& colNames,
    size_t starting_projection_column_idx) {
  std::vector<std::shared_ptr<Analyzer::Expr>> scalar_sources;
  for (size_t i = 0; i < get_scalar_sources_size(ra_node); ++i) {
    const auto scalar_rex = scalar_at(i, ra_node);
    if (dynamic_cast<const RexRef*>(scalar_rex)) {
      // RexRef are synthetic scalars we append at the end of the real ones
      // for the sake of taking memory ownership, no real work needed here.
      continue;
    }

    std::shared_ptr<Analyzer::Expr> translated_expr;
    if (i >= starting_projection_column_idx && i < get_scalar_sources_size(ra_node) - 1) {
      translated_expr = cast_to_column_type(translator.translate(scalar_rex),
                                            tableId,
                                            cat,
                                            colNames[i - starting_projection_column_idx]);
    } else {
      translated_expr = translator.translate(scalar_rex);
    }
    const auto scalar_expr = rewrite_array_elements(translated_expr.get());
    const auto rewritten_expr = rewrite_expr(scalar_expr.get());
    set_transient_dict_maybe(scalar_sources, rewritten_expr);
  }

  return scalar_sources;
}

std::list<std::shared_ptr<Analyzer::Expr>> translate_groupby_exprs(
    const RelCompound* compound,
    const std::vector<std::shared_ptr<Analyzer::Expr>>& scalar_sources) {
  if (!compound->isAggregate()) {
    return {nullptr};
  }
  std::list<std::shared_ptr<Analyzer::Expr>> groupby_exprs;
  for (size_t group_idx = 0; group_idx < compound->getGroupByCount(); ++group_idx) {
    groupby_exprs.push_back(set_transient_dict(scalar_sources[group_idx]));
  }
  return groupby_exprs;
}

std::list<std::shared_ptr<Analyzer::Expr>> translate_groupby_exprs(
    const RelAggregate* aggregate,
    const std::vector<std::shared_ptr<Analyzer::Expr>>& scalar_sources) {
  std::list<std::shared_ptr<Analyzer::Expr>> groupby_exprs;
  for (size_t group_idx = 0; group_idx < aggregate->getGroupByCount(); ++group_idx) {
    groupby_exprs.push_back(set_transient_dict(scalar_sources[group_idx]));
  }
  return groupby_exprs;
}

QualsConjunctiveForm translate_quals(const RelCompound* compound,
                                     const RelAlgTranslator& translator) {
  const auto filter_rex = compound->getFilterExpr();
  const auto filter_expr = filter_rex ? translator.translate(filter_rex) : nullptr;
  return filter_expr ? qual_to_conjunctive_form(fold_expr(filter_expr.get()))
                     : QualsConjunctiveForm{};
}

std::vector<Analyzer::Expr*> translate_targets(
    std::vector<std::shared_ptr<Analyzer::Expr>>& target_exprs_owned,
    const std::vector<std::shared_ptr<Analyzer::Expr>>& scalar_sources,
    const std::list<std::shared_ptr<Analyzer::Expr>>& groupby_exprs,
    const RelCompound* compound,
    const RelAlgTranslator& translator,
    const ExecutorType executor_type,
    const bool terminal_native,
    const bool local_native) {
  std::vector<Analyzer::Expr*> target_exprs;
  for (size_t i = 0; i < compound->size(); ++i) {
    const auto target_rex = compound->getTargetExpr(i);
    const auto target_rex_agg = dynamic_cast<const RexAgg*>(target_rex);
    std::shared_ptr<Analyzer::Expr> target_expr;
    if (target_rex_agg) {
      const auto kind = target_rex_agg->getKind();
      const bool average =
          g_enable_scalable_decimal_ops && kind == kAVG && !target_rex_agg->isDistinct();
      if (target_rex_agg->size() == 1 &&
          (average ||
           (terminal_native && ((kind == kSUM && !target_rex_agg->isDistinct()) ||
                                shared::is_any<kMIN, kMAX>(kind))))) {
        const size_t idx = target_rex_agg->getOperand(0);
        if (auto product = wide_decimal_target(
                compound->getScalarSource(idx), translator, kind == kSUM || average)) {
          if (average && !local_native) {
            throw std::runtime_error(
                "Scalable DECIMAL product AVG requires a local native aggregate");
          }
          // Another aggregate can consume the same source with different semantics.
          auto aggregate_sources = scalar_sources;
          aggregate_sources.at(idx) = std::move(product);
          target_expr =
              RelAlgTranslator::translateAggregateRex(target_rex_agg, aggregate_sources);
        } else if (average &&
                   is_decimal_product_input(compound->getScalarSource(idx), translator)) {
          throw std::runtime_error(
              "Unsupported DECIMAL product for scalable AVG: expected two or three "
              "DECIMAL factors of precision <= 18 and combined scale <= 38");
        }
      }
      if (!target_expr) {
        target_expr =
            RelAlgTranslator::translateAggregateRex(target_rex_agg, scalar_sources);
      }
    } else {
      const auto target_rex_scalar = dynamic_cast<const RexScalar*>(target_rex);
      const auto target_rex_ref = dynamic_cast<const RexRef*>(target_rex_scalar);
      if (target_rex_ref) {
        const auto ref_idx = target_rex_ref->getIndex();
        CHECK_GE(ref_idx, size_t(1));
        CHECK_LE(ref_idx, groupby_exprs.size());
        const auto groupby_expr = *std::next(groupby_exprs.begin(), ref_idx - 1);
        target_expr = var_ref(groupby_expr.get(), Analyzer::Var::kGROUPBY, ref_idx);
      } else if (!terminal_native || !(target_expr = wide_decimal_target(
                                           target_rex_scalar, translator, false))) {
        target_expr =
            rewrite_array_elements(translator.translate(target_rex_scalar).get());
        auto rewritten_expr = rewrite_expr(target_expr.get());
        target_expr = fold_expr(rewritten_expr.get());
        if (executor_type == ExecutorType::Native) {
          try {
            target_expr = set_transient_dict(target_expr);
          } catch (...) {
            // noop
          }
        } else {
          target_expr = cast_dict_to_none(target_expr);
        }
      }
    }
    CHECK(target_expr);
    target_exprs_owned.push_back(target_expr);
    target_exprs.push_back(target_expr.get());
  }
  return target_exprs;
}

std::vector<Analyzer::Expr*> translate_targets(
    std::vector<std::shared_ptr<Analyzer::Expr>>& target_exprs_owned,
    const std::vector<std::shared_ptr<Analyzer::Expr>>& scalar_sources,
    const std::list<std::shared_ptr<Analyzer::Expr>>& groupby_exprs,
    const RelAggregate* aggregate,
    const RelAlgTranslator& translator) {
  std::vector<Analyzer::Expr*> target_exprs;
  size_t group_key_idx = 1;
  for (const auto& groupby_expr : groupby_exprs) {
    auto target_expr =
        var_ref(groupby_expr.get(), Analyzer::Var::kGROUPBY, group_key_idx++);
    target_exprs_owned.push_back(target_expr);
    target_exprs.push_back(target_expr.get());
  }

  for (const auto& target_rex_agg : aggregate->getAggExprs()) {
    auto target_expr =
        RelAlgTranslator::translateAggregateRex(target_rex_agg.get(), scalar_sources);
    CHECK(target_expr);
    target_expr = fold_expr(target_expr.get());
    target_exprs_owned.push_back(target_expr);
    target_exprs.push_back(target_expr.get());
  }
  return target_exprs;
}

bool is_count_distinct(const Analyzer::Expr* expr) {
  const auto agg_expr = dynamic_cast<const Analyzer::AggExpr*>(expr);
  return agg_expr && agg_expr->get_is_distinct();
}

bool is_agg(const Analyzer::Expr* expr) {
  const auto agg_expr = dynamic_cast<const Analyzer::AggExpr*>(expr);
  if (agg_expr && agg_expr->get_contains_agg()) {
    auto agg_type = agg_expr->get_aggtype();
    if (shared::is_any<SQLAgg::kMIN,
                       SQLAgg::kMAX,
                       SQLAgg::kSUM,
                       SQLAgg::kSUM_IF,
                       SQLAgg::kAVG>(agg_type)) {
      return true;
    }
  }
  return false;
}

inline SQLTypeInfo get_logical_type_for_expr(const Analyzer::Expr* expr) {
  if (is_count_distinct(expr)) {
    return SQLTypeInfo(kBIGINT, true);
  } else if (is_agg(expr)) {
    return get_nullable_logical_type_info(expr->get_type_info());
  }
  return get_logical_type_info(expr->get_type_info());
}

template <class RA>
std::vector<TargetMetaInfo> get_targets_meta(
    const RA* ra_node,
    const std::vector<Analyzer::Expr*>& target_exprs) {
  std::vector<TargetMetaInfo> targets_meta;
  CHECK_EQ(ra_node->size(), target_exprs.size());
  for (size_t i = 0; i < ra_node->size(); ++i) {
    CHECK(target_exprs[i]);
    // TODO(alex): remove the count distinct type fixup.
    auto ti = get_logical_type_for_expr(target_exprs[i]);
    targets_meta.emplace_back(
        ra_node->getFieldName(i), ti, target_exprs[i]->get_type_info());
  }
  return targets_meta;
}

template <>
std::vector<TargetMetaInfo> get_targets_meta(
    const RelFilter* filter,
    const std::vector<Analyzer::Expr*>& target_exprs) {
  RelAlgNode const* input0 = filter->getInput(0);
  if (auto const* input = dynamic_cast<RelCompound const*>(input0)) {
    return get_targets_meta(input, target_exprs);
  } else if (auto const* input = dynamic_cast<RelProject const*>(input0)) {
    return get_targets_meta(input, target_exprs);
  } else if (auto const* input = dynamic_cast<RelLogicalUnion const*>(input0)) {
    return get_targets_meta(input, target_exprs);
  } else if (auto const* input = dynamic_cast<RelAggregate const*>(input0)) {
    return get_targets_meta(input, target_exprs);
  } else if (auto const* input = dynamic_cast<RelScan const*>(input0)) {
    return get_targets_meta(input, target_exprs);
  } else if (auto const* input = dynamic_cast<RelLogicalValues const*>(input0)) {
    return get_targets_meta(input, target_exprs);
  }
  UNREACHABLE() << "Unhandled node type: "
                << input0->toString(RelRexToStringConfig::defaults());
  return {};
}

}  // namespace

void RelAlgExecutor::executeUpdate(const RelAlgNode* node,
                                   const CompilationOptions& co_in,
                                   const ExecutionOptions& eo_in,
                                   const int64_t queue_time_ms) {
  CHECK(node);
  auto timer = DEBUG_TIMER(__func__);

  auto co = co_in;
  co.hoist_literals = false;  // disable literal hoisting as it interferes with dict
                              // encoded string updates

  auto execute_update_for_node = [this, &co, &eo_in](const auto node,
                                                     auto& work_unit,
                                                     const bool is_aggregate) {
    auto table_descriptor = node->getModifiedTableDescriptor();
    CHECK(table_descriptor);
    table_descriptor->checkStorageCompressionWriteAllowed();
    if (node->isVarlenUpdateRequired() && !table_descriptor->hasDeletedCol) {
      throw std::runtime_error(
          "UPDATE queries involving variable length columns are only supported on tables "
          "with the vacuum attribute set to 'delayed'");
    }

    auto catalog = node->getModifiedTableCatalog();
    CHECK(catalog);
    Executor::clearExternalCaches(true, table_descriptor, catalog->getDatabaseId());

    dml_transaction_parameters_ =
        std::make_unique<UpdateTransactionParameters>(table_descriptor,
                                                      *catalog,
                                                      node->getTargetColumns(),
                                                      node->getOutputMetainfo(),
                                                      node->isVarlenUpdateRequired());

    const auto table_infos = get_table_infos(work_unit.exe_unit, executor_);

    auto execute_update_ra_exe_unit =
        [this, &co, &eo_in, &table_infos, &table_descriptor, &node, catalog](
            const RelAlgExecutionUnit& ra_exe_unit, const bool is_aggregate) {
          CompilationOptions co_project = CompilationOptions::makeCpuOnly(co);

          auto eo = eo_in;
          if (dml_transaction_parameters_->tableIsTemporary()) {
            eo.output_columnar_hint = true;
            co_project.allow_lazy_fetch = false;
            co_project.filter_on_deleted_column =
                false;  // project the entire delete column for columnar update
          }

          auto update_transaction_parameters = dynamic_cast<UpdateTransactionParameters*>(
              dml_transaction_parameters_.get());
          update_transaction_parameters->setInputSourceNode(node);
          CHECK(update_transaction_parameters);
          auto update_callback = yieldUpdateCallback(*update_transaction_parameters);
          try {
            auto table_update_metadata =
                executor_->executeUpdate(ra_exe_unit,
                                         table_infos,
                                         table_descriptor,
                                         co_project,
                                         eo,
                                         *catalog,
                                         executor_->row_set_mem_owner_,
                                         update_callback,
                                         is_aggregate);
            update_transaction_parameters->publishDictionaryUpdates();
            post_execution_callback_ = [table_update_metadata, this, catalog]() {
              dml_transaction_parameters_->finalizeTransaction(*catalog);
              TableOptimizer table_optimizer{
                  dml_transaction_parameters_->getTableDescriptor(), executor_, *catalog};
              table_optimizer.vacuumFragmentsAboveMinSelectivity(table_update_metadata);
            };
          } catch (const QueryExecutionError& e) {
            throw std::runtime_error(getErrorMessageFromCode(e.getErrorCode()));
          }
        };

    if (dml_transaction_parameters_->tableIsTemporary()) {
      // hold owned target exprs during execution if rewriting
      auto query_rewrite = std::make_unique<QueryRewriter>(table_infos, executor_);
      // rewrite temp table updates to generate the full column by moving the where
      // clause into a case if such a rewrite is not possible, bail on the update
      // operation build an expr for the update target
      auto update_transaction_params =
          dynamic_cast<UpdateTransactionParameters*>(dml_transaction_parameters_.get());
      CHECK(update_transaction_params);
      const auto td = update_transaction_params->getTableDescriptor();
      CHECK(td);
      const auto update_column_names = update_transaction_params->getUpdateColumnNames();
      if (update_column_names.size() > 1) {
        throw std::runtime_error(
            "Multi-column update is not yet supported for temporary tables.");
      }

      const auto cd =
          catalog->getMetadataForColumn(td->tableId, update_column_names.front());
      CHECK(cd);
      auto projected_column_to_update = makeExpr<Analyzer::ColumnVar>(
          cd->columnType,
          shared::ColumnKey{catalog->getDatabaseId(), td->tableId, cd->columnId},
          0);
      const auto rewritten_exe_unit = query_rewrite->rewriteColumnarUpdate(
          work_unit.exe_unit, projected_column_to_update);
      if (rewritten_exe_unit.target_exprs.front()->get_type_info().is_varlen()) {
        throw std::runtime_error(
            "Variable length updates not yet supported on temporary tables.");
      }
      execute_update_ra_exe_unit(rewritten_exe_unit, is_aggregate);
    } else {
      execute_update_ra_exe_unit(work_unit.exe_unit, is_aggregate);
    }
  };

  if (auto compound = dynamic_cast<const RelCompound*>(node)) {
    auto work_unit = createCompoundWorkUnit(compound, SortInfo(), eo_in);

    execute_update_for_node(compound, work_unit, compound->isAggregate());
  } else if (auto project = dynamic_cast<const RelProject*>(node)) {
    auto work_unit = createProjectWorkUnit(project, SortInfo(), eo_in);

    if (project->isSimple()) {
      CHECK_EQ(size_t(1), project->inputCount());
      const auto input_ra = project->getInput(0);
      if (dynamic_cast<const RelSort*>(input_ra)) {
        const auto& input_table =
            get_temporary_table(&temporary_tables_, -input_ra->getId());
        CHECK(input_table);
        work_unit.exe_unit.scan_limit = input_table->rowCount();
      }
    }
    if (project->hasWindowFunctionExpr() || project->hasPushedDownWindowExpr()) {
      // the first condition means this project node has at least one window function
      // and the second condition indicates that this project node falls into
      // one of the following cases:
      // 1) window function expression on a multi-fragmented table
      // 2) window function expression is too complex to evaluate without codegen:
      // i.e., sum(x+y+z) instead of sum(x) -> we currently do not support codegen to
      // evaluate such a complex window function expression
      // 3) nested window function expression
      // but currently we do not support update on a multi-fragmented table having
      // window function, so the second condition only refers to non-fragmented table with
      // cases 2) or 3)
      // if at least one of two conditions satisfy, we must compute corresponding window
      // context before entering `execute_update_for_node` to properly update the table
      ColumnCacheMap column_cache;
      if (co.device_type == ExecutorDeviceType::GPU) {
        // window function is currently only supported by CPU
        // todo: relax this after landing window function on GPU
        executor_->fixupAvailableDevicesToProcessForCpuQuery();
      }
      co.device_type = ExecutorDeviceType::CPU;
      computeWindow(work_unit, co, eo_in, column_cache, queue_time_ms);
    }
    execute_update_for_node(project, work_unit, false);
  } else {
    throw std::runtime_error("Unsupported parent node for update: " +
                             node->toString(RelRexToStringConfig::defaults()));
  }
}

void RelAlgExecutor::executeDelete(const RelAlgNode* node,
                                   const CompilationOptions& co,
                                   const ExecutionOptions& eo_in,
                                   const int64_t queue_time_ms) {
  CHECK(node);
  auto timer = DEBUG_TIMER(__func__);

  auto execute_delete_for_node = [this, &co, &eo_in](const auto node,
                                                     auto& work_unit,
                                                     const bool is_aggregate) {
    auto* table_descriptor = node->getModifiedTableDescriptor();
    CHECK(table_descriptor);
    table_descriptor->checkStorageCompressionWriteAllowed();
    if (!table_descriptor->hasDeletedCol) {
      throw std::runtime_error(
          "DELETE queries are only supported on tables with the vacuum attribute set to "
          "'delayed'");
    }

    const auto catalog = node->getModifiedTableCatalog();
    CHECK(catalog);
    Executor::clearExternalCaches(false, table_descriptor, catalog->getDatabaseId());

    const auto table_infos = get_table_infos(work_unit.exe_unit, executor_);

    auto execute_delete_ra_exe_unit =
        [this, &table_infos, &table_descriptor, &eo_in, &co, catalog](
            const auto& exe_unit, const bool is_aggregate) {
          dml_transaction_parameters_ =
              std::make_unique<DeleteTransactionParameters>(table_descriptor, *catalog);
          auto delete_params = dynamic_cast<DeleteTransactionParameters*>(
              dml_transaction_parameters_.get());
          CHECK(delete_params);
          auto delete_callback = yieldDeleteCallback(*delete_params);
          CompilationOptions co_delete = CompilationOptions::makeCpuOnly(co);

          auto eo = eo_in;
          if (dml_transaction_parameters_->tableIsTemporary()) {
            eo.output_columnar_hint = true;
            co_delete.filter_on_deleted_column =
                false;  // project the entire delete column for columnar update
          } else {
            CHECK_EQ(exe_unit.target_exprs.size(), size_t(1));
          }

          try {
            auto table_update_metadata =
                executor_->executeUpdate(exe_unit,
                                         table_infos,
                                         table_descriptor,
                                         co_delete,
                                         eo,
                                         *catalog,
                                         executor_->row_set_mem_owner_,
                                         delete_callback,
                                         is_aggregate);
            post_execution_callback_ = [table_update_metadata, this, catalog]() {
              dml_transaction_parameters_->finalizeTransaction(*catalog);
              TableOptimizer table_optimizer{
                  dml_transaction_parameters_->getTableDescriptor(), executor_, *catalog};
              table_optimizer.vacuumFragmentsAboveMinSelectivity(table_update_metadata);
            };
          } catch (const QueryExecutionError& e) {
            throw std::runtime_error(getErrorMessageFromCode(e.getErrorCode()));
          }
        };

    if (table_is_temporary(table_descriptor)) {
      auto query_rewrite = std::make_unique<QueryRewriter>(table_infos, executor_);
      const auto cd = catalog->getDeletedColumn(table_descriptor);
      CHECK(cd);
      auto delete_column_expr = makeExpr<Analyzer::ColumnVar>(
          cd->columnType,
          shared::ColumnKey{
              catalog->getDatabaseId(), table_descriptor->tableId, cd->columnId},
          0);
      const auto rewritten_exe_unit =
          query_rewrite->rewriteColumnarDelete(work_unit.exe_unit, delete_column_expr);
      execute_delete_ra_exe_unit(rewritten_exe_unit, is_aggregate);
    } else {
      execute_delete_ra_exe_unit(work_unit.exe_unit, is_aggregate);
    }
  };

  if (auto compound = dynamic_cast<const RelCompound*>(node)) {
    const auto work_unit = createCompoundWorkUnit(compound, SortInfo(), eo_in);
    execute_delete_for_node(compound, work_unit, compound->isAggregate());
  } else if (auto project = dynamic_cast<const RelProject*>(node)) {
    auto work_unit = createProjectWorkUnit(project, SortInfo(), eo_in);
    if (project->isSimple()) {
      CHECK_EQ(size_t(1), project->inputCount());
      const auto input_ra = project->getInput(0);
      if (dynamic_cast<const RelSort*>(input_ra)) {
        const auto& input_table =
            get_temporary_table(&temporary_tables_, -input_ra->getId());
        CHECK(input_table);
        work_unit.exe_unit.scan_limit = input_table->rowCount();
      }
    }
    execute_delete_for_node(project, work_unit, false);
  } else {
    throw std::runtime_error("Unsupported parent node for delete: " +
                             node->toString(RelRexToStringConfig::defaults()));
  }
}

ExecutionResult RelAlgExecutor::executeCompound(
    const RelCompound* compound,
    const CompilationOptions& co,
    const ExecutionOptions& eo,
    RenderInfo* render_info,
    const int64_t queue_time_ms,
    const ResultSetEntryFilter* deferred_sparse_baseline_filter,
    const bool defer_gpu_baseline_hash_host_storage_before_copy,
    const std::vector<size_t>& device_resident_output_column_indices,
    const SortInfo& root_sort_info) {
  auto timer = DEBUG_TIMER(__func__);
  auto work_unit = createCompoundWorkUnit(compound, root_sort_info, eo);
  if (deferred_scalar_) {
    const auto* agg = concurrent_sum::sum(work_unit.exe_unit, true);
    if (co.device_type != ExecutorDeviceType::GPU || !agg) {
      throw RetrySeparateSum{};
    }
    // Rule out differing inputs before launching the grouped join. Keep
    // the translated scalar unit alive for the post-compilation check.
    auto& deferred = *deferred_scalar_;
    deferred.preview =
        std::make_unique<RelAlgExecutor>(executor_, query_state_, gfx_context_);
    auto& preview = *deferred.preview;
    preview.now_ = now_;
    const auto* root = deferred.subquery->getRelAlg();
    const auto* scalar = static_cast<const RelCompound*>(root->getInput(0));
    try {
      const auto* saved_tables = executor_->temporary_tables_;
      ScopeGuard restore_tables = [&] { executor_->temporary_tables_ = saved_tables; };
      executor_->temporary_tables_ = &preview.temporary_tables_;
      deferred.scalar_work.emplace(
          preview.createCompoundWorkUnit(scalar, SortInfo(), eo));
    } catch (const QueryExecutionError&) {
      throw;
    } catch (const std::runtime_error&) {
      throw RetrySeparateSum{};
    }
    if (!concurrent_sum::Signature(work_unit.exe_unit, *agg)
             .matches(deferred.scalar_work->exe_unit)) {
      throw RetrySeparateSum{};
    }
    deferred_scalar_->partial = std::make_shared<ConcurrentSum>();
    work_unit.exe_unit.concurrent_sum = deferred_scalar_->partial;
  }
  work_unit.exe_unit.defer_sparse_baseline_append_compaction =
      deferred_sparse_baseline_filter != nullptr;
  work_unit.exe_unit.defer_gpu_baseline_hash_host_storage_before_copy =
      defer_gpu_baseline_hash_host_storage_before_copy;
  work_unit.exe_unit.device_resident_output_column_indices =
      device_resident_output_column_indices;
  if (deferred_sparse_baseline_filter) {
    work_unit.exe_unit.deferred_sparse_baseline_filter = *deferred_sparse_baseline_filter;
  }
  CompilationOptions co_compound = co;
  auto result = executeWorkUnit(work_unit,
                                compound->getOutputMetainfo(),
                                compound->isAggregate(),
                                co_compound,
                                eo,
                                render_info,
                                queue_time_ms);
  if (!g_enable_scalable_decimal_ops) {
    return result;
  }
  const auto root = terminal_node(query_dag_.get());
  if (!eo.just_explain && !eo.just_validate && !eo.just_calcite_explain &&
      !result.isFilterPushDownEnabled() && !result.empty() &&
      !is_final_result_input(root, compound) &&
      !wide_decimal_project::match(root, compound)) {
    const auto& rows = result.getRows();
    const auto& targets = rows->getTargetInfos();
    if (std::any_of(targets.begin(), targets.end(), [](const auto& target) {
          return target.wide_decimal_layout == WideDecimalLayout::Avg256;
        })) {
      // A downstream SQL operator consumes a DOUBLE, never the five partial words.
      wide_decimal_project::Plan identity;
      for (size_t i = 0; i < targets.size(); ++i) {
        identity.push_back({i, std::nullopt});
      }
      const auto& meta = result.getTargetsMeta();
      auto scalar =
          rows->projectWideDecimal(identity, meta, executor_, eo.output_columnar_hint);
      scalar->setQueueTime(queue_time_ms);
      return {std::move(scalar), meta};
    }
  }
  return result;
}

ExecutionResult RelAlgExecutor::executeAggregate(
    const RelAggregate* aggregate,
    const CompilationOptions& co,
    const ExecutionOptions& eo,
    RenderInfo* render_info,
    const int64_t queue_time_ms,
    const ResultSetEntryFilter* deferred_sparse_baseline_filter,
    const bool defer_gpu_baseline_hash_host_storage_before_copy,
    const std::vector<size_t>& device_resident_output_column_indices,
    const SortInfo& root_sort_info) {
  auto timer = DEBUG_TIMER(__func__);
  auto work_unit = createAggregateWorkUnit(aggregate, root_sort_info, eo.just_explain);
  work_unit.exe_unit.defer_sparse_baseline_append_compaction =
      deferred_sparse_baseline_filter != nullptr;
  work_unit.exe_unit.defer_gpu_baseline_hash_host_storage_before_copy =
      defer_gpu_baseline_hash_host_storage_before_copy;
  work_unit.exe_unit.device_resident_output_column_indices =
      device_resident_output_column_indices;
  if (deferred_sparse_baseline_filter) {
    work_unit.exe_unit.deferred_sparse_baseline_filter = *deferred_sparse_baseline_filter;
  }
  return executeWorkUnit(work_unit,
                         aggregate->getOutputMetainfo(),
                         true,
                         co,
                         eo,
                         render_info,
                         queue_time_ms);
}

namespace {

// Returns true iff the execution unit contains window functions.
bool is_window_execution_unit(const RelAlgExecutionUnit& ra_exe_unit) {
  return std::any_of(ra_exe_unit.target_exprs.begin(),
                     ra_exe_unit.target_exprs.end(),
                     [](const Analyzer::Expr* expr) {
                       return dynamic_cast<const Analyzer::WindowFunction*>(expr);
                     });
}

bool window_frame_covers_whole_partition(const Analyzer::WindowFunction* window_func) {
  CHECK(window_func);
  if (!window_func->hasFraming()) {
    return true;
  }
  return window_func->getFrameStartBound()->getBoundType() ==
             SqlWindowFrameBoundType::UNBOUNDED_PRECEDING &&
         window_func->getFrameEndBound()->getBoundType() ==
             SqlWindowFrameBoundType::UNBOUNDED_FOLLOWING;
}

bool window_partition_extrema_input_type_supported(const SQLTypeInfo& ti) {
  if (ti.is_fp()) {
    return ti.get_type() == kDOUBLE && ti.get_size() == 8;
  }
  return ti.get_size() == 8 &&
         (ti.is_integer() || ti.is_decimal() || ti.is_time_or_date() || ti.is_boolean());
}

bool window_function_can_precompute_partition_extrema_on_gpu(
    const Analyzer::WindowFunction* window_func) {
  CHECK(window_func);
  switch (window_func->getKind()) {
    case SqlWindowFunctionKind::MIN:
    case SqlWindowFunctionKind::MAX:
      break;
    default:
      return false;
  }
  if (window_func->isMissingValueFillingFunction() ||
      !window_func->getOrderKeys().empty() || !window_func->getCollation().empty() ||
      !window_frame_covers_whole_partition(window_func) ||
      window_func->getArgs().size() != 1) {
    return false;
  }
  if (!dynamic_cast<const Analyzer::ColumnVar*>(window_func->getArgs().front().get())) {
    return false;
  }
  return window_partition_extrema_input_type_supported(
      window_func->getArgs().front()->get_type_info());
}

#ifdef HAVE_CUDA
bool window_function_can_execute_on_gpu(const Analyzer::WindowFunction* window_func) {
  CHECK(window_func);
  if (window_func->getKind() == SqlWindowFunctionKind::MIN ||
      window_func->getKind() == SqlWindowFunctionKind::MAX) {
    return window_function_can_precompute_partition_extrema_on_gpu(window_func);
  }
  if (!is_gpu_window_function_kind_supported(window_func->getKind())) {
    return false;
  }
  return !window_func->hasFraming() && !window_func->isMissingValueFillingFunction();
}
#endif

bool can_execute_window_unit_on_single_gpu(const RelAlgExecutionUnit& ra_exe_unit,
                                           const Executor* executor) {
#ifdef HAVE_CUDA
  if (!g_enable_result_reduction_pipeline || !executor->getDataMgr()->getCudaMgr()) {
    return false;
  }
  if (!executor->isDevicesToUseInitialized() ||
      executor->getAvailableDevicesToProcessQuery().size() != 1) {
    return false;
  }
  bool saw_window = false;
  for (const auto target_expr : ra_exe_unit.target_exprs) {
    const auto window_func = dynamic_cast<const Analyzer::WindowFunction*>(target_expr);
    if (!window_func) {
      continue;
    }
    saw_window = true;
    if (!window_function_can_execute_on_gpu(window_func)) {
      return false;
    }
  }
  return saw_window;
#else
  static_cast<void>(ra_exe_unit);
  static_cast<void>(executor);
  return false;
#endif
}

}  // namespace

ExecutionResult RelAlgExecutor::executeProject(
    const RelProject* project,
    const CompilationOptions& co,
    const ExecutionOptions& eo,
    RenderInfo* render_info,
    const int64_t queue_time_ms,
    const std::optional<size_t> previous_count,
    const std::vector<size_t>& device_resident_output_column_indices) {
  auto timer = DEBUG_TIMER(__func__);
  if (g_enable_scalable_decimal_ops && project->inputCount() == 1) {
    const auto input = dynamic_cast<const RelCompound*>(project->getInput(0));
    const auto it =
        input ? temporary_tables_.find(-input->getId()) : temporary_tables_.end();
    if (it != temporary_tables_.end() && it->second) {
      const auto& rows = it->second;
      const auto& targets = rows->getTargetInfos();
      if (std::any_of(targets.begin(), targets.end(), [](const auto& target) {
            return target.wide_decimal_layout != WideDecimalLayout::None;
          })) {
        const auto plan = wide_decimal_project::match(project, input);
        if (!query_dag_ || project != &query_dag_->getRootNode() || !plan ||
            eo.just_explain || eo.just_validate || eo.just_calcite_explain ||
            render_info || eo.executor_type != ExecutorType::Native) {
          throw std::runtime_error("Unsupported consumer of a wide DECIMAL aggregate");
        }
        std::vector<TargetMetaInfo> meta;
        for (size_t i = 0; i < plan->size(); ++i) {
          const auto& slot = plan->at(i);
          meta.emplace_back(project->getFieldName(i),
                            slot.cast.value_or(rows->getColType(slot.input)));
        }
        auto projected =
            rows->projectWideDecimal(*plan, meta, executor_, eo.output_columnar_hint);
        project->setOutputMetainfo(meta);
        projected->setQueueTime(queue_time_ms);
        return {projected, meta};
      }
    }
  }
  auto work_unit = createProjectWorkUnit(project, SortInfo(), eo);
  work_unit.exe_unit.device_resident_output_column_indices =
      device_resident_output_column_indices;
  CompilationOptions co_project = co;
  if (project->isSimple()) {
    CHECK_EQ(size_t(1), project->inputCount());
    const auto input_ra = project->getInput(0);
    if (dynamic_cast<const RelSort*>(input_ra)) {
      co_project.device_type = ExecutorDeviceType::CPU;
      const auto& input_table =
          get_temporary_table(&temporary_tables_, -input_ra->getId());
      CHECK(input_table);
      work_unit.exe_unit.scan_limit =
          std::min(input_table->getLimit(), input_table->rowCount());
    }
  }
  return executeWorkUnit(work_unit,
                         project->getOutputMetainfo(),
                         false,
                         co_project,
                         eo,
                         render_info,
                         queue_time_ms,
                         previous_count);
}

ExecutionResult RelAlgExecutor::executeTableFunction(const RelTableFunction* table_func,
                                                     const CompilationOptions& co_in,
                                                     const ExecutionOptions& eo,
                                                     const int64_t queue_time_ms) {
  INJECT_TIMER(executeTableFunction);
  auto timer = DEBUG_TIMER(__func__);

  auto co = co_in;

  if (!g_enable_table_functions) {
    throw std::runtime_error("Table function support is disabled");
  }
  auto table_func_work_unit = createTableFunctionWorkUnit(
      table_func,
      eo.just_explain,
      /*is_gpu = */ co.device_type == ExecutorDeviceType::GPU);
  const auto body = table_func_work_unit.body;
  CHECK(body);

  const auto table_infos =
      get_table_infos(table_func_work_unit.exe_unit.input_descs, executor_);

  ExecutionResult result{std::make_shared<ResultSet>(std::vector<TargetInfo>{},
                                                     co.device_type,
                                                     QueryMemoryDescriptor(),
                                                     nullptr,
                                                     executor_->blockSize(),
                                                     executor_->gridSize()),
                         {}};

  auto const global_hint = getGlobalQueryHint();
  auto const use_resultset_recycler =
      canUseResultsetCache(eo) && has_valid_query_plan_dag(table_func);
  if (use_resultset_recycler) {
    auto cached_resultset =
        executor_->getResultSetRecyclerHolder().getCachedQueryResultSet(
            table_func->getQueryPlanDagHash());
    if (cached_resultset) {
      VLOG(1) << "recycle table function's resultset of the root node "
              << table_func->getId() << " from resultset cache";
      result = {cached_resultset, cached_resultset->getTargetMetaInfo()};
      addTemporaryTable(-body->getId(), result.getDataPtr(), body);
      return result;
    }
  }

  auto query_exec_time_begin = timer_start();
  try {
    result = {executor_->executeTableFunction(
                  table_func_work_unit.exe_unit, table_infos, co, eo, gfx_context_),
              body->getOutputMetainfo()};
  } catch (const QueryExecutionError& e) {
    handlePersistentError(e.getErrorCode());
    CHECK(e.hasErrorCode(ErrorCode::OUT_OF_GPU_MEM)) << e.getErrorCode();
    throw std::runtime_error("Table function ran out of memory during execution");
  }
  auto query_exec_time = timer_stop(query_exec_time_begin);
  result.setQueueTime(queue_time_ms);
  auto resultset_ptr = result.getDataPtr();
  if (use_resultset_recycler) {
    resultset_ptr->setExecTime(query_exec_time);
    resultset_ptr->setQueryPlanHash(table_func_work_unit.exe_unit.query_plan_dag_hash);
    resultset_ptr->setTargetMetaInfo(body->getOutputMetainfo());
    auto input_table_keys = ScanNodeTableKeyCollector::getScanNodeTableKey(body);
    resultset_ptr->setInputTableKeys(std::move(input_table_keys));
    auto allow_auto_caching_resultset =
        resultset_ptr && resultset_ptr->hasValidBuffer() &&
        g_allow_auto_resultset_caching &&
        resultset_ptr->getBufferSizeBytes(co.device_type) <=
            g_auto_resultset_caching_threshold;
    if (global_hint->isHintRegistered(QueryHint::kKeepTableFuncResult) ||
        allow_auto_caching_resultset) {
      if (allow_auto_caching_resultset) {
        VLOG(1) << "Automatically keep table function's query resultset to recycler "
                   "(node_id: "
                << table_func->getId() << ")";
      } else {
        VLOG(1) << "Keep table function's query resultset to recycler (node_id: "
                << table_func->getId() << ")";
      }
      executor_->getResultSetRecyclerHolder().putQueryResultSetToCache(
          table_func_work_unit.exe_unit.query_plan_dag_hash,
          resultset_ptr->getInputTableKeys(),
          resultset_ptr,
          resultset_ptr->getBufferSizeBytes(co.device_type),
          target_exprs_owned_);
    }
  } else {
    if (eo.keep_result) {
      if (hasStepForUnion()) {
        VLOG(1) << "Query hint \'keep_table_function_result\' is ignored since a query "
                   "has union-(all) operator";
      } else if (is_validate_or_explain_query(eo)) {
        VLOG(1) << "Query hint \'keep_table_function_result\' is ignored since a query "
                   "is either validate or explain query";
      } else {
        VLOG(1) << "Query hint \'keep_table_function_result\' is ignored";
      }
    }
  }

  return result;
}

namespace {

// Creates a new expression which has the range table index set to 1. This is needed to
// reuse the hash join construction helpers to generate a hash table for the window
// function partition: create an equals expression with left and right sides identical
// except for the range table index.
std::shared_ptr<Analyzer::Expr> transform_to_inner(const Analyzer::Expr* expr) {
  const auto tuple = dynamic_cast<const Analyzer::ExpressionTuple*>(expr);
  if (tuple) {
    std::vector<std::shared_ptr<Analyzer::Expr>> transformed_tuple;
    for (const auto& element : tuple->getTuple()) {
      transformed_tuple.push_back(transform_to_inner(element.get()));
    }
    return makeExpr<Analyzer::ExpressionTuple>(transformed_tuple);
  }
  const auto col = dynamic_cast<const Analyzer::ColumnVar*>(expr);
  if (!col) {
    throw std::runtime_error("Only columns supported in the window partition for now");
  }
  return makeExpr<Analyzer::ColumnVar>(col->get_type_info(), col->getColumnKey(), 1);
}

}  // namespace

void RelAlgExecutor::computeWindow(const WorkUnit& work_unit,
                                   const CompilationOptions& co,
                                   const ExecutionOptions& eo,
                                   ColumnCacheMap& column_cache_map,
                                   const int64_t queue_time_ms) {
  auto query_infos = get_table_infos(work_unit.exe_unit, executor_);
  CHECK_EQ(query_infos.size(), size_t(1));
  if (query_infos.front().info.fragments.size() != 1) {
    throw std::runtime_error(
        "Only single fragment tables supported for window functions for now");
  }
  if (eo.executor_type == ::ExecutorType::Extern) {
    return;
  }
  query_infos.push_back(query_infos.front());
  auto window_project_node_context = WindowProjectNodeContext::create(executor_);
  // todo (yoonmin) : support execution of window function using multiple GPUs
  auto const device_ids = executor_->getAvailableDevicesToProcessQuery();
  CHECK_EQ(device_ids.size(), 1u);
  const int device_id = *device_ids.begin();
  auto data_mgr = executor_->getDataMgr();
  CHECK(data_mgr);
  if (co.device_type == ExecutorDeviceType::GPU) {
#ifdef HAVE_CUDA
    window_project_node_context->registerDeviceAllocator(device_id, data_mgr);
#endif
  }
  // a query may hold multiple window functions having the same partition by condition
  // then after building the first hash partition we can reuse it for the rest of
  // the window functions
  // here, a cached partition can be shared via multiple window function contexts as is
  // but sorted partition should be copied to reuse since we use it for (intermediate)
  // output buffer
  // todo (yoonmin) : support recycler for window function computation?
  std::unordered_map<QueryPlanHash, std::shared_ptr<HashJoin>> partition_cache;
  std::unordered_map<QueryPlanHash, int8_t*> sorted_partition_cache;
  std::unordered_map<QueryPlanHash, size_t> sorted_partition_key_ref_count_map;
  std::unordered_map<size_t, std::unique_ptr<WindowFunctionContext>>
      window_function_context_map;
  std::unordered_map<QueryPlanHash, WindowFunctionCtx::AggregateTreeForWindowFraming>
      aggregate_tree_map;
  for (size_t target_index = 0; target_index < work_unit.exe_unit.target_exprs.size();
       ++target_index) {
    const auto& target_expr = work_unit.exe_unit.target_exprs[target_index];
    const auto window_func = dynamic_cast<const Analyzer::WindowFunction*>(target_expr);
    if (!window_func) {
      continue;
    }
    // Always use baseline layout hash tables for now, make the expression a tuple.
    const auto& partition_keys = window_func->getPartitionKeys();
    std::shared_ptr<Analyzer::BinOper> partition_key_cond;
    if (partition_keys.size() >= 1) {
      std::shared_ptr<Analyzer::Expr> partition_key_tuple;
      if (partition_keys.size() > 1) {
        partition_key_tuple = makeExpr<Analyzer::ExpressionTuple>(partition_keys);
      } else {
        CHECK_EQ(partition_keys.size(), size_t(1));
        partition_key_tuple = partition_keys.front();
      }
      // Creates a tautology equality with the partition expression on both sides.
      partition_key_cond =
          makeExpr<Analyzer::BinOper>(kBOOLEAN,
                                      kBW_EQ,
                                      kONE,
                                      partition_key_tuple,
                                      transform_to_inner(partition_key_tuple.get()));
    }
    auto context =
        createWindowFunctionContext(window_func,
                                    window_project_node_context,
                                    target_index,
                                    partition_key_cond /*nullptr if no partition key*/,
                                    partition_cache,
                                    sorted_partition_key_ref_count_map,
                                    work_unit,
                                    query_infos,
                                    co,
                                    column_cache_map,
                                    executor_->getRowSetMemoryOwner(),
                                    data_mgr,
                                    device_id);
    CHECK(window_function_context_map.emplace(target_index, std::move(context)).second);
  }

  for (auto& kv : window_function_context_map) {
    kv.second->compute(
        sorted_partition_key_ref_count_map, sorted_partition_cache, aggregate_tree_map);
    window_project_node_context->addWindowFunctionContext(std::move(kv.second), kv.first);
  }
}

std::unique_ptr<WindowFunctionContext> RelAlgExecutor::createWindowFunctionContext(
    const Analyzer::WindowFunction* window_func,
    WindowProjectNodeContext* window_project_node_ctx,
    const size_t target_idx,
    const std::shared_ptr<Analyzer::BinOper>& partition_key_cond,
    std::unordered_map<QueryPlanHash, std::shared_ptr<HashJoin>>& partition_cache,
    std::unordered_map<QueryPlanHash, size_t>& sorted_partition_key_ref_count_map,
    const WorkUnit& work_unit,
    const std::vector<InputTableInfo>& query_infos,
    const CompilationOptions& co,
    ColumnCacheMap& column_cache_map,
    std::shared_ptr<RowSetMemoryOwner> row_set_mem_owner,
    Data_Namespace::DataMgr* data_mgr,
    int device_id) {
  const size_t elem_count = query_infos.front().info.fragments.front().getNumTuples();
  const auto memory_level = co.device_type == ExecutorDeviceType::GPU
                                ? MemoryLevel::GPU_LEVEL
                                : MemoryLevel::CPU_LEVEL;
  DeviceAllocator* device_allocator{nullptr};
  if (memory_level == MemoryLevel::GPU_LEVEL) {
#ifdef HAVE_CUDA
    device_allocator = window_project_node_ctx->getDeviceAllocator(device_id);
#endif
    CHECK(device_allocator);
  }
  std::unique_ptr<WindowFunctionContext> context;
  auto partition_cache_key = QueryPlanDagExtractor::applyLimitClauseToCacheKey(
      work_unit.body->getQueryPlanDagHash(), work_unit.exe_unit.sort_info);
  JoinType window_partition_type = window_func->isFrameNavigateWindowFunction()
                                       ? JoinType::WINDOW_FUNCTION_FRAMING
                                       : JoinType::WINDOW_FUNCTION;
  if (partition_key_cond) {
    auto partition_cond_str = partition_key_cond->toString();
    auto partition_key_hash = boost::hash_value(partition_cond_str);
    boost::hash_combine(partition_cache_key, partition_key_hash);
    boost::hash_combine(partition_cache_key, static_cast<int>(window_partition_type));
    std::shared_ptr<HashJoin> partition_ptr;
    auto cached_hash_table_it = partition_cache.find(partition_cache_key);
    if (cached_hash_table_it != partition_cache.end()) {
      partition_ptr = cached_hash_table_it->second;
      VLOG(1) << "Reuse a hash table to compute window function context (key: "
              << partition_cache_key << ", partition condition: " << partition_cond_str
              << ")";
    } else {
      const auto hash_table_or_err = executor_->buildHashTableForQualifier(
          partition_key_cond,
          query_infos,
          MemoryLevel::CPU_LEVEL,
          window_partition_type,
          HashType::OneToMany,
          column_cache_map,
          work_unit.exe_unit.hash_table_build_plan_dag,
          work_unit.exe_unit.query_hint,
          work_unit.exe_unit.table_id_to_node_map);
      if (!hash_table_or_err.fail_reason.empty()) {
        throw std::runtime_error(hash_table_or_err.fail_reason);
      }
      CHECK(hash_table_or_err.hash_table->getHashType() == HashType::OneToMany);
      partition_ptr = hash_table_or_err.hash_table;
      CHECK(partition_cache.insert(std::make_pair(partition_cache_key, partition_ptr))
                .second);
      VLOG(1) << "Put a generated hash table for computing window function context to "
                 "cache (key: "
              << partition_cache_key << ", partition condition: " << partition_cond_str
              << ")";
    }
    CHECK(partition_ptr);
    auto aggregate_tree_fanout = g_window_function_aggregation_tree_fanout;
    if (work_unit.exe_unit.query_hint.aggregate_tree_fanout != aggregate_tree_fanout) {
      aggregate_tree_fanout = work_unit.exe_unit.query_hint.aggregate_tree_fanout;
      VLOG(1) << "Aggregate tree's fanout is set to " << aggregate_tree_fanout;
    }
    CHECK(shared::isPowOfTwo(aggregate_tree_fanout));
    constexpr size_t fan_out_min_val = 2;
    constexpr size_t fan_out_max_val = 1024;
    CHECK_GE(aggregate_tree_fanout, fan_out_min_val);
    CHECK_LE(aggregate_tree_fanout, fan_out_max_val);
    context = std::make_unique<WindowFunctionContext>(window_func,
                                                      partition_cache_key,
                                                      partition_ptr,
                                                      elem_count,
                                                      co.device_type,
                                                      row_set_mem_owner,
                                                      data_mgr,
                                                      device_allocator,
                                                      device_id,
                                                      aggregate_tree_fanout);
  } else {
    context = std::make_unique<WindowFunctionContext>(window_func,
                                                      elem_count,
                                                      co.device_type,
                                                      row_set_mem_owner,
                                                      data_mgr,
                                                      device_allocator,
                                                      device_id);
  }
  const auto& order_keys = window_func->getOrderKeys();
  if (!order_keys.empty()) {
    auto sorted_partition_cache_key = partition_cache_key;
    for (auto& order_key : order_keys) {
      boost::hash_combine(sorted_partition_cache_key, order_key->toString());
    }
    for (auto& collation : window_func->getCollation()) {
      boost::hash_combine(sorted_partition_cache_key, collation.toString());
    }
    context->setSortedPartitionCacheKey(sorted_partition_cache_key);
    auto cache_key_cnt_it =
        sorted_partition_key_ref_count_map.try_emplace(sorted_partition_cache_key, 1);
    if (!cache_key_cnt_it.second) {
      sorted_partition_key_ref_count_map[sorted_partition_cache_key] =
          cache_key_cnt_it.first->second + 1;
    }

    std::vector<std::shared_ptr<Chunk_NS::Chunk>> chunks_owner;
    for (const auto& order_key : order_keys) {
      const auto order_col =
          std::dynamic_pointer_cast<const Analyzer::ColumnVar>(order_key);
      if (!order_col) {
        throw std::runtime_error("Only order by columns supported for now");
      }
      auto const [column, col_elem_count] =
          ColumnFetcher::getOneColumnFragment(executor_,
                                              *order_col,
                                              query_infos.front().info.fragments.front(),
                                              MemoryLevel::CPU_LEVEL,
                                              /*device_id for CPU=*/0,
                                              nullptr,
                                              /*thread_idx=*/0,
                                              chunks_owner,
                                              column_cache_map);

      CHECK_EQ(col_elem_count, elem_count);
      context->addOrderColumn(
          column, order_col->get_type_info(), chunks_owner, ExecutorDeviceType::CPU);
      if (co.device_type == ExecutorDeviceType::GPU) {
        // we need to load a column for GPU too
        auto const [gpu_column, gpu_col_elem_count] = ColumnFetcher::getOneColumnFragment(
            executor_,
            *order_col,
            query_infos.front().info.fragments.front(),
            MemoryLevel::GPU_LEVEL,
            device_id,
            device_allocator,
            /*thread_idx=*/0,
            chunks_owner,
            column_cache_map);
        CHECK_EQ(gpu_col_elem_count, elem_count);
        context->addOrderColumn(gpu_column,
                                order_col->get_type_info(),
                                chunks_owner,
                                ExecutorDeviceType::GPU);
      }
    }
  }
  const bool needs_window_function_expression_columns =
      context->getWindowFunction()->hasFraming() ||
      context->getWindowFunction()->isMissingValueFillingFunction() ||
      (g_enable_result_reduction_pipeline && co.device_type == ExecutorDeviceType::GPU &&
       window_function_can_precompute_partition_extrema_on_gpu(
           context->getWindowFunction()));
  if (needs_window_function_expression_columns) {
    // todo (yoonmin) : if we try to support generic window function expression without
    // extra project node, we need to revisit here b/c the current logic assumes that
    // window function expression has a single input source
    auto& window_function_expression_args = window_func->getArgs();
    std::vector<std::shared_ptr<Chunk_NS::Chunk>> chunks_owner;
    for (auto& expr : window_function_expression_args) {
      if (const auto arg_col_var =
              std::dynamic_pointer_cast<const Analyzer::ColumnVar>(expr)) {
        auto const [column, col_elem_count] = ColumnFetcher::getOneColumnFragment(
            executor_,
            *arg_col_var,
            query_infos.front().info.fragments.front(),
            MemoryLevel::CPU_LEVEL,
            /*device_id for CPU=*/0,
            nullptr,
            /*thread_idx=*/0,
            chunks_owner,
            column_cache_map);
        CHECK_EQ(col_elem_count, elem_count);
        context->addColumnBufferForWindowFunctionExpression(
            column, chunks_owner, ExecutorDeviceType::CPU);
        if (co.device_type == ExecutorDeviceType::GPU) {
          if (arg_col_var) {
            auto const [gpu_column, gpu_col_elem_count] =
                ColumnFetcher::getOneColumnFragment(
                    executor_,
                    *arg_col_var,
                    query_infos.front().info.fragments.front(),
                    MemoryLevel::GPU_LEVEL,
                    /*device_id=*/device_id,
                    device_allocator,
                    /*thread_idx=*/0,
                    chunks_owner,
                    column_cache_map);
            CHECK_EQ(gpu_col_elem_count, elem_count);
            context->addColumnBufferForWindowFunctionExpression(
                gpu_column, chunks_owner, ExecutorDeviceType::GPU);
          }
        }
      }
    }
  }
  return context;
}

ExecutionResult RelAlgExecutor::executeFilter(const RelFilter* filter,
                                              const CompilationOptions& co,
                                              const ExecutionOptions& eo,
                                              RenderInfo* render_info,
                                              const int64_t queue_time_ms) {
  auto timer = DEBUG_TIMER(__func__);
  const auto work_unit = createFilterWorkUnit(filter, SortInfo(), eo.just_explain);
  return executeWorkUnit(
      work_unit, filter->getOutputMetainfo(), false, co, eo, render_info, queue_time_ms);
}

bool sameTypeInfo(std::vector<TargetMetaInfo> const& lhs,
                  std::vector<TargetMetaInfo> const& rhs) {
  if (lhs.size() == rhs.size()) {
    for (size_t i = 0; i < lhs.size(); ++i) {
      if (lhs[i].get_type_info() != rhs[i].get_type_info()) {
        return false;
      }
    }
    return true;
  }
  return false;
}

bool isGeometry(TargetMetaInfo const& target_meta_info) {
  return target_meta_info.get_type_info().is_geometry();
}

ExecutionResult RelAlgExecutor::executeUnion(const RelLogicalUnion* logical_union,
                                             const RaExecutionSequence& seq,
                                             const CompilationOptions& co,
                                             const ExecutionOptions& eo,
                                             RenderInfo* render_info,
                                             const int64_t queue_time_ms) {
  auto timer = DEBUG_TIMER(__func__);
  if (!logical_union->isAll()) {
    throw std::runtime_error("UNION without ALL is not supported yet.");
  }
  // Will throw a std::runtime_error if types don't match.
  logical_union->setOutputMetainfo(logical_union->getCompatibleMetainfoTypes());
  if (boost::algorithm::any_of(logical_union->getOutputMetainfo(), isGeometry)) {
    throw std::runtime_error("UNION does not support subqueries with geo-columns.");
  }
  auto work_unit = createUnionWorkUnit(logical_union, SortInfo(), eo);
  return executeWorkUnit(work_unit,
                         logical_union->getOutputMetainfo(),
                         false,
                         CompilationOptions::makeCpuOnly(co),
                         eo,
                         render_info,
                         queue_time_ms);
}

ExecutionResult RelAlgExecutor::executeLogicalValues(
    const RelLogicalValues* logical_values,
    const ExecutionOptions& eo) {
  auto timer = DEBUG_TIMER(__func__);
  QueryMemoryDescriptor query_mem_desc(
      executor_, logical_values->getNumRows(), QueryDescriptionType::Projection);

  auto tuple_type = logical_values->getTupleType();
  for (size_t i = 0; i < tuple_type.size(); ++i) {
    auto& target_meta_info = tuple_type[i];
    if (target_meta_info.get_type_info().get_type() == kNULLT) {
      // replace w/ bigint
      tuple_type[i] =
          TargetMetaInfo(target_meta_info.get_resname(), SQLTypeInfo(kBIGINT, false));
    }
    query_mem_desc.addColSlotInfo(
        {std::make_tuple(tuple_type[i].get_type_info().get_size(), 8)});
  }
  logical_values->setOutputMetainfo(tuple_type);

  std::vector<TargetInfo> target_infos;
  for (const auto& tuple_type_component : tuple_type) {
    target_infos.emplace_back(TargetInfo{false,
                                         kCOUNT,
                                         tuple_type_component.get_type_info(),
                                         SQLTypeInfo(kNULLT, false),
                                         false,
                                         false,
                                         /*is_varlen_projection=*/false});
  }
  std::shared_ptr<ResultSet> rs{
      ResultSetLogicalValuesBuilder{logical_values,
                                    target_infos,
                                    ExecutorDeviceType::CPU,
                                    query_mem_desc,
                                    executor_->getRowSetMemoryOwner(),
                                    executor_}
          .build()};

  return {rs, tuple_type};
}

namespace {

template <class T>
int64_t insert_one_dict_str(T* col_data,
                            const std::string& columnName,
                            const SQLTypeInfo& columnType,
                            const Analyzer::Constant* col_cv,
                            const Catalog_Namespace::Catalog& catalog) {
  if (col_cv->get_is_null()) {
    *col_data = inline_fixed_encoding_null_val(columnType);
  } else {
    const int dict_id = columnType.get_comp_param();
    const auto col_datum = col_cv->get_constval();
    const auto& str = *col_datum.stringval;
    const auto dd = catalog.getMetadataForDict(dict_id);
    CHECK(dd && dd->stringDict);
    int32_t str_id = dd->stringDict->getOrAdd(str);
    if (!dd->dictIsTemp) {
      const auto checkpoint_ok = dd->stringDict->checkpoint();
      if (!checkpoint_ok) {
        throw std::runtime_error("Failed to checkpoint dictionary for column " +
                                 columnName);
      }
    }
    const bool invalid = str_id > max_valid_int_value<T>();
    if (invalid || str_id == inline_int_null_value<int32_t>()) {
      if (invalid) {
        LOG(ERROR) << "Could not encode string: " << str
                   << ", the encoded value doesn't fit in " << sizeof(T) * 8
                   << " bits. Will store NULL instead.";
      }
      str_id = inline_fixed_encoding_null_val(columnType);
    }
    *col_data = str_id;
  }
  return *col_data;
}

template <class T>
int64_t insert_one_dict_str(T* col_data,
                            const ColumnDescriptor* cd,
                            const Analyzer::Constant* col_cv,
                            const Catalog_Namespace::Catalog& catalog) {
  return insert_one_dict_str(col_data, cd->columnName, cd->columnType, col_cv, catalog);
}

}  // namespace

ExecutionResult RelAlgExecutor::executeModify(const RelModify* modify,
                                              const ExecutionOptions& eo) {
  auto timer = DEBUG_TIMER(__func__);
  if (eo.just_explain) {
    throw std::runtime_error("EXPLAIN not supported for ModifyTable");
  }

  auto rs = std::make_shared<ResultSet>(TargetInfoList{},
                                        ExecutorDeviceType::CPU,
                                        QueryMemoryDescriptor(),
                                        executor_->getRowSetMemoryOwner(),
                                        executor_->blockSize(),
                                        executor_->gridSize());

  std::vector<TargetMetaInfo> empty_targets;
  return {rs, empty_targets};
}

ExecutionResult RelAlgExecutor::executeSimpleInsert(
    const Analyzer::Query& query,
    Fragmenter_Namespace::InsertDataLoader& inserter,
    const Catalog_Namespace::SessionInfo& session) {
  // Note: We currently obtain an executor for this method, but we do not need it.
  // Therefore, we skip the executor state setup in the regular execution path. In the
  // future, we will likely want to use the executor to evaluate expressions in the insert
  // statement.

  const auto& values_lists = query.get_values_lists();
  const int table_id = query.get_result_table_id();
  const auto& col_id_list = query.get_result_col_list();
  size_t rows_number = values_lists.size();
  size_t shard_count = inserter.getShardCount();
  const auto& catalog = session.getCatalog();
  const auto td = catalog.getMetadataForTable(table_id);
  CHECK(td);
  td->checkStorageCompressionWriteAllowed();
  size_t rows_per_leaf = rows_number;
  if (td->nShards == 0) {
    rows_per_leaf =
        ceil(static_cast<double>(rows_number) / static_cast<double>(shard_count));
  }
  auto max_number_of_rows_per_package =
      std::max(size_t(1), std::min(rows_per_leaf, size_t(64 * 1024)));

  std::vector<const ColumnDescriptor*> col_descriptors;
  std::vector<int> col_ids;
  std::unordered_map<int, std::unique_ptr<uint8_t[]>> col_buffers;
  std::unordered_map<int, std::vector<std::string>> str_col_buffers;
  std::unordered_map<int, std::vector<ArrayDatum>> arr_col_buffers;
  std::unordered_map<int, int> sequential_ids;

  for (const int col_id : col_id_list) {
    const auto cd = get_column_descriptor({catalog.getDatabaseId(), table_id, col_id});
    const auto col_enc = cd->columnType.get_compression();
    if (cd->columnType.is_string()) {
      switch (col_enc) {
        case kENCODING_NONE: {
          auto it_ok =
              str_col_buffers.insert(std::make_pair(col_id, std::vector<std::string>{}));
          CHECK(it_ok.second);
          break;
        }
        case kENCODING_DICT: {
          const auto dd = catalog.getMetadataForDict(cd->columnType.get_comp_param());
          CHECK(dd);
          const auto it_ok = col_buffers.emplace(
              col_id,
              std::make_unique<uint8_t[]>(cd->columnType.get_size() *
                                          max_number_of_rows_per_package));
          CHECK(it_ok.second);
          break;
        }
        default:
          CHECK(false);
      }
    } else if (cd->columnType.is_geometry()) {
      auto it_ok =
          str_col_buffers.insert(std::make_pair(col_id, std::vector<std::string>{}));
      CHECK(it_ok.second);
    } else if (cd->columnType.is_array()) {
      auto it_ok =
          arr_col_buffers.insert(std::make_pair(col_id, std::vector<ArrayDatum>{}));
      CHECK(it_ok.second);
    } else {
      const auto it_ok = col_buffers.emplace(
          col_id,
          std::unique_ptr<uint8_t[]>(new uint8_t[cd->columnType.get_logical_size() *
                                                 max_number_of_rows_per_package]()));
      CHECK(it_ok.second);
    }
    col_descriptors.push_back(cd);
    sequential_ids[col_id] = col_ids.size();
    col_ids.push_back(col_id);
  }

  Executor::clearExternalCaches(true, td, catalog.getDatabaseId());

  size_t start_row = 0;
  size_t rows_left = rows_number;
  while (rows_left != 0) {
    // clear the buffers
    for (const auto& kv : col_buffers) {
      memset(kv.second.get(), 0, max_number_of_rows_per_package);
    }
    for (auto& kv : str_col_buffers) {
      kv.second.clear();
    }
    for (auto& kv : arr_col_buffers) {
      kv.second.clear();
    }

    auto package_size = std::min(rows_left, max_number_of_rows_per_package);
    // Note: if there will be use cases with batch inserts with lots of rows, it might be
    // more efficient to do the loops below column by column instead of row by row.
    // But for now I consider such a refactoring not worth investigating, as we have more
    // efficient ways to insert many rows anyway.
    for (size_t row_idx = 0; row_idx < package_size; ++row_idx) {
      const auto& values_list = values_lists[row_idx + start_row];
      for (size_t col_idx = 0; col_idx < col_descriptors.size(); ++col_idx) {
        CHECK(values_list.size() == col_descriptors.size());
        auto col_cv =
            dynamic_cast<const Analyzer::Constant*>(values_list[col_idx]->get_expr());
        if (!col_cv) {
          auto col_cast =
              dynamic_cast<const Analyzer::UOper*>(values_list[col_idx]->get_expr());
          CHECK(col_cast);
          CHECK_EQ(kCAST, col_cast->get_optype());
          col_cv = dynamic_cast<const Analyzer::Constant*>(col_cast->get_operand());
        }
        CHECK(col_cv);
        const auto cd = col_descriptors[col_idx];
        auto col_datum = col_cv->get_constval();
        auto col_type = cd->columnType.get_type();
        uint8_t* col_data_bytes{nullptr};
        if (!cd->columnType.is_array() && !cd->columnType.is_geometry() &&
            (!cd->columnType.is_string() ||
             cd->columnType.get_compression() == kENCODING_DICT)) {
          const auto col_data_bytes_it = col_buffers.find(col_ids[col_idx]);
          CHECK(col_data_bytes_it != col_buffers.end());
          col_data_bytes = col_data_bytes_it->second.get();
        }
        switch (col_type) {
          case kBOOLEAN: {
            auto col_data = reinterpret_cast<int8_t*>(col_data_bytes);
            auto null_bool_val =
                col_datum.boolval == inline_fixed_encoding_null_val(cd->columnType);
            col_data[row_idx] = col_cv->get_is_null() || null_bool_val
                                    ? inline_fixed_encoding_null_val(cd->columnType)
                                    : (col_datum.boolval ? 1 : 0);
            break;
          }
          case kTINYINT: {
            auto col_data = reinterpret_cast<int8_t*>(col_data_bytes);
            col_data[row_idx] = col_cv->get_is_null()
                                    ? inline_fixed_encoding_null_val(cd->columnType)
                                    : col_datum.tinyintval;
            break;
          }
          case kSMALLINT: {
            auto col_data = reinterpret_cast<int16_t*>(col_data_bytes);
            col_data[row_idx] = col_cv->get_is_null()
                                    ? inline_fixed_encoding_null_val(cd->columnType)
                                    : col_datum.smallintval;
            break;
          }
          case kINT: {
            auto col_data = reinterpret_cast<int32_t*>(col_data_bytes);
            col_data[row_idx] = col_cv->get_is_null()
                                    ? inline_fixed_encoding_null_val(cd->columnType)
                                    : col_datum.intval;
            break;
          }
          case kBIGINT:
          case kDECIMAL:
          case kNUMERIC: {
            auto col_data = reinterpret_cast<int64_t*>(col_data_bytes);
            col_data[row_idx] = col_cv->get_is_null()
                                    ? inline_fixed_encoding_null_val(cd->columnType)
                                    : col_datum.bigintval;
            break;
          }
          case kFLOAT: {
            auto col_data = reinterpret_cast<float*>(col_data_bytes);
            col_data[row_idx] = col_datum.floatval;
            break;
          }
          case kDOUBLE: {
            auto col_data = reinterpret_cast<double*>(col_data_bytes);
            col_data[row_idx] = col_datum.doubleval;
            break;
          }
          case kTEXT:
          case kVARCHAR:
          case kCHAR: {
            switch (cd->columnType.get_compression()) {
              case kENCODING_NONE:
                str_col_buffers[col_ids[col_idx]].push_back(
                    col_datum.stringval ? *col_datum.stringval : "");
                break;
              case kENCODING_DICT: {
                switch (cd->columnType.get_size()) {
                  case 1:
                    insert_one_dict_str(
                        &reinterpret_cast<uint8_t*>(col_data_bytes)[row_idx],
                        cd,
                        col_cv,
                        catalog);
                    break;
                  case 2:
                    insert_one_dict_str(
                        &reinterpret_cast<uint16_t*>(col_data_bytes)[row_idx],
                        cd,
                        col_cv,
                        catalog);
                    break;
                  case 4:
                    insert_one_dict_str(
                        &reinterpret_cast<int32_t*>(col_data_bytes)[row_idx],
                        cd,
                        col_cv,
                        catalog);
                    break;
                  default:
                    CHECK(false);
                }
                break;
              }
              default:
                CHECK(false);
            }
            break;
          }
          case kTIME:
          case kTIMESTAMP:
          case kDATE: {
            auto col_data = reinterpret_cast<int64_t*>(col_data_bytes);
            col_data[row_idx] = col_cv->get_is_null()
                                    ? inline_fixed_encoding_null_val(cd->columnType)
                                    : col_datum.bigintval;
            break;
          }
          case kARRAY: {
            const auto is_null = col_cv->get_is_null();
            const auto size = cd->columnType.get_size();
            const SQLTypeInfo elem_ti = cd->columnType.get_elem_type();
            // POINT coords: [un]compressed coords always need to be encoded, even if NULL
            const auto is_point_coords =
                (cd->isGeoPhyCol && elem_ti.get_type() == kTINYINT);
            if (is_null && !is_point_coords) {
              if (size > 0) {
                int8_t* buf = (int8_t*)checked_malloc(size);
                put_null_array(static_cast<void*>(buf), elem_ti, "");
                for (int8_t* p = buf + elem_ti.get_size(); (p - buf) < size;
                     p += elem_ti.get_size()) {
                  put_null(static_cast<void*>(p), elem_ti, "");
                }
                arr_col_buffers[col_ids[col_idx]].emplace_back(size, buf, is_null);
              } else {
                arr_col_buffers[col_ids[col_idx]].emplace_back(0, nullptr, is_null);
              }
              break;
            }
            const auto l = col_cv->get_value_list();
            size_t len = l.size() * elem_ti.get_size();
            if (size > 0 && static_cast<size_t>(size) != len) {
              throw std::runtime_error("Array column " + cd->columnName + " expects " +
                                       std::to_string(size / elem_ti.get_size()) +
                                       " values, " + "received " +
                                       std::to_string(l.size()));
            }
            if (elem_ti.is_string()) {
              CHECK(kENCODING_DICT == elem_ti.get_compression());
              CHECK(4 == elem_ti.get_size());

              int8_t* buf = (int8_t*)checked_malloc(len);
              int32_t* p = reinterpret_cast<int32_t*>(buf);

              int elemIndex = 0;
              for (auto& e : l) {
                auto c = std::dynamic_pointer_cast<Analyzer::Constant>(e);
                CHECK(c);
                insert_one_dict_str(
                    &p[elemIndex], cd->columnName, elem_ti, c.get(), catalog);
                elemIndex++;
              }
              arr_col_buffers[col_ids[col_idx]].push_back(ArrayDatum(len, buf, is_null));

            } else {
              int8_t* buf = (int8_t*)checked_malloc(len);
              int8_t* p = buf;
              for (auto& e : l) {
                auto c = std::dynamic_pointer_cast<Analyzer::Constant>(e);
                CHECK(c);
                p = append_datum(p, c->get_constval(), elem_ti);
                CHECK(p);
              }
              arr_col_buffers[col_ids[col_idx]].push_back(ArrayDatum(len, buf, is_null));
            }
            break;
          }
          case kPOINT:
          case kMULTIPOINT:
          case kLINESTRING:
          case kMULTILINESTRING:
          case kPOLYGON:
          case kMULTIPOLYGON:
            if (col_datum.stringval && col_datum.stringval->empty()) {
              throw std::runtime_error(
                  "Empty values are not allowed for geospatial column \"" +
                  cd->columnName + "\"");
            } else {
              str_col_buffers[col_ids[col_idx]].push_back(
                  col_datum.stringval ? *col_datum.stringval : "");
            }
            break;
          default:
            CHECK(false);
        }
      }
    }
    start_row += package_size;
    rows_left -= package_size;

    Fragmenter_Namespace::InsertData insert_data;
    insert_data.databaseId = catalog.getCurrentDB().dbId;
    insert_data.tableId = table_id;
    insert_data.data.resize(col_ids.size());
    insert_data.columnIds = col_ids;
    for (const auto& kv : col_buffers) {
      DataBlockPtr p;
      p.numbersPtr = reinterpret_cast<int8_t*>(kv.second.get());
      insert_data.data[sequential_ids[kv.first]] = p;
    }
    for (auto& kv : str_col_buffers) {
      DataBlockPtr p;
      p.setStringsPtr(kv.second);
      insert_data.data[sequential_ids[kv.first]] = p;
    }
    for (auto& kv : arr_col_buffers) {
      DataBlockPtr p;
      p.setArraysPtr(kv.second);
      insert_data.data[sequential_ids[kv.first]] = p;
    }
    insert_data.numRows = package_size;
    auto data_memory_holder = import_export::fill_missing_columns(&catalog, insert_data);
    inserter.insertData(session, insert_data);
  }

  auto rs = std::make_shared<ResultSet>(TargetInfoList{},
                                        ExecutorDeviceType::CPU,
                                        QueryMemoryDescriptor(),
                                        executor_->getRowSetMemoryOwner(),
                                        0,
                                        0);
  std::vector<TargetMetaInfo> empty_targets;
  return {rs, empty_targets};
}

namespace {

size_t get_limit_value(std::optional<size_t> limit) {
  return limit ? *limit : 0;
}

size_t get_scan_limit(const RelAlgNode* ra, std::optional<size_t> limit) {
  const auto aggregate = dynamic_cast<const RelAggregate*>(ra);
  if (aggregate) {
    return 0;
  }
  const auto compound = dynamic_cast<const RelCompound*>(ra);
  return (compound && compound->isAggregate()) ? 0 : get_limit_value(limit);
}

bool first_oe_is_desc(const std::list<Analyzer::OrderEntry>& order_entries) {
  return !order_entries.empty() && order_entries.front().is_desc;
}

bool is_none_encoded_text(TargetMetaInfo const& target_meta_info) {
  return target_meta_info.get_type_info().is_none_encoded_string();
}

}  // namespace

ExecutionResult RelAlgExecutor::executeSort(const RelSort* sort,
                                            const CompilationOptions& co,
                                            const ExecutionOptions& eo,
                                            RenderInfo* render_info,
                                            const int64_t queue_time_ms) {
  auto timer = DEBUG_TIMER(__func__);
  check_sort_node_source_constraint(sort);
  const auto source = sort->getInput(0);
  const bool is_aggregate = node_is_aggregate(source);
  auto order_entries = sort->getOrderEntries();

  std::list<std::shared_ptr<Analyzer::Expr>> groupby_exprs;
  bool is_desc{false};
  bool use_speculative_top_n_sort{false};

  auto execute_sort_query = [this,
                             sort,
                             &source,
                             &is_aggregate,
                             &eo,
                             &co,
                             render_info,
                             queue_time_ms,
                             &groupby_exprs,
                             &is_desc,
                             &order_entries,
                             &use_speculative_top_n_sort]() -> ExecutionResult {
    std::optional<size_t> limit = sort->getLimit();
    const size_t offset = sort->getOffset();
    // check whether sort's input is cached
    auto source_node = sort->getInput(0);
    CHECK(source_node);
    ExecutionResult source_result{nullptr, {}};
    SortAlgorithm sort_algorithm{SortAlgorithm::SpeculativeTopN};
    SortInfo sort_info{order_entries, sort_algorithm, limit, offset};
    auto source_query_plan_dag = QueryPlanDagExtractor::applyLimitClauseToCacheKey(
        source_node->getQueryPlanDagHash(), sort_info);
    if (canUseResultsetCache(eo) && !has_context_dependent_decimal_output(source_node) &&
        has_valid_query_plan_dag(source_node) && !sort->isEmptyResult()) {
      if (auto cached_resultset =
              executor_->getResultSetRecyclerHolder().getCachedQueryResultSet(
                  source_query_plan_dag)) {
        CHECK(cached_resultset->canUseSpeculativeTopNSort());
        VLOG(1) << "recycle resultset of the root node " << source_node->getId()
                << " from resultset cache";
        source_result =
            ExecutionResult{cached_resultset, cached_resultset->getTargetMetaInfo()};
        if (temporary_tables_.find(-source_node->getId()) == temporary_tables_.end()) {
          addTemporaryTable(-source_node->getId(), cached_resultset, source_node);
        }
        use_speculative_top_n_sort = *cached_resultset->canUseSpeculativeTopNSort() &&
                                     co.device_type == ExecutorDeviceType::GPU;
        source_node->setOutputMetainfo(cached_resultset->getTargetMetaInfo());
        sort->setOutputMetainfo(source_node->getOutputMetainfo());
      }
    }
    if (!source_result.getDataPtr()) {
      const auto source_work_unit = createSortInputWorkUnit(sort, order_entries, eo);
      is_desc = first_oe_is_desc(order_entries);
      ExecutionOptions eo_copy = eo;
      CompilationOptions co_copy = co;
      eo_copy.just_validate = eo.just_validate || sort->isEmptyResult();
      if (hasStepForUnion() &&
          boost::algorithm::any_of(source->getOutputMetainfo(), is_none_encoded_text)) {
        co_copy.device_type = ExecutorDeviceType::CPU;
        VLOG(1) << "Punt sort's input query to CPU: detect union(-all) of none-encoded "
                   "text column";
      }

      groupby_exprs = source_work_unit.exe_unit.groupby_exprs;
      source_result = executeWorkUnit(source_work_unit,
                                      source->getOutputMetainfo(),
                                      is_aggregate,
                                      co_copy,
                                      eo_copy,
                                      render_info,
                                      queue_time_ms);
      use_speculative_top_n_sort =
          source_result.getDataPtr() && source_result.getRows()->hasValidBuffer() &&
          use_speculative_top_n(source_work_unit.exe_unit,
                                source_result.getRows()->getQueryMemDesc());
    }
    if (render_info && render_info->isInSitu()) {
      return source_result;
    }
    if (source_result.isFilterPushDownEnabled()) {
      return source_result;
    }
    auto rows_to_sort = source_result.getRows();
    if (eo.just_explain) {
      return {rows_to_sort, {}};
    }
    auto const limit_val = get_limit_value(limit);
    if (sort->collationCount() != 0 && !rows_to_sort->definitelyHasNoRows() &&
        !use_speculative_top_n_sort) {
      const size_t top_n = limit_val + offset;
      rows_to_sort->sort(order_entries, top_n, co.device_type, executor_);
    }
    if (limit || offset) {
      rows_to_sort->dropFirstN(offset);
      if (limit) {
        rows_to_sort->keepFirstN(limit_val);
      }
    }
    return {rows_to_sort, source_result.getTargetsMeta()};
  };

  try {
    return execute_sort_query();
  } catch (const SpeculativeTopNFailed& e) {
    CHECK_EQ(size_t(1), groupby_exprs.size());
    CHECK(groupby_exprs.front());
    speculative_topn_blacklist_.add(groupby_exprs.front(), is_desc);
    return execute_sort_query();
  }
}

RelAlgExecutor::WorkUnit RelAlgExecutor::createSortInputWorkUnit(
    const RelSort* sort,
    std::list<Analyzer::OrderEntry>& order_entries,
    const ExecutionOptions& eo) {
  const auto source = sort->getInput(0);
  auto limit = sort->getLimit();
  const size_t offset = sort->getOffset();
  const size_t scan_limit = sort->collationCount() ? 0 : get_scan_limit(source, limit);
  const size_t scan_total_limit =
      scan_limit ? get_scan_limit(source, scan_limit + offset) : 0;
  size_t max_groups_buffer_entry_guess{
      scan_total_limit ? scan_total_limit : g_default_max_groups_buffer_entry_guess};
  SortAlgorithm sort_algorithm{SortAlgorithm::SpeculativeTopN};
  SortInfo sort_info{order_entries, sort_algorithm, limit, offset};
  auto source_work_unit = createWorkUnit(source, sort_info, eo);
  const auto& source_exe_unit = source_work_unit.exe_unit;

  // we do not allow sorting geometry or array types
  for (auto order_entry : order_entries) {
    CHECK_GT(order_entry.tle_no, 0);  // tle_no is a 1-base index
    const auto& te = source_exe_unit.target_exprs[order_entry.tle_no - 1];
    const auto& ti = get_target_info(te, false);
    if (ti.sql_type.is_geometry() || ti.sql_type.is_array()) {
      throw std::runtime_error(
          "Columns with geometry or array types cannot be used in an ORDER BY clause.");
    }
  }

  if (source_exe_unit.groupby_exprs.size() == 1) {
    if (!source_exe_unit.groupby_exprs.front()) {
      sort_algorithm = SortAlgorithm::StreamingTopN;
    } else {
      if (speculative_topn_blacklist_.contains(source_exe_unit.groupby_exprs.front(),
                                               first_oe_is_desc(order_entries))) {
        sort_algorithm = SortAlgorithm::Default;
      }
    }
  }

  sort->setOutputMetainfo(source->getOutputMetainfo());
  // NB: the `body` field of the returned `WorkUnit` needs to be the `source` node,
  // not the `sort`.
  return {RelAlgExecutionUnit{source_exe_unit.input_descs,
                              std::move(source_exe_unit.input_col_descs),
                              source_exe_unit.simple_quals,
                              source_exe_unit.quals,
                              source_exe_unit.join_quals,
                              source_exe_unit.groupby_exprs,
                              source_exe_unit.target_exprs,
                              nullptr,
                              {sort_info.order_entries, sort_algorithm, limit, offset},
                              scan_total_limit,
                              source_exe_unit.query_hint,
                              source_exe_unit.query_plan_dag_hash,
                              source_exe_unit.hash_table_build_plan_dag,
                              source_exe_unit.table_id_to_node_map,
                              source_exe_unit.use_bump_allocator,
                              source_exe_unit.union_all,
                              source_exe_unit.query_state},
          source,
          max_groups_buffer_entry_guess,
          std::move(source_work_unit.query_rewriter),
          source_work_unit.input_permutation,
          source_work_unit.left_deep_join_input_sizes};
}

namespace {

/**
 *  Upper bound estimation for the number of groups. Not strictly correct and not tight,
 * but if the tables involved are really small we shouldn't waste time doing the NDV
 * estimation. We don't account for cross-joins and / or group by unnested array, which
 * is the reason this estimation isn't entirely reliable.
 */
std::pair<size_t, shared::TableKey> groups_approx_upper_bound(
    const std::vector<InputTableInfo>& table_infos) {
  CHECK(!table_infos.empty());
  const auto& first_table = table_infos.front();
  size_t max_num_groups = first_table.info.getNumTuplesUpperBound();
  auto table_key = first_table.table_key;
  for (const auto& table_info : table_infos) {
    if (table_info.info.getNumTuplesUpperBound() > max_num_groups) {
      max_num_groups = table_info.info.getNumTuplesUpperBound();
      table_key = table_info.table_key;
    }
  }
  return std::make_pair(std::max(max_num_groups, size_t(1)), table_key);
}

size_t groups_approx_fragment_upper_bound(
    const std::vector<InputTableInfo>& table_infos) {
  CHECK(!table_infos.empty());
  constexpr size_t max_groups_buffer_entry_guess_cap = 100000000;
  size_t max_num_groups = 1;
  for (const auto& table_info : table_infos) {
    const auto fragment_cardinality =
        std::max(table_info.info.getFragmentNumTuplesUpperBound(), size_t(1));
    if (max_num_groups > max_groups_buffer_entry_guess_cap / fragment_cardinality) {
      return max_groups_buffer_entry_guess_cap;
    }
    max_num_groups *= fragment_cardinality;
  }
  return std::max(max_num_groups, size_t(1));
}

const Analyzer::ColumnVar* column_var_for_group_bound(const Analyzer::Expr* expr) {
  if (const auto cast = dynamic_cast<const Analyzer::UOper*>(expr)) {
    if (cast->get_optype() == kCAST &&
        !cast->get_operand()->get_type_info().is_decimal()) {
      expr = cast->get_operand();
    }
  }
  return dynamic_cast<const Analyzer::ColumnVar*>(expr);
}

bool same_column_for_group_bound(const Analyzer::ColumnVar* lhs,
                                 const Analyzer::ColumnVar* rhs) {
  if (!lhs || !rhs) {
    return false;
  }
  const auto lhs_key = lhs->getColumnKey();
  const auto rhs_key = rhs->getColumnKey();
  return lhs->get_rte_idx() == rhs->get_rte_idx() && lhs_key.db_id == rhs_key.db_id &&
         lhs_key.table_id == rhs_key.table_id && lhs_key.column_id == rhs_key.column_id;
}

bool base_columns_contain_unique_key(
    const std::vector<const Analyzer::ColumnVar*>& columns) {
  if (columns.empty()) {
    return false;
  }
  if (!columns.front()) {
    return false;
  }
  const auto table_key = columns.front()->getTableKey();
  if (table_key.table_id < 0) {
    return false;
  }
  std::vector<const ColumnDescriptor*> column_descriptors;
  column_descriptors.reserve(columns.size());
  for (const auto column : columns) {
    if (!column || column->getTableKey() != table_key ||
        column->get_rte_idx() != columns.front()->get_rte_idx()) {
      return false;
    }
    const auto column_descriptor =
        Catalog_Namespace::get_metadata_for_column(column->getColumnKey());
    if (!column_descriptor) {
      return false;
    }
    column_descriptors.push_back(column_descriptor);
  }

  const auto catalog =
      Catalog_Namespace::SysCatalog::instance().getCatalog(table_key.db_id);
  const auto table_descriptor = Catalog_Namespace::get_metadata_for_table(table_key);
  if (!catalog || !table_descriptor) {
    return false;
  }
  for (const auto& constraint : catalog->getTableConstraints(table_descriptor)) {
    if (!Catalog_Namespace::table_constraint_is_trusted(
            constraint, g_trust_unenforced_table_constraints) ||
        (constraint.type != Catalog_Namespace::TableConstraintType::PrimaryKey &&
         constraint.type != Catalog_Namespace::TableConstraintType::Unique)) {
      continue;
    }
    const auto contains_constraint_column = [&](const std::string& column_name) {
      return std::any_of(column_descriptors.begin(),
                         column_descriptors.end(),
                         [&](const auto column_descriptor) {
                           return boost::iequals(column_descriptor->columnName,
                                                 column_name);
                         });
    };
    if (!std::all_of(constraint.column_names.begin(),
                     constraint.column_names.end(),
                     contains_constraint_column)) {
      continue;
    }
    if (constraint.type == Catalog_Namespace::TableConstraintType::PrimaryKey) {
      return true;
    }
    const auto constraint_columns_are_not_null = std::all_of(
        constraint.column_names.begin(),
        constraint.column_names.end(),
        [&](const std::string& column_name) {
          const auto it = std::find_if(column_descriptors.begin(),
                                       column_descriptors.end(),
                                       [&](const auto column_descriptor) {
                                         return boost::iequals(
                                             column_descriptor->columnName, column_name);
                                       });
          return it != column_descriptors.end() && (*it)->columnType.get_notnull();
        });
    if (constraint_columns_are_not_null) {
      return true;
    }
  }
  return false;
}

bool rel_output_columns_contain_unique_key(const RelAlgNode* node,
                                           const std::vector<size_t>& output_indices,
                                           const size_t depth = 0) {
  if (!node || output_indices.empty() || depth > 16 ||
      std::any_of(output_indices.begin(), output_indices.end(), [&](const auto index) {
        return index >= node->size();
      })) {
    return false;
  }
  if (const auto scan = dynamic_cast<const RelScan*>(node)) {
    std::vector<const Analyzer::ColumnVar*> columns;
    std::vector<std::shared_ptr<Analyzer::ColumnVar>> owned_columns;
    owned_columns.reserve(output_indices.size());
    columns.reserve(output_indices.size());
    for (const auto output_idx : output_indices) {
      const auto column_descriptor = scan->getCatalog().getMetadataForColumnBySpi(
          scan->getTableDescriptor()->tableId, output_idx + 1);
      if (!column_descriptor) {
        return false;
      }
      owned_columns.emplace_back(makeExpr<Analyzer::ColumnVar>(
          column_descriptor->columnType,
          shared::ColumnKey{scan->getCatalog().getDatabaseId(),
                            scan->getTableDescriptor()->tableId,
                            column_descriptor->columnId},
          0));
      columns.push_back(owned_columns.back().get());
    }
    return base_columns_contain_unique_key(columns);
  }
  if (dynamic_cast<const RelFilter*>(node) || dynamic_cast<const RelSort*>(node)) {
    CHECK_EQ(size_t(1), node->inputCount());
    return rel_output_columns_contain_unique_key(
        node->getInput(0), output_indices, depth + 1);
  }
  if (const auto aggregate = dynamic_cast<const RelAggregate*>(node)) {
    if (!aggregate->getGroupByCount()) {
      return false;
    }
    for (size_t group_idx = 0; group_idx < aggregate->getGroupByCount(); ++group_idx) {
      if (std::find(output_indices.begin(), output_indices.end(), group_idx) ==
          output_indices.end()) {
        return false;
      }
    }
    return true;
  }

  const auto recurse_through_inputs = [&](const auto get_input) {
    const RelAlgNode* source_node{nullptr};
    std::vector<size_t> source_indices;
    source_indices.reserve(output_indices.size());
    for (const auto output_idx : output_indices) {
      const auto input = get_input(output_idx);
      if (!input || (source_node && input->getSourceNode() != source_node)) {
        return false;
      }
      source_node = input->getSourceNode();
      source_indices.push_back(input->getIndex());
    }
    return source_node &&
           rel_output_columns_contain_unique_key(source_node, source_indices, depth + 1);
  };

  if (const auto compound = dynamic_cast<const RelCompound*>(node)) {
    if (compound->isAggregate()) {
      if (!compound->getGroupByCount()) {
        return false;
      }
      for (size_t group_idx = 0; group_idx < compound->getGroupByCount(); ++group_idx) {
        const auto contains_group_key = std::any_of(
            output_indices.begin(), output_indices.end(), [&](const auto output_idx) {
              const auto rex_ref =
                  dynamic_cast<const RexRef*>(compound->getTargetExpr(output_idx));
              return rex_ref && rex_ref->getIndex() == group_idx + 1;
            });
        if (!contains_group_key) {
          return false;
        }
      }
      return true;
    }
    return recurse_through_inputs([&](const auto output_idx) {
      return dynamic_cast<const RexInput*>(compound->getTargetExpr(output_idx));
    });
  }
  if (const auto project = dynamic_cast<const RelProject*>(node)) {
    return recurse_through_inputs([&](const auto output_idx) {
      return dynamic_cast<const RexInput*>(project->getProjectAt(output_idx));
    });
  }
  return false;
}

bool temporary_columns_contain_unique_key(
    const std::vector<const Analyzer::ColumnVar*>& columns,
    const TableIdToNodeMap& table_id_to_node_map) {
  if (columns.empty()) {
    return false;
  }
  if (!columns.front()) {
    return false;
  }
  const auto table_key = columns.front()->getTableKey();
  if (table_key.table_id >= 0) {
    return false;
  }
  std::vector<size_t> output_indices;
  output_indices.reserve(columns.size());
  for (const auto column : columns) {
    if (!column || column->getTableKey() != table_key ||
        column->get_rte_idx() != columns.front()->get_rte_idx() ||
        column->getColumnKey().column_id < 0) {
      return false;
    }
    output_indices.push_back(static_cast<size_t>(column->getColumnKey().column_id));
  }
  const auto source_node =
      get_temporary_table_source_node(table_key, table_id_to_node_map);
  return source_node &&
         rel_output_columns_contain_unique_key(source_node, output_indices);
}

bool joins_preserve_outer_row_count(const RelAlgExecutionUnit& ra_exe_unit) {
  if (ra_exe_unit.input_descs.size() <= size_t(1) ||
      ra_exe_unit.join_quals.size() + size_t(1) != ra_exe_unit.input_descs.size()) {
    return false;
  }
  for (size_t join_idx = 0; join_idx < ra_exe_unit.join_quals.size(); ++join_idx) {
    const auto& join_condition = ra_exe_unit.join_quals[join_idx];
    if (join_condition.type != JoinType::INNER) {
      return false;
    }
    const auto inner_rte_idx = static_cast<int>(join_idx + 1);
    const auto inner_table_key = ra_exe_unit.input_descs[join_idx + 1].getTableKey();
    std::vector<const Analyzer::ColumnVar*> inner_columns;
    for (const auto& qual : join_condition.quals) {
      const auto bin_oper = std::dynamic_pointer_cast<const Analyzer::BinOper>(qual);
      if (!bin_oper || bin_oper->get_optype() != kEQ) {
        continue;
      }
      const auto lhs = column_var_for_group_bound(bin_oper->get_left_operand());
      const auto rhs = column_var_for_group_bound(bin_oper->get_right_operand());
      const auto append_inner_column = [&](const Analyzer::ColumnVar* inner,
                                           const Analyzer::ColumnVar* outer) {
        if (inner && outer && inner->get_rte_idx() == inner_rte_idx &&
            outer->get_rte_idx() < inner_rte_idx &&
            inner->getTableKey() == inner_table_key) {
          inner_columns.push_back(inner);
        }
      };
      append_inner_column(lhs, rhs);
      append_inner_column(rhs, lhs);
    }
    if (!base_columns_contain_unique_key(inner_columns) &&
        !temporary_columns_contain_unique_key(inner_columns,
                                              ra_exe_unit.table_id_to_node_map)) {
      return false;
    }
  }
  return true;
}

std::optional<size_t> input_table_row_upper_bound(
    const std::vector<InputTableInfo>& table_infos,
    const shared::TableKey& table_key) {
  for (const auto& table_info : table_infos) {
    if (table_info.table_key.table_id == table_key.table_id &&
        (table_info.table_key.db_id == table_key.db_id || table_key.table_id < 0)) {
      return std::max(table_info.info.getNumTuplesUpperBound(), size_t(1));
    }
  }
  return std::nullopt;
}

}  // namespace

std::optional<size_t> fragment_dispatch::unique_temp_join_group_cardinality_upper_bound(
    const RelAlgExecutionUnit& ra_exe_unit,
    const std::vector<InputTableInfo>& table_infos) {
  std::vector<const Analyzer::ColumnVar*> group_columns;
  group_columns.reserve(ra_exe_unit.groupby_exprs.size());
  for (const auto& groupby_expr : ra_exe_unit.groupby_exprs) {
    const auto group_column =
        groupby_expr ? column_var_for_group_bound(groupby_expr.get()) : nullptr;
    if (!group_column) {
      return std::nullopt;
    }
    group_columns.push_back(group_column);
  }
  if (group_columns.empty()) {
    return std::nullopt;
  }

  std::optional<size_t> best_bound;
  const auto consider_bound = [&best_bound](const std::optional<size_t> bound) {
    if (!bound) {
      return;
    }
    best_bound = best_bound ? std::min(*best_bound, *bound) : bound;
  };
  const auto consider_temporary_key = [&](const auto& temporary_columns) {
    if (temporary_columns_contain_unique_key(temporary_columns,
                                             ra_exe_unit.table_id_to_node_map)) {
      consider_bound(input_table_row_upper_bound(
          table_infos, temporary_columns.front()->getTableKey()));
    }
  };

  consider_temporary_key(group_columns);

  struct TemporaryGroupKeyCandidate {
    shared::TableKey table_key;
    int32_t rte_idx;
    std::vector<const Analyzer::ColumnVar*> columns;
    bool ambiguous{false};
  };
  std::vector<TemporaryGroupKeyCandidate> candidates;
  const auto add_mapping = [&](const Analyzer::ColumnVar* group_column,
                               const Analyzer::ColumnVar* temporary_column) {
    if (!group_column || !temporary_column ||
        temporary_column->getTableKey().table_id >= 0) {
      return;
    }
    const auto group_it =
        std::find_if(group_columns.begin(), group_columns.end(), [&](const auto column) {
          return same_column_for_group_bound(column, group_column);
        });
    if (group_it == group_columns.end()) {
      return;
    }
    const auto group_idx = static_cast<size_t>(group_it - group_columns.begin());
    const auto candidate_it =
        std::find_if(candidates.begin(), candidates.end(), [&](const auto& candidate) {
          return candidate.table_key == temporary_column->getTableKey() &&
                 candidate.rte_idx == temporary_column->get_rte_idx();
        });
    auto& candidate =
        candidate_it == candidates.end()
            ? candidates.emplace_back(TemporaryGroupKeyCandidate{
                  temporary_column->getTableKey(),
                  temporary_column->get_rte_idx(),
                  std::vector<const Analyzer::ColumnVar*>(group_columns.size(), nullptr)})
            : *candidate_it;
    auto& mapped_column = candidate.columns[group_idx];
    if (mapped_column && !same_column_for_group_bound(mapped_column, temporary_column)) {
      candidate.ambiguous = true;
      return;
    }
    mapped_column = temporary_column;
  };

  for (const auto& join_condition : ra_exe_unit.join_quals) {
    if (join_condition.type != JoinType::INNER) {
      continue;
    }
    for (const auto& qual : join_condition.quals) {
      const auto bin_oper = std::dynamic_pointer_cast<const Analyzer::BinOper>(qual);
      if (!bin_oper || bin_oper->get_optype() != kEQ) {
        continue;
      }
      const auto lhs_tuple =
          dynamic_cast<const Analyzer::ExpressionTuple*>(bin_oper->get_left_operand());
      const auto rhs_tuple =
          dynamic_cast<const Analyzer::ExpressionTuple*>(bin_oper->get_right_operand());
      if (lhs_tuple || rhs_tuple) {
        if (!lhs_tuple || !rhs_tuple ||
            lhs_tuple->getTuple().size() != rhs_tuple->getTuple().size()) {
          continue;
        }
        for (size_t tuple_idx = 0; tuple_idx < lhs_tuple->getTuple().size();
             ++tuple_idx) {
          const auto lhs =
              column_var_for_group_bound(lhs_tuple->getTuple()[tuple_idx].get());
          const auto rhs =
              column_var_for_group_bound(rhs_tuple->getTuple()[tuple_idx].get());
          add_mapping(lhs, rhs);
          add_mapping(rhs, lhs);
        }
        continue;
      }
      const auto lhs = column_var_for_group_bound(bin_oper->get_left_operand());
      const auto rhs = column_var_for_group_bound(bin_oper->get_right_operand());
      add_mapping(lhs, rhs);
      add_mapping(rhs, lhs);
    }
  }
  for (const auto& candidate : candidates) {
    if (!candidate.ambiguous &&
        std::all_of(candidate.columns.begin(),
                    candidate.columns.end(),
                    [](const auto column) { return column != nullptr; })) {
      consider_temporary_key(candidate.columns);
    }
  }
  return best_bound;
}

namespace {

size_t estimated_groupby_output_row_width(const RelAlgExecutionUnit& ra_exe_unit) {
  const size_t col_count = std::max(
      ra_exe_unit.groupby_exprs.size() + ra_exe_unit.target_exprs.size(), size_t(1));
  return col_count * sizeof(int64_t);
}

size_t clamp_group_entries_to_gpu_slab(const RelAlgExecutionUnit& ra_exe_unit,
                                       const Executor* executor,
                                       const size_t entry_count) {
  if (!entry_count) {
    return entry_count;
  }
  CHECK(executor);
  const auto row_width = estimated_groupby_output_row_width(ra_exe_unit);
  if (!row_width) {
    return entry_count;
  }
  const auto max_gpu_slab_size = executor->maxGpuSlabSize();
  if (!max_gpu_slab_size) {
    return entry_count;
  }
  constexpr size_t kGpuSlabHeadroomDivisor = 16;
  const auto usable_bytes =
      max_gpu_slab_size - (max_gpu_slab_size / kGpuSlabHeadroomDivisor);
  const auto slab_limited_entries = std::max(usable_bytes / row_width, size_t(1));
  return std::min(entry_count, slab_limited_entries);
}

}  // namespace

std::optional<size_t> fragment_dispatch::slab_limited_speculative_groupby_entry_guess(
    const RelAlgExecutionUnit& ra_exe_unit,
    const Executor* executor,
    const size_t proven_upper_bound) {
  const auto slab_limited_bound =
      clamp_group_entries_to_gpu_slab(ra_exe_unit, executor, proven_upper_bound);
  return proven_upper_bound > slab_limited_bound
             ? std::optional<size_t>(slab_limited_bound)
             : std::nullopt;
}

namespace {

size_t available_buffer_memory_bytes(const Buffer_Namespace::MemoryInfo& memory_info) {
  return Buffer_Namespace::get_reclaimable_size_bytes(memory_info);
}

size_t min_available_gpu_buffer_memory_bytes(const Executor* executor) {
  CHECK(executor);
  const auto memory_info =
      executor->getDataMgr()->getMemoryInfo(Data_Namespace::MemoryLevel::GPU_LEVEL);
  if (memory_info.empty()) {
    return std::numeric_limits<size_t>::max();
  }
  size_t min_available_bytes = std::numeric_limits<size_t>::max();
  for (const auto& info : memory_info) {
    min_available_bytes =
        std::min(min_available_bytes, available_buffer_memory_bytes(info));
  }
  return min_available_bytes;
}

size_t selected_or_available_gpu_device_count(const Executor* executor) {
  CHECK(executor);
  if (executor->isDevicesToUseInitialized()) {
    return executor->getAvailableDevicesToProcessQuery().size();
  }
  const auto data_mgr = executor->getDataMgr();
  if (!data_mgr || !data_mgr->gpusPresent()) {
    return 0;
  }
  const auto cuda_mgr = data_mgr->getCudaMgr();
  return cuda_mgr ? static_cast<size_t>(cuda_mgr->getDeviceCount()) : size_t(0);
}

std::optional<shared::TableKey> groupby_source_table_key(
    const RelAlgExecutionUnit& ra_exe_unit) {
  auto comparator = Analyzer::ColumnVar::colvar_comp;
  std::optional<shared::TableKey> source_table_key;
  for (const auto& groupby_expr : ra_exe_unit.groupby_exprs) {
    if (!groupby_expr) {
      continue;
    }
    std::set<const Analyzer::ColumnVar*,
             bool (*)(const Analyzer::ColumnVar*, const Analyzer::ColumnVar*)>
        colvar_set(comparator);
    groupby_expr->collect_column_var(colvar_set, /*include_agg=*/false);
    for (const auto column : colvar_set) {
      CHECK(column);
      if (!source_table_key) {
        source_table_key = column->getTableKey();
      } else if (*source_table_key != column->getTableKey()) {
        return std::nullopt;
      }
    }
  }
  if (!source_table_key) {
    return std::nullopt;
  }
  for (const auto& input_desc : ra_exe_unit.input_descs) {
    if (input_desc.getSourceType() == InputSourceType::TABLE &&
        input_desc.getTableKey() == *source_table_key) {
      return source_table_key;
    }
  }
  return std::nullopt;
}

std::optional<size_t> single_integer_groupby_range_cardinality(
    const RelAlgExecutionUnit& ra_exe_unit,
    const std::vector<InputTableInfo>& table_infos,
    const Executor* executor) {
  if (ra_exe_unit.groupby_exprs.size() != size_t(1) ||
      !groupby_source_table_key(ra_exe_unit) || !ra_exe_unit.groupby_exprs.front()) {
    return std::nullopt;
  }
  const auto& groupby_expr = ra_exe_unit.groupby_exprs.front();
  const auto& groupby_ti = groupby_expr->get_type_info();
  const bool has_integer_range =
      groupby_ti.is_number() || groupby_ti.is_boolean() || groupby_ti.is_time() ||
      (groupby_ti.is_string() && groupby_ti.get_compression() == kENCODING_DICT);
  if (!has_integer_range) {
    return std::nullopt;
  }
  const auto expr_range =
      getExpressionRange(groupby_expr.get(),
                         table_infos,
                         executor,
                         boost::make_optional(ra_exe_unit.simple_quals));
  if (expr_range.getType() != ExpressionRangeType::Integer ||
      expr_range.getIntMin() > expr_range.getIntMax()) {
    return std::nullopt;
  }
  try {
    checked_int64_t cardinality = checked_int64_t(expr_range.getIntMax()) -
                                  checked_int64_t(expr_range.getIntMin()) +
                                  checked_int64_t(1);
    if (expr_range.hasNulls()) {
      ++cardinality;
    }
    if (cardinality <= 0) {
      return std::nullopt;
    }
    return static_cast<size_t>(static_cast<int64_t>(cardinality));
  } catch (...) {
    return std::nullopt;
  }
}

bool dense_single_integer_groupby_fits_global_gpu_buffer(
    const RelAlgExecutionUnit& ra_exe_unit,
    const std::optional<size_t> range_cardinality,
    const size_t max_groups_buffer_entry_guess,
    const Executor* executor) {
  if (!range_cardinality || max_groups_buffer_entry_guess == 0) {
    return false;
  }
  constexpr size_t kMaxPerfectHashRangeToEstimatedGroupsRatio = 2;
  if (max_groups_buffer_entry_guess <=
      std::numeric_limits<size_t>::max() / kMaxPerfectHashRangeToEstimatedGroupsRatio) {
    if (*range_cardinality >
        max_groups_buffer_entry_guess * kMaxPerfectHashRangeToEstimatedGroupsRatio) {
      return false;
    }
  }

  const size_t estimated_row_width = estimated_groupby_output_row_width(ra_exe_unit);
  constexpr size_t kGroupByMemoryHeadroomDivisor = 5;
  const auto available_bytes = min_available_gpu_buffer_memory_bytes(executor);
  const auto budget_bytes =
      available_bytes - (available_bytes / kGroupByMemoryHeadroomDivisor);
  if (*range_cardinality > std::numeric_limits<size_t>::max() / estimated_row_width) {
    return false;
  }
  return *range_cardinality * estimated_row_width <= budget_bytes;
}

bool small_groupby_global_buffer_should_stay_multifrag(
    const RelAlgExecutionUnit& ra_exe_unit,
    const size_t max_groups_buffer_entry_guess,
    const Executor* executor) {
  CHECK(executor);
  if (max_groups_buffer_entry_guess == 0) {
    return false;
  }
  const auto row_width = estimated_groupby_output_row_width(ra_exe_unit);
  if (!row_width ||
      max_groups_buffer_entry_guess > std::numeric_limits<size_t>::max() / row_width) {
    return false;
  }
  const auto max_gpu_slab_size = executor->maxGpuSlabSize();
  if (!max_gpu_slab_size) {
    return false;
  }
  constexpr size_t kSmallGroupByBufferSlabFraction = 64;
  const auto small_buffer_threshold =
      std::max(max_gpu_slab_size / kSmallGroupByBufferSlabFraction, row_width);
  return max_groups_buffer_entry_guess * row_width <= small_buffer_threshold;
}

bool is_projection(const RelAlgExecutionUnit& ra_exe_unit) {
  return ra_exe_unit.groupby_exprs.size() == 1 && !ra_exe_unit.groupby_exprs.front();
}

bool is_groupby_execution_unit(const RelAlgExecutionUnit& ra_exe_unit) {
  return !ra_exe_unit.groupby_exprs.empty() && !is_projection(ra_exe_unit);
}

bool groupby_keys_reference_only_table(const RelAlgExecutionUnit& ra_exe_unit,
                                       const shared::TableKey& table_key) {
  const auto source_table_key = groupby_source_table_key(ra_exe_unit);
  return source_table_key && *source_table_key == table_key;
}

bool groupby_has_nonconstant_expr(const RelAlgExecutionUnit& ra_exe_unit) {
  for (const auto& groupby_expr : ra_exe_unit.groupby_exprs) {
    if (groupby_expr && !dynamic_cast<const Analyzer::Constant*>(groupby_expr.get())) {
      return true;
    }
  }
  return false;
}

std::optional<size_t> groupby_kernel_batch_row_upper_bound(
    const RelAlgExecutionUnit& ra_exe_unit,
    const std::vector<InputTableInfo>& table_infos,
    const Executor* executor) {
  if (!executor || ra_exe_unit.input_descs.size() != size_t(1) ||
      table_infos.size() != size_t(1) || !is_groupby_execution_unit(ra_exe_unit) ||
      ra_exe_unit.union_all) {
    return std::nullopt;
  }
  const auto source_type = ra_exe_unit.input_descs.front().getSourceType();
  if (source_type != InputSourceType::TABLE && source_type != InputSourceType::RESULT) {
    return std::nullopt;
  }
  const auto device_count = selected_or_available_gpu_device_count(executor);
  if (!device_count) {
    return std::nullopt;
  }
  const auto total_rows =
      std::max(table_infos.front().info.getNumTuplesUpperBound(), size_t(1));
  const auto fragment_rows =
      std::max(table_infos.front().info.getFragmentNumTuplesUpperBound(), size_t(1));
  if (total_rows <= fragment_rows) {
    return std::nullopt;
  }
  const auto per_device_rows = (total_rows + device_count - 1) / device_count;
  return std::max(fragment_rows, per_device_rows);
}

std::optional<size_t> outer_only_join_groupby_fragment_upper_bound(
    const RelAlgExecutionUnit& ra_exe_unit,
    const std::vector<InputTableInfo>& table_infos,
    const Executor* executor) {
  if (!executor || ra_exe_unit.input_descs.size() <= size_t(1) ||
      table_infos.size() != ra_exe_unit.input_descs.size() ||
      !is_groupby_execution_unit(ra_exe_unit) || ra_exe_unit.union_all) {
    return std::nullopt;
  }
  if (selected_or_available_gpu_device_count(executor) != size_t(1)) {
    return std::nullopt;
  }
  const auto& outer_desc = ra_exe_unit.input_descs.front();
  if (outer_desc.getSourceType() != InputSourceType::TABLE) {
    return std::nullopt;
  }
  const auto outer_table_key = outer_desc.getTableKey();
  if (table_infos.front().table_key != outer_table_key ||
      !groupby_keys_reference_only_table(ra_exe_unit, outer_table_key)) {
    return std::nullopt;
  }
  const auto total_rows =
      std::max(table_infos.front().info.getNumTuplesUpperBound(), size_t(1));
  const auto fragment_rows =
      std::max(table_infos.front().info.getFragmentNumTuplesUpperBound(), size_t(1));
  if (total_rows <= fragment_rows) {
    return std::nullopt;
  }
  return fragment_rows;
}

}  // namespace

std::optional<size_t> fragment_dispatch::non_amplifying_join_groupby_initial_guess(
    const RelAlgExecutionUnit& ra_exe_unit,
    const std::vector<InputTableInfo>& table_infos) {
  if (ra_exe_unit.input_descs.size() <= size_t(1) ||
      table_infos.size() != ra_exe_unit.input_descs.size() ||
      !is_groupby_execution_unit(ra_exe_unit) || ra_exe_unit.union_all ||
      groupby_source_table_key(ra_exe_unit) ||
      !joins_preserve_outer_row_count(ra_exe_unit)) {
    return std::nullopt;
  }
  const auto& outer_desc = ra_exe_unit.input_descs.front();
  if (outer_desc.getSourceType() != InputSourceType::TABLE ||
      table_infos.front().table_key != outer_desc.getTableKey()) {
    return std::nullopt;
  }
  const auto fragment_rows = table_infos.front().info.getFragmentNumTuplesUpperBound();
  return fragment_rows ? std::make_optional(std::max(fragment_rows, size_t(1)))
                       : std::nullopt;
}

namespace {

std::optional<size_t> temporary_result_groupby_kernel_upper_bound(
    const RelAlgExecutionUnit& ra_exe_unit,
    const std::vector<InputTableInfo>& table_infos,
    const Executor* executor) {
  if (ra_exe_unit.input_descs.empty() ||
      ra_exe_unit.input_descs.front().getSourceType() != InputSourceType::RESULT) {
    return std::nullopt;
  }
  return groupby_kernel_batch_row_upper_bound(ra_exe_unit, table_infos, executor);
}

size_t kernel_per_fragment_groupby_entry_guess(
    const RelAlgExecutionUnit& ra_exe_unit,
    const std::vector<InputTableInfo>& table_infos,
    const Executor* executor) {
  const auto fragment_upper_bound =
      outer_only_join_groupby_fragment_upper_bound(ra_exe_unit, table_infos, executor)
          .value_or(groups_approx_fragment_upper_bound(table_infos));
  const auto fragment_groups_buffer_entry_guess =
      clamp_group_entries_to_gpu_slab(ra_exe_unit, executor, fragment_upper_bound);
  const auto batch_kernel_upper_bound =
      groupby_kernel_batch_row_upper_bound(ra_exe_unit, table_infos, executor);
  if (!batch_kernel_upper_bound) {
    return fragment_groups_buffer_entry_guess;
  }
  const auto batch_groups_buffer_entry_guess =
      clamp_group_entries_to_gpu_slab(ra_exe_unit, executor, *batch_kernel_upper_bound);
  return std::max(fragment_groups_buffer_entry_guess, batch_groups_buffer_entry_guess);
}

std::optional<size_t> temporary_result_groupby_entry_floor(
    const RelAlgExecutionUnit& ra_exe_unit,
    const std::vector<InputTableInfo>& table_infos,
    const Executor* executor) {
  const auto temporary_kernel_upper_bound =
      temporary_result_groupby_kernel_upper_bound(ra_exe_unit, table_infos, executor);
  if (!temporary_kernel_upper_bound) {
    return std::nullopt;
  }
  return kernel_per_fragment_groupby_entry_guess(ra_exe_unit, table_infos, executor);
}

bool should_raise_gpu_groupby_entry_guess(const RelAlgExecutionUnit& ra_exe_unit,
                                          const std::vector<InputTableInfo>& table_infos,
                                          const size_t current_groups_buffer_entry_guess,
                                          const size_t groups_buffer_entry_floor,
                                          const Executor* executor) {
  if (groups_buffer_entry_floor <= current_groups_buffer_entry_guess) {
    return false;
  }
  if (temporary_result_groupby_entry_floor(ra_exe_unit, table_infos, executor)) {
    return true;
  }
  return current_groups_buffer_entry_guess <= size_t(1) &&
         groupby_has_nonconstant_expr(ra_exe_unit);
}

}  // namespace

bool fragment_dispatch::should_prefer_kernel_per_fragment_groupby(
    const RelAlgExecutionUnit& ra_exe_unit,
    const std::vector<InputTableInfo>& table_infos,
    const size_t max_groups_buffer_entry_guess,
    const Executor* executor) {
  if (ra_exe_unit.input_descs.empty() ||
      table_infos.size() != ra_exe_unit.input_descs.size() ||
      !is_groupby_execution_unit(ra_exe_unit)) {
    return false;
  }
  const auto range_cardinality =
      single_integer_groupby_range_cardinality(ra_exe_unit, table_infos, executor);
  if (dense_single_integer_groupby_fits_global_gpu_buffer(
          ra_exe_unit, range_cardinality, max_groups_buffer_entry_guess, executor)) {
    return false;
  }
  const auto outer_fragment_upper_bound =
      outer_only_join_groupby_fragment_upper_bound(ra_exe_unit, table_infos, executor);
  auto effective_global_groups_buffer_entry_guess = max_groups_buffer_entry_guess;
  if (outer_fragment_upper_bound) {
    const auto outer_row_upper_bound =
        std::max(table_infos.front().info.getNumTuplesUpperBound(), size_t(1));
    // A known integer domain is an exact upper bound on the number of groups, even
    // when a temporary RHS makes the outer table's row count look like the only safe
    // bound. Use it before deciding to pay for one kernel launch per fragment.
    effective_global_groups_buffer_entry_guess =
        range_cardinality
            ? std::min(outer_row_upper_bound, *range_cardinality)
            : std::max(max_groups_buffer_entry_guess, outer_row_upper_bound);
  }
  if (small_groupby_global_buffer_should_stay_multifrag(
          ra_exe_unit, effective_global_groups_buffer_entry_guess, executor)) {
    return false;
  }
  const auto raw_fragment_upper_bound = outer_fragment_upper_bound.value_or(
      groups_approx_fragment_upper_bound(table_infos));
  const auto raw_fragment_groups_buffer_entry_guess =
      clamp_group_entries_to_gpu_slab(ra_exe_unit, executor, raw_fragment_upper_bound);
  const auto fragment_groups_buffer_entry_guess =
      kernel_per_fragment_groupby_entry_guess(ra_exe_unit, table_infos, executor);
  if (fragment_groups_buffer_entry_guess >= effective_global_groups_buffer_entry_guess) {
    return false;
  }
  constexpr size_t kMinGlobalToFragmentGroupRatio = 8;
  return effective_global_groups_buffer_entry_guess /
             std::max(raw_fragment_groups_buffer_entry_guess, size_t(1)) >=
         kMinGlobalToFragmentGroupRatio;
}

namespace {

std::optional<size_t> projection_fragment_output_upper_bound(
    const RelAlgExecutionUnit& ra_exe_unit,
    const std::vector<InputTableInfo>& table_infos) {
  if (!is_projection(ra_exe_unit) || ra_exe_unit.input_descs.size() != size_t(1) ||
      table_infos.size() != size_t(1) || ra_exe_unit.union_all) {
    return std::nullopt;
  }
  const auto fragment_tuple_bound =
      table_infos.front().info.getFragmentNumTuplesUpperBound();
  if (!fragment_tuple_bound) {
    return std::nullopt;
  }
  return std::max(fragment_tuple_bound, size_t(1));
}

bool should_prefer_kernel_per_fragment_projection(
    const size_t global_output_upper_bound,
    const size_t device_count,
    const size_t fragment_output_upper_bound) {
  if (!device_count) {
    return false;
  }
  const auto per_device_scan_limit =
      (global_output_upper_bound + device_count - 1) / device_count;
  if (per_device_scan_limit <= fragment_output_upper_bound) {
    return false;
  }
  constexpr size_t kMinMultifragToFragmentProjectionRatio = 8;
  return per_device_scan_limit / std::max(fragment_output_upper_bound, size_t(1)) >=
         kMinMultifragToFragmentProjectionRatio;
}

std::optional<size_t> projection_output_row_width_upper_bound(
    const RelAlgExecutionUnit& ra_exe_unit) {
  if (!is_projection(ra_exe_unit) || ra_exe_unit.target_exprs.empty()) {
    return std::nullopt;
  }
  // Projection buffers prepend an int64 row-index column before the target columns.
  size_t row_width = sizeof(int64_t);
  for (const auto& target_expr : ra_exe_unit.target_exprs) {
    const auto logical_ti = get_logical_type_info(target_expr->get_type_info());
    if (logical_ti.is_varlen()) {
      return std::nullopt;
    }
    const auto elem_size = logical_ti.get_size();
    if (elem_size <= 0) {
      return std::nullopt;
    }
    const auto elem_width =
        std::max<size_t>(static_cast<size_t>(elem_size), sizeof(int64_t));
    if (row_width > std::numeric_limits<size_t>::max() - elem_width) {
      return std::nullopt;
    }
    row_width += elem_width;
  }
  return std::max(row_width, sizeof(int64_t));
}

}  // namespace

std::optional<size_t> fragment_dispatch::projection_batched_fragment_output_upper_bound(
    const std::vector<InputTableInfo>& table_infos,
    const size_t max_rows_per_batch) {
  if (table_infos.size() != size_t(1) || max_rows_per_batch == 0) {
    return std::nullopt;
  }
  const auto& fragments = table_infos.front().info.fragments;
  if (fragments.empty()) {
    return std::nullopt;
  }

  std::map<int, std::vector<size_t>> fragment_rows_by_device;
  size_t largest_fragment_rows = 0;
  for (const auto& fragment : fragments) {
    if (fragment.deviceIds.size() <= static_cast<size_t>(Data_Namespace::GPU_LEVEL)) {
      return std::nullopt;
    }
    const auto device_id = fragment.deviceIds[Data_Namespace::GPU_LEVEL];
    if (device_id < 0) {
      return std::nullopt;
    }
    const auto fragment_rows = fragment.getNumTuples();
    if (fragment_rows == 0) {
      continue;
    }
    if (fragment_rows > max_rows_per_batch) {
      return std::nullopt;
    }
    largest_fragment_rows = std::max(largest_fragment_rows, fragment_rows);
    fragment_rows_by_device[device_id].push_back(fragment_rows);
  }

  if (fragment_rows_by_device.empty()) {
    return std::nullopt;
  }

  auto batching_stats = [](const std::vector<size_t>& fragment_rows,
                           const size_t row_limit) {
    std::pair<size_t, size_t> stats{0, 0};
    size_t current_batch_rows = 0;
    for (const auto rows : fragment_rows) {
      if (current_batch_rows > 0 && current_batch_rows > row_limit - rows) {
        ++stats.first;
        stats.second = std::max(stats.second, current_batch_rows);
        current_batch_rows = 0;
      }
      current_batch_rows += rows;
    }
    if (current_batch_rows > 0) {
      ++stats.first;
      stats.second = std::max(stats.second, current_batch_rows);
    }
    return stats;
  };

  std::map<int, size_t> target_batch_count_by_device;
  for (const auto& [device_id, fragment_rows] : fragment_rows_by_device) {
    target_batch_count_by_device[device_id] =
        batching_stats(fragment_rows, max_rows_per_batch).first;
  }

  auto preserves_target_batch_counts = [&](const size_t row_limit) {
    for (const auto& [device_id, fragment_rows] : fragment_rows_by_device) {
      if (batching_stats(fragment_rows, row_limit).first >
          target_batch_count_by_device.at(device_id)) {
        return false;
      }
    }
    return true;
  };

  size_t lower_bound = largest_fragment_rows;
  size_t upper_bound = max_rows_per_batch;
  while (lower_bound < upper_bound) {
    const auto midpoint = lower_bound + (upper_bound - lower_bound) / size_t(2);
    if (preserves_target_batch_counts(midpoint)) {
      upper_bound = midpoint;
    } else {
      lower_bound = midpoint + size_t(1);
    }
  }

  size_t max_batch_rows = 0;
  for (const auto& [device_id, fragment_rows] : fragment_rows_by_device) {
    (void)device_id;
    max_batch_rows =
        std::max(max_batch_rows, batching_stats(fragment_rows, lower_bound).second);
  }
  return max_batch_rows == 0 ? std::nullopt : std::optional<size_t>(max_batch_rows);
}

namespace {

std::optional<size_t> projection_fragment_output_bound_for_preflight_bypass(
    const RelAlgExecutionUnit& ra_exe_unit,
    const std::vector<InputTableInfo>& table_infos,
    const Executor* executor) {
  if (ra_exe_unit.scan_limit != 0 || !ra_exe_unit.sort_info.order_entries.empty()) {
    return std::nullopt;
  }
  const auto fragment_output_upper_bound =
      projection_fragment_output_upper_bound(ra_exe_unit, table_infos);
  if (!fragment_output_upper_bound) {
    return std::nullopt;
  }
  const auto device_count = selected_or_available_gpu_device_count(executor);
  const auto global_output_upper_bound = groups_approx_upper_bound(table_infos).first;
  if (!should_prefer_kernel_per_fragment_projection(
          global_output_upper_bound, device_count, *fragment_output_upper_bound)) {
    return std::nullopt;
  }
  const auto row_width = projection_output_row_width_upper_bound(ra_exe_unit);
  if (!row_width) {
    return fragment_output_upper_bound;
  }
  const auto available_bytes = min_available_gpu_buffer_memory_bytes(executor);
  const auto projection_buffer_budget =
      std::min(g_max_memory_allocation_size, available_bytes / size_t(4));
  const auto max_rows_by_budget = projection_buffer_budget / *row_width;
  if (max_rows_by_budget <= *fragment_output_upper_bound) {
    return fragment_output_upper_bound;
  }
  if (const auto batched_fragment_output_upper_bound =
          fragment_dispatch::projection_batched_fragment_output_upper_bound(
              table_infos, max_rows_by_budget)) {
    return std::max(*fragment_output_upper_bound, *batched_fragment_output_upper_bound);
  }
  const auto per_device_output_upper_bound =
      (global_output_upper_bound + device_count - 1) / device_count;
  const auto output_upper_bound =
      std::min(per_device_output_upper_bound, max_rows_by_budget);
  return std::max(*fragment_output_upper_bound, output_upper_bound);
}

}  // namespace

std::optional<size_t> fragment_dispatch::exact_per_device_projection_output_bound(
    const RelAlgExecutionUnit& ra_exe_unit,
    const std::vector<InputTableInfo>& table_infos) {
  if (table_infos.size() != size_t(1) || ra_exe_unit.per_device_cardinality.empty()) {
    return std::nullopt;
  }

  const auto& fragments = table_infos.front().info.fragments;
  if (fragments.empty()) {
    return std::nullopt;
  }

  std::unordered_map<size_t, int> fragment_devices;
  fragment_devices.reserve(fragments.size());
  for (const auto& fragment : fragments) {
    if (fragment.fragmentId < 0 ||
        fragment.deviceIds.size() <= static_cast<size_t>(Data_Namespace::GPU_LEVEL)) {
      return std::nullopt;
    }
    fragment_devices.emplace(static_cast<size_t>(fragment.fragmentId),
                             fragment.deviceIds[Data_Namespace::GPU_LEVEL]);
  }
  if (fragment_devices.size() != fragments.size()) {
    return std::nullopt;
  }

  std::unordered_set<size_t> covered_fragments;
  covered_fragments.reserve(fragments.size());
  std::unordered_set<int> covered_devices;
  size_t max_cardinality = 0;
  for (const auto& [fragment_ids, cardinality] : ra_exe_unit.per_device_cardinality) {
    if (fragment_ids.empty()) {
      return std::nullopt;
    }
    std::optional<int> group_device;
    for (const auto fragment_id : fragment_ids) {
      const auto device_it = fragment_devices.find(fragment_id);
      if (device_it == fragment_devices.end() ||
          !covered_fragments.insert(fragment_id).second) {
        return std::nullopt;
      }
      if (!group_device) {
        group_device = device_it->second;
      } else if (*group_device != device_it->second) {
        return std::nullopt;
      }
    }
    CHECK(group_device);
    if (!covered_devices.insert(*group_device).second) {
      return std::nullopt;
    }
    max_cardinality = std::max(max_cardinality, cardinality);
  }
  if (covered_fragments.size() != fragment_devices.size()) {
    return std::nullopt;
  }
  return std::max(max_cardinality, size_t(1));
}

namespace {

bool should_use_exact_projection_output_bound(const RelAlgExecutionUnit& ra_exe_unit,
                                              const ExecutionOptions& eo) {
  return eo.materializes_for_later_step && ra_exe_unit.input_descs.size() == size_t(1) &&
         ra_exe_unit.join_quals.empty() &&
         !(ra_exe_unit.simple_quals.empty() && ra_exe_unit.quals.empty()) &&
         projection_output_row_width_upper_bound(ra_exe_unit).has_value();
}

bool can_output_columnar(const RelAlgExecutionUnit& ra_exe_unit,
                         const RenderInfo* render_info,
                         const RelAlgNode* body) {
  if (!is_projection(ra_exe_unit)) {
    return false;
  }
  if (render_info && render_info->isInSitu()) {
    return false;
  }
  if (!ra_exe_unit.sort_info.order_entries.empty()) {
    // disable output columnar when we have top-sort node query
    return false;
  }
  bool flatbuffer_is_used = false;
  for (const auto& target_expr : ra_exe_unit.target_exprs) {
    const auto ti = target_expr->get_type_info();
    // Usage of FlatBuffer memory layout implies columnar-only support.
    if (ti.usesFlatBuffer()) {
      flatbuffer_is_used = true;
      continue;
    }
    // We don't currently support varlen columnar projections, so
    // return false if we find one
    // TODO: notice that currently ti.supportsFlatBuffer() == ti.is_varlen()
    if (ti.is_varlen()) {
      return false;
    }
  }
  if (auto top_project = dynamic_cast<const RelProject*>(body)) {
    if (top_project->isRowwiseOutputForced()) {
      if (flatbuffer_is_used) {
        throw std::runtime_error(
            "Cannot force rowwise output when FlatBuffer layout is used.");
      }
      return false;
    }
  }
  return true;
}

bool should_output_columnar(const RelAlgExecutionUnit& ra_exe_unit) {
  for (const auto& target_expr : ra_exe_unit.target_exprs) {
    if (target_expr->get_type_info().usesFlatBuffer()) {
      // using FlatBuffer memory layout implies columnar-only output
      return true;
    }
  }
  return g_columnar_large_projections &&
         ra_exe_unit.scan_limit >= g_columnar_large_projections_threshold;
}

/**
 * Determines whether a query needs to compute the size of its output buffer. Returns
 * true for projection queries with no LIMIT or a LIMIT that exceeds the high scan limit
 * threshold (meaning it would be cheaper to compute the number of rows passing or use
 * the bump allocator than allocate the current scan limit per GPU)
 */
bool compute_output_buffer_size(const RelAlgExecutionUnit& ra_exe_unit) {
  for (const auto target_expr : ra_exe_unit.target_exprs) {
    if (dynamic_cast<const Analyzer::AggExpr*>(target_expr)) {
      return false;
    }
  }
  size_t preflight_count_query_threshold = g_preflight_count_query_threshold;
  if (ra_exe_unit.query_hint.isHintRegistered(QueryHint::kPreflightCountQueryThreshold)) {
    preflight_count_query_threshold =
        ra_exe_unit.query_hint.preflight_count_query_threshold;
    VLOG(1) << "Set the pre-flight count query's threshold as "
            << preflight_count_query_threshold << " by a query hint";
  }
  if (is_projection(ra_exe_unit) &&
      (!ra_exe_unit.scan_limit ||
       ra_exe_unit.scan_limit > preflight_count_query_threshold)) {
    return true;
  }
  return false;
}

inline bool exe_unit_has_quals(const RelAlgExecutionUnit ra_exe_unit) {
  return !(ra_exe_unit.quals.empty() && ra_exe_unit.join_quals.empty() &&
           ra_exe_unit.simple_quals.empty());
}

bool is_empty_native_integer_column(const Analyzer::Expr* arg,
                                    const ExpressionRange& range) {
  if (!arg->get_type_info().is_integer() || range.getIntMin() != 0 ||
      range.getIntMax() != -1) {
    return false;
  }
  const auto* cv = dynamic_cast<const Analyzer::ColumnVar*>(arg);
  if (!cv || dynamic_cast<const Analyzer::Var*>(cv)) {
    return false;
  }
  const auto key = cv->getTableKey();
  if (key.table_id <= 0 || key.db_id <= 0) {
    return false;
  }
  const auto* td = Catalog_Namespace::get_metadata_for_table(key, false);
  return td && td->storageType.empty() && !td->isView && !td->is_system_table &&
         !td->isTemporaryTable() && !td->nShards && td->shard < 0;
}

RelAlgExecutionUnit decide_approx_count_distinct_implementation(
    const RelAlgExecutionUnit& ra_exe_unit_in,
    const std::vector<InputTableInfo>& table_infos,
    const Executor* executor,
    const ExecutorDeviceType device_type_in,
    const bool allow_local_empty_bitmap,
    std::vector<std::shared_ptr<Analyzer::Expr>>& target_exprs_owned) {
  RelAlgExecutionUnit ra_exe_unit = ra_exe_unit_in;
  for (size_t i = 0; i < ra_exe_unit.target_exprs.size(); ++i) {
    const auto target_expr = ra_exe_unit.target_exprs[i];
    const auto agg_info = get_target_info(target_expr, g_bigint_count);
    if (agg_info.agg_kind != kAPPROX_COUNT_DISTINCT) {
      continue;
    }
    CHECK(dynamic_cast<const Analyzer::AggExpr*>(target_expr));
    const auto arg = static_cast<Analyzer::AggExpr*>(target_expr)->get_own_arg();
    CHECK(arg);
    bool use_precise_count_distinct{false};
    if (g_force_exact_count_for_approx_count_distinct) {
      use_precise_count_distinct = true;
    } else {
      const auto& arg_ti = arg->get_type_info();
      // Avoid calling getExpressionRange for variable length types (string and array),
      // it'd trigger an assertion since that API expects to be called only for types
      // for which the notion of range is well-defined. A bit of a kludge, but the
      // logic to reject these types anyway is at lower levels in the stack and not
      // really worth pulling into a separate function for now.
      if (!(arg_ti.is_number() || arg_ti.is_boolean() || arg_ti.is_time() ||
            (arg_ti.is_string() && arg_ti.get_compression() == kENCODING_DICT))) {
        continue;
      }
      const auto arg_range = getExpressionRange(arg.get(), table_infos, executor);
      if (arg_range.getType() != ExpressionRangeType::Integer) {
        continue;
      }
      // Use a consistent threshold for the precise count-distinct implementation.
      const auto device_type = device_type_in;
      // An integer column with no non-NULL values has a canonical empty range.
      // Its exact descriptor uses one 64-bit bitmap, unlike an unrepresentable span.
      const bool empty_integer_column =
          allow_local_empty_bitmap &&
          is_empty_native_integer_column(arg.get(), arg_range);
      const auto bitmap_sz_bits =
          empty_integer_column
              ? int64_t{64}
              : count_distinct_bitmap_bits(arg_range.getIntMin(), arg_range.getIntMax());
      if (!bitmap_sz_bits) {
        continue;
      }
      const auto sub_bitmap_count =
          get_count_distinct_sub_bitmap_count(bitmap_sz_bits, ra_exe_unit, device_type);
      int64_t approx_bitmap_sz_bits{0};
      const auto error_rate_expr =
          static_cast<Analyzer::AggExpr*>(target_expr)->get_arg1();
      if (error_rate_expr) {
        CHECK(error_rate_expr->get_type_info().get_type() == kINT);
        auto const error_rate =
            dynamic_cast<Analyzer::Constant const*>(error_rate_expr.get());
        CHECK(error_rate);
        CHECK_GE(error_rate->get_constval().intval, 1);
        approx_bitmap_sz_bits = hll_size_for_rate(error_rate->get_constval().intval);
      } else {
        approx_bitmap_sz_bits = g_hll_precision_bits;
      }
      CountDistinctDescriptor approx_count_distinct_desc{CountDistinctImplType::Bitmap,
                                                         arg_range.getIntMin(),
                                                         0,
                                                         approx_bitmap_sz_bits,
                                                         true,
                                                         device_type,
                                                         sub_bitmap_count};
      CountDistinctDescriptor precise_count_distinct_desc{CountDistinctImplType::Bitmap,
                                                          arg_range.getIntMin(),
                                                          0,
                                                          bitmap_sz_bits,
                                                          false,
                                                          device_type,
                                                          sub_bitmap_count};
      use_precise_count_distinct = (approx_count_distinct_desc.bitmapPaddedSizeBytes() >=
                                    precise_count_distinct_desc.bitmapPaddedSizeBytes());
    }
    if (use_precise_count_distinct) {
      auto precise_count_distinct = makeExpr<Analyzer::AggExpr>(
          get_agg_type(kCOUNT, arg.get()), kCOUNT, arg, true, nullptr);
      target_exprs_owned.push_back(precise_count_distinct);
      ra_exe_unit.target_exprs[i] = precise_count_distinct.get();
    }
  }
  return ra_exe_unit;
}

inline bool can_use_bump_allocator(const RelAlgExecutionUnit& ra_exe_unit,
                                   const CompilationOptions& co,
                                   const ExecutionOptions& eo) {
  return g_enable_bump_allocator && (co.device_type == ExecutorDeviceType::GPU) &&
         !eo.output_columnar_hint && ra_exe_unit.sort_info.order_entries.empty();
}

void disable_lazy_fetch_if_necessary(CompilationOptions& co,
                                     RenderInfo* render_info,
                                     const RelAlgExecutionUnit& ra_exe_unit) {
  if (co.allow_lazy_fetch) {
    if (ra_exe_unit.union_all) {
      co.allow_lazy_fetch = false;
      return;
    }
    if (render_info && render_info->isInSitu()) {
      co.allow_lazy_fetch = false;
      return;
    }
    for (auto* expr : ra_exe_unit.target_exprs) {
      if (StringFunctionDetector::hasStringFunction(expr)) {
        co.allow_lazy_fetch = false;
        return;
      }
    }
    for (auto& expr : ra_exe_unit.groupby_exprs) {
      if (StringFunctionDetector::hasStringFunction(expr.get())) {
        co.allow_lazy_fetch = false;
        return;
      }
    }
  }
}

}  // namespace

ExecutionResult RelAlgExecutor::executeWorkUnit(
    const RelAlgExecutor::WorkUnit& work_unit,
    const std::vector<TargetMetaInfo>& targets_meta,
    const bool is_agg,
    const CompilationOptions& co_in,
    const ExecutionOptions& eo_in,
    RenderInfo* render_info,
    const int64_t queue_time_ms,
    const std::optional<size_t> previous_count) {
  INJECT_TIMER(executeWorkUnit);
  auto timer = DEBUG_TIMER(__func__);
  auto query_exec_time_begin = timer_start();

  const auto query_infos = get_table_infos(work_unit.exe_unit, executor_);
  check_none_encoded_string_cast_tuple_limit(query_infos, work_unit.exe_unit);

  auto co = co_in;
  auto eo = eo_in;
  if (g_enable_result_reduction_pipeline && co.allow_lazy_fetch &&
      work_unit.exe_unit.input_descs.size() == size_t(1) &&
      execution_unit_requires_materialized_temporary_result_columns(work_unit.exe_unit,
                                                                    temporary_tables_)) {
    co.allow_lazy_fetch = false;
  }
  ColumnCacheMap step_column_cache;
  ColumnCacheMap& column_cache =
      g_enable_result_reduction_pipeline ? column_cache_ : step_column_cache;
  ScopeGuard clearWindowContextIfNecessary = [&]() {
    if (is_window_execution_unit(work_unit.exe_unit)) {
      WindowProjectNodeContext::reset(executor_);
    }
  };
  if (is_window_execution_unit(work_unit.exe_unit)) {
    if (!g_enable_window_functions) {
      throw std::runtime_error("Window functions support is disabled");
    }
    if (co.device_type == ExecutorDeviceType::GPU) {
      if (!can_execute_window_unit_on_single_gpu(work_unit.exe_unit, executor_)) {
        executor_->fixupAvailableDevicesToProcessForCpuQuery();
        co.device_type = ExecutorDeviceType::CPU;
      }
    } else {
      co.device_type = ExecutorDeviceType::CPU;
    }
    co.allow_lazy_fetch = false;
    computeWindow(work_unit, co, eo, column_cache, queue_time_ms);
  }
  if (!eo.just_explain && eo.find_push_down_candidates) {
    // find potential candidates:
    VLOG(1) << "Try to find filter predicate push-down candidate.";
    auto selected_filters = selectFiltersToBePushedDown(work_unit, co, eo);
    if (!selected_filters.empty() || eo.just_calcite_explain) {
      VLOG(1) << "Found " << selected_filters.size()
              << " filter(s) to be pushed down. Re-create a query plan based on pushed "
                 "filter predicate(s).";
      return ExecutionResult(selected_filters, eo.find_push_down_candidates);
    }
    VLOG(1) << "Continue with the current query plan";
  }

  // check whether we force disabling lazy-fetch column
  disable_lazy_fetch_if_necessary(co, render_info, work_unit.exe_unit);

  const auto body = work_unit.body;
  CHECK(body);
  const auto table_infos = get_table_infos(work_unit.exe_unit, executor_);

  auto ra_exe_unit =
      decide_approx_count_distinct_implementation(work_unit.exe_unit,
                                                  table_infos,
                                                  executor_,
                                                  co.device_type,
                                                  eo.allow_local_distinct_planning,
                                                  target_exprs_owned_);

  // Register query hints after any execution-unit rewrites so join-input hints
  // participate in hash table construction.
  ra_exe_unit.query_hint = get_query_hint_for_work_unit(query_dag_.get(), body);

  const auto& query_hints = ra_exe_unit.query_hint;
  ScopeGuard reset_cuda_block_grid_sizes = [&,
                                            orig_block_size = executor_->blockSize(),
                                            orig_grid_size = executor_->gridSize()]() {
    if (executor_->getDataMgr()->getCudaMgr()) {
      if (query_hints.isHintRegistered(QueryHint::kCudaBlockSize)) {
        if (orig_block_size) {
          executor_->setBlockSize(orig_block_size);
        } else {
          executor_->resetBlockSize();
        }
      }
      if (query_hints.isHintRegistered(QueryHint::kCudaGridSize)) {
        if (orig_grid_size) {
          executor_->setGridSize(orig_grid_size);
        } else {
          executor_->resetGridSize();
        }
      }
    }
  };

  if (co.device_type == ExecutorDeviceType::GPU) {
    if (query_hints.isHintRegistered(QueryHint::kCudaGridSize)) {
      if (!executor_->getDataMgr()->getCudaMgr()) {
        VLOG(1) << "Skip CUDA grid size query hint: cannot detect CUDA device";
      } else {
        const auto num_sms = executor_->cudaMgr()->getMinNumMPsForAllDevices();
        const auto new_grid_size = static_cast<unsigned>(
            std::max(1.0, std::round(num_sms * query_hints.cuda_grid_size_multiplier)));
        const auto default_grid_size = executor_->gridSize();
        if (new_grid_size != default_grid_size) {
          VLOG(1) << "Change CUDA grid size: " << default_grid_size
                  << " (default_grid_size) -> " << new_grid_size << " (# SMs * "
                  << query_hints.cuda_grid_size_multiplier << ")";
          // todo (yoonmin): do we need to check a hard limit?
          executor_->setGridSize(new_grid_size);
        } else {
          VLOG(1) << "Skip CUDA grid size query hint: invalid grid size";
        }
      }
    }
    if (query_hints.isHintRegistered(QueryHint::kCudaBlockSize)) {
      if (!executor_->getDataMgr()->getCudaMgr()) {
        VLOG(1) << "Skip CUDA block size query hint: cannot detect CUDA device";
      } else {
        int cuda_block_size = query_hints.cuda_block_size;
        int warp_size = executor_->warpSize();
        if (cuda_block_size >= warp_size) {
          cuda_block_size = (cuda_block_size + warp_size - 1) / warp_size * warp_size;
          VLOG(1) << "Change CUDA block size w.r.t warp size (" << warp_size
                  << "): " << executor_->blockSize() << " -> " << cuda_block_size;
        } else {
          VLOG(1) << "Change CUDA block size: " << executor_->blockSize() << " -> "
                  << cuda_block_size;
        }
        executor_->setBlockSize(cuda_block_size);
      }
    }
  }

  auto max_groups_buffer_entry_guess = work_unit.max_groups_buffer_entry_guess;
  const bool use_exact_projection_output_bound =
      g_enable_result_reduction_pipeline && co.device_type == ExecutorDeviceType::GPU &&
      eo.allow_multifrag && !render_info && !eo.just_explain &&
      !eo.estimate_output_cardinality && is_projection(ra_exe_unit) &&
      should_use_exact_projection_output_bound(ra_exe_unit, eo);
  const auto fragment_projection_preflight_bypass_scan_limit =
      g_enable_result_reduction_pipeline && co.device_type == ExecutorDeviceType::GPU &&
              eo.allow_multifrag && !render_info && !eo.just_explain &&
              !eo.estimate_output_cardinality && is_projection(ra_exe_unit) &&
              !use_exact_projection_output_bound
          ? projection_fragment_output_bound_for_preflight_bypass(
                ra_exe_unit, table_infos, executor_)
          : std::nullopt;
  const bool force_kernel_per_fragment_projection =
      fragment_projection_preflight_bypass_scan_limit.has_value();
  if (is_window_execution_unit(ra_exe_unit)) {
    CHECK_EQ(table_infos.size(), size_t(1));
    CHECK_EQ(table_infos.front().info.fragments.size(), size_t(1));
    // Zero is the executor's CPU group-slot retry sentinel, not an empty input size.
    max_groups_buffer_entry_guess =
        std::max(table_infos.front().info.fragments.front().getNumTuples(), size_t(1));
    ra_exe_unit.scan_limit = max_groups_buffer_entry_guess;
  } else if (compute_output_buffer_size(ra_exe_unit) && !isRowidLookup(work_unit)) {
    if (previous_count && !exe_unit_has_quals(ra_exe_unit)) {
      ra_exe_unit.scan_limit = *previous_count;
    } else if (fragment_projection_preflight_bypass_scan_limit) {
      ra_exe_unit.scan_limit = *fragment_projection_preflight_bypass_scan_limit;
      ra_exe_unit.use_bump_allocator = false;
    } else {
      // TODO(adb): enable bump allocator path for render queries
      if (can_use_bump_allocator(ra_exe_unit, co, eo) && !render_info) {
        ra_exe_unit.scan_limit = 0;
        ra_exe_unit.use_bump_allocator = true;
      } else if (eo.executor_type == ::ExecutorType::Extern) {
        ra_exe_unit.scan_limit = 0;
      } else if (!eo.just_explain) {
        const auto filter_count_all = getFilteredCountAll(ra_exe_unit, true, co, eo);
        if (filter_count_all) {
          ra_exe_unit.scan_limit = std::max(*filter_count_all, size_t(1));
          if (use_exact_projection_output_bound) {
            ra_exe_unit.output_buffer_entry_count_hint =
                fragment_dispatch::exact_per_device_projection_output_bound(ra_exe_unit,
                                                                            table_infos);
          }
          VLOG(1) << "Set a new scan limit from filtered_count_all: "
                  << ra_exe_unit.scan_limit;
          auto const has_limit_value = ra_exe_unit.sort_info.limit.has_value();
          auto const top_k_sort_query =
              has_limit_value && !ra_exe_unit.sort_info.order_entries.empty();
          // top-k sort query needs to get a global result before sorting, so we cannot
          // apply LIMIT value at this point
          if (has_limit_value && !top_k_sort_query &&
              ra_exe_unit.scan_limit > ra_exe_unit.sort_info.limit.value()) {
            ra_exe_unit.scan_limit = ra_exe_unit.sort_info.limit.value();
            VLOG(1) << "Override scan limit to LIMIT value: " << ra_exe_unit.scan_limit;
          }
        }
      }
    }
  }

  // when output_columnar_hint is true here, it means either 1) columnar output
  // configuration is on or 2) a user hint is given but we have to disable it if some
  // requirements are not satisfied
  if (can_output_columnar(ra_exe_unit, render_info, body)) {
    if (!eo.output_columnar_hint && should_output_columnar(ra_exe_unit)) {
      VLOG(1) << "Using columnar layout for projection as output size of "
              << ra_exe_unit.scan_limit << " rows exceeds threshold of "
              << g_columnar_large_projections_threshold
              << " or some target uses FlatBuffer memory layout.";
      eo.output_columnar_hint = true;
    }
  } else {
    eo.output_columnar_hint = false;
  }

  ExecutionResult result{std::make_shared<ResultSet>(std::vector<TargetInfo>{},
                                                     co.device_type,
                                                     QueryMemoryDescriptor(),
                                                     nullptr,
                                                     executor_->blockSize(),
                                                     executor_->gridSize()),
                         {}};

  auto execute_and_handle_errors = [&](const auto max_groups_buffer_entry_guess_in,
                                       const bool has_cardinality_estimation,
                                       const bool has_ndv_estimation) -> ExecutionResult {
    // Note that the groups buffer entry guess may be modified during query execution.
    // Create a local copy so we can track those changes if we need to attempt a retry
    // due to OOM
    auto local_groups_buffer_entry_guess = max_groups_buffer_entry_guess_in;
    auto local_ra_exe_unit = ra_exe_unit;
    auto local_eo = eo;
    if (has_ndv_estimation) {
      // An exact projection allocation hint belongs to the preflight execution that
      // produced it. If that allocation still overflowed, allow the retry to use the
      // ordinary scan-limit/cardinality sizing instead of pinning it to the same hint.
      local_ra_exe_unit.output_buffer_entry_count_hint.reset();
    }
    if (g_enable_result_reduction_pipeline && !local_eo.just_explain &&
        co.device_type == ExecutorDeviceType::GPU && local_eo.allow_multifrag &&
        is_groupby_execution_unit(local_ra_exe_unit)) {
      const auto groupby_entry_floor = kernel_per_fragment_groupby_entry_guess(
          local_ra_exe_unit, table_infos, executor_);
      if (fragment_dispatch::should_prefer_kernel_per_fragment_groupby(
              local_ra_exe_unit,
              table_infos,
              local_groups_buffer_entry_guess,
              executor_)) {
        local_groups_buffer_entry_guess = groupby_entry_floor;
        local_ra_exe_unit.use_bump_allocator = false;
        local_eo.allow_multifrag = false;
      } else if (should_raise_gpu_groupby_entry_guess(local_ra_exe_unit,
                                                      table_infos,
                                                      local_groups_buffer_entry_guess,
                                                      groupby_entry_floor,
                                                      executor_)) {
        local_groups_buffer_entry_guess = groupby_entry_floor;
        local_ra_exe_unit.use_bump_allocator = false;
      }
    }
    if (g_enable_result_reduction_pipeline && !local_eo.just_explain &&
        !local_eo.estimate_output_cardinality &&
        co.device_type == ExecutorDeviceType::GPU && local_eo.allow_multifrag &&
        is_projection(local_ra_exe_unit)) {
      const auto fragment_output_upper_bound =
          projection_fragment_output_upper_bound(local_ra_exe_unit, table_infos);
      if (fragment_output_upper_bound &&
          (force_kernel_per_fragment_projection ||
           should_prefer_kernel_per_fragment_projection(
               local_ra_exe_unit.scan_limit,
               executor_->getAvailableDevicesToProcessQuery().size(),
               *fragment_output_upper_bound))) {
        if (!force_kernel_per_fragment_projection) {
          local_ra_exe_unit.scan_limit = *fragment_output_upper_bound;
        }
        local_ra_exe_unit.use_bump_allocator = false;
        local_eo.allow_multifrag = false;
      }
    }
    try {
      return {
          executor_->executeWorkUnit(
              local_groups_buffer_entry_guess,
              is_agg,
              table_infos,
              local_ra_exe_unit,
              co,
              local_eo,
              render_info,
              has_cardinality_estimation,
              column_cache,
              g_enable_result_reduction_pipeline ? &result_set_column_cache_ : nullptr),
          targets_meta};
    } catch (const QueryExecutionError& e) {
      if (!has_ndv_estimation && e.getErrorCode() < 0) {
        throw CardinalityEstimationRequired(/*range=*/0);
      } else if (e.hasErrorCode(ErrorCode::PROBING_LENGTH_EXCEEDED)) {
        constexpr auto err = ErrorCode::PROBING_LENGTH_EXCEEDED;
        LOG(INFO) << err << ": " << to_description(err);
        throw QueryMustRunOnCpu(to_string(err));
      }
      const bool retry_on_gpu = g_enable_gpu_oom_retry_policy &&
                                co.device_type == ExecutorDeviceType::GPU &&
                                e.hasErrorCode(ErrorCode::OUT_OF_GPU_MEM);
      if (!retry_on_gpu || !e.wasMultifragKernelLaunch()) {
        handlePersistentError(e.getErrorCode());
        if (retry_on_gpu && g_allow_query_step_cpu_retry) {
          // The persistent handler has already checked whole-query CPU permission.
          throw QueryMustRunOnCpu(e.what());
        }
      }
      return handleOutOfMemoryRetry(
          {local_ra_exe_unit, work_unit.body, local_groups_buffer_entry_guess},
          column_cache,
          targets_meta,
          is_agg,
          co,
          local_eo,
          render_info,
          e,
          queue_time_ms);
    }
  };

  auto use_resultset_cache =
      canUseResultsetCache(eo) && !has_context_dependent_decimal_output(body);
  for (const auto& table_info : table_infos) {
    const auto db_id = table_info.table_key.db_id;
    if (db_id > 0) {
      const auto td = Catalog_Namespace::get_metadata_for_table(table_info.table_key);
      if (td && (td->isTemporaryTable() || td->isView)) {
        use_resultset_cache = false;
        if (eo.keep_result) {
          VLOG(1) << "Query hint \'keep_result\' is ignored since a query has either "
                     "temporary table or view";
        }
      }
    }
  }
  std::optional<CardinalityCacheKey> cache_key;
  if (g_use_estimator_result_cache) {
    cache_key.emplace(
        ra_exe_unit,
        g_enable_result_reduction_pipeline
            ? estimator_cache_context(co, executor_, eo.outer_fragment_indices)
            : outer_fragment_cache_context(eo.outer_fragment_indices),
        &temporary_table_source_info_);
  }
  const auto cached_estimate = [&] {
    return cache_key ? executor_->getCachedCardinality(*cache_key)
                     : Executor::CachedCardinality{};
  };
  try {
    auto cached_cardinality = cached_estimate();
    auto card = cached_cardinality.second;
    if (cached_cardinality.first && card >= 0) {
      VLOG(1) << "Use cached cardinality for max_groups_buffer_entry_guess: " << card;
      result = execute_and_handle_errors(card,
                                         /*has_cardinality_estimation=*/true,
                                         /*has_ndv_estimation=*/false);
    } else {
      auto non_amplifying_join_guess =
          g_enable_result_reduction_pipeline && co.device_type == ExecutorDeviceType::GPU
              ? fragment_dispatch::non_amplifying_join_groupby_initial_guess(ra_exe_unit,
                                                                             table_infos)
              : std::nullopt;
      if (non_amplifying_join_guess &&
          *non_amplifying_join_guess >
              clamp_group_entries_to_gpu_slab(
                  ra_exe_unit, executor_, *non_amplifying_join_guess)) {
        non_amplifying_join_guess.reset();
      }
      const auto initial_groups_buffer_entry_guess =
          non_amplifying_join_guess.value_or(max_groups_buffer_entry_guess);
      result = execute_and_handle_errors(
          initial_groups_buffer_entry_guess,
          non_amplifying_join_guess.has_value() ||
              groups_approx_upper_bound(table_infos).first <= g_big_group_threshold,
          /*has_ndv_estimation=*/false);
    }
  } catch (const CardinalityEstimationRequired& e) {
    // check the cardinality cache
    auto cached_cardinality = cached_estimate();
    auto card = cached_cardinality.second;
    if (cached_cardinality.first && card >= 0) {
      VLOG(1) << "CardinalityEstimationRequired, Use cached cardinality for "
                 "max_groups_buffer_entry_guess: "
              << card;
      result = execute_and_handle_errors(card, true, /*has_ndv_estimation=*/true);
    } else {
      auto ndv_groups_estimator_multiplier = g_ndv_groups_estimator_multiplier;
      if (query_hints.isHintRegistered(QueryHint::kNDVGroupsEstimatorMultiplier)) {
        ndv_groups_estimator_multiplier = query_hints.ndv_groups_estimator_multiplier;
        VLOG(1) << "Modify NDV groups estimator multiplier: "
                << g_ndv_groups_estimator_multiplier << " -> "
                << ndv_groups_estimator_multiplier;
      }
      size_t ndv_groups_estimation{0};
      std::optional<size_t> unique_temp_group_bound =
          g_enable_result_reduction_pipeline
              ? fragment_dispatch::unique_temp_join_group_cardinality_upper_bound(
                    ra_exe_unit, table_infos)
              : std::nullopt;
      const auto speculative_group_bound =
          unique_temp_group_bound
              ? fragment_dispatch::slab_limited_speculative_groupby_entry_guess(
                    ra_exe_unit, executor_, *unique_temp_group_bound)
              : std::nullopt;
      const bool use_unique_temp_group_bound =
          unique_temp_group_bound && !speculative_group_bound;
      bool speculative_group_bound_succeeded{false};
      if (co.device_type == ExecutorDeviceType::GPU && speculative_group_bound &&
          !(eo.just_validate || eo.just_explain)) {
        try {
          result = execute_and_handle_errors(*speculative_group_bound,
                                             /*has_cardinality_estimation=*/true,
                                             /*has_ndv_estimation=*/false);
          speculative_group_bound_succeeded = true;
          if (cache_key) {
            executor_->addToCardinalityCache(*cache_key, *speculative_group_bound);
          }
        } catch (const CardinalityEstimationRequired&) {
          // The largest slab-safe table was insufficient. Preserve the existing HLL
          // sizing and retry path rather than treating the speculative miss as fatal.
        }
      }
      if (!speculative_group_bound_succeeded) {
        if (!use_unique_temp_group_bound) {
          ndv_groups_estimation = getNDVEstimation(work_unit, e.range(), is_agg, co, eo);
        }
        const auto estimated_groups_buffer_entry_guess =
            use_unique_temp_group_bound
                ? *unique_temp_group_bound
                : (ndv_groups_estimation > 0
                       ? static_cast<size_t>(static_cast<double>(ndv_groups_estimation) *
                                             ndv_groups_estimator_multiplier)
                       : std::min(groups_approx_upper_bound(table_infos).first,
                                  g_estimator_failure_max_groupby_size));
        CHECK_GT(estimated_groups_buffer_entry_guess, size_t(0));
        VLOG(1) << "CardinalityEstimationRequired, Use ndv_estimation: "
                << ndv_groups_estimation
                << ", cardinality for estimated_groups_buffer_entry_guess: "
                << estimated_groups_buffer_entry_guess;
        result = execute_and_handle_errors(
            estimated_groups_buffer_entry_guess, true, /*has_ndv_estimation=*/true);
        if (cache_key && !(eo.just_validate || eo.just_explain)) {
          executor_->addToCardinalityCache(*cache_key,
                                           estimated_groups_buffer_entry_guess);
        }
      }
    }
  }

  result.setQueueTime(queue_time_ms);
  if (render_info) {
    build_render_targets(*render_info, work_unit.exe_unit.target_exprs, targets_meta);
    if (render_info->isInSitu()) {
      // return an empty result (with the same queue time, and zero render time)
      return {std::make_shared<ResultSet>(
                  queue_time_ms,
                  0,
                  executor_->row_set_mem_owner_
                      ? executor_->row_set_mem_owner_->cloneStrDictDataOnly()
                      : nullptr),
              {}};
    }
  }

  for (auto& target_info : result.getTargetsMeta()) {
    if (target_info.get_type_info().is_string() &&
        !target_info.get_type_info().is_dict_encoded_string()) {
      // currently, we do not support resultset caching if non-encoded string is projected
      use_resultset_cache = false;
      if (eo.keep_result) {
        VLOG(1) << "Query hint \'keep_result\' is ignored since a query has non-encoded "
                   "string column projection";
      }
    }
  }

  const auto res = result.getDataPtr();
  if (use_resultset_cache && has_valid_query_plan_dag(body)) {
    auto query_exec_time = timer_stop(query_exec_time_begin);
    res->setExecTime(query_exec_time);
    res->setQueryPlanHash(ra_exe_unit.query_plan_dag_hash);
    res->setTargetMetaInfo(body->getOutputMetainfo());
    auto input_table_keys = ScanNodeTableKeyCollector::getScanNodeTableKey(body);
    res->setInputTableKeys(std::move(input_table_keys));
    auto allow_auto_caching_resultset =
        res && res->hasValidBuffer() && g_allow_auto_resultset_caching &&
        res->getBufferSizeBytes(co.device_type) <= g_auto_resultset_caching_threshold;
    if (eo.keep_result || allow_auto_caching_resultset) {
      if (allow_auto_caching_resultset) {
        VLOG(1) << "Automatically keep query resultset to recycler (node_id: "
                << body->getId() << ")";
      } else {
        VLOG(1) << "Keep table query resultset to recycler (node_id: " << body->getId()
                << ")";
      }
      res->setUseSpeculativeTopNSort(
          use_speculative_top_n(ra_exe_unit, res->getQueryMemDesc()));
      executor_->getResultSetRecyclerHolder().putQueryResultSetToCache(
          ra_exe_unit.query_plan_dag_hash,
          res->getInputTableKeys(),
          res,
          res->getBufferSizeBytes(co.device_type),
          target_exprs_owned_);
    }
  } else {
    if (eo.keep_result) {
      if (hasStepForUnion()) {
        VLOG(1) << "Query hint \'keep_result\' is ignored since a query has union-(all) "
                   "operator";
      } else if (render_info && render_info->isInSitu()) {
        VLOG(1) << "Query hint \'keep_result\' is ignored since a query is classified as "
                   "a in-situ rendering query";
      } else if (is_validate_or_explain_query(eo)) {
        VLOG(1) << "Query hint \'keep_result\' is ignored since a query is either "
                   "validate or explain query";
      } else {
        VLOG(1) << "Query hint \'keep_result\' is ignored";
      }
    }
  }

  return result;
}

bool RelAlgExecutor::hasDeletedRowInQuery(
    std::vector<InputTableInfo> const& input_tables_info) const {
  return std::any_of(
      input_tables_info.begin(), input_tables_info.end(), [](InputTableInfo const& info) {
        auto const& table_key = info.table_key;
        if (table_key.db_id > 0) {
          auto catalog =
              Catalog_Namespace::SysCatalog::instance().getCatalog(table_key.db_id);
          CHECK(catalog);
          auto td = catalog->getMetadataForTable(table_key.table_id);
          CHECK(td);
          if (catalog->getDeletedColumnIfRowsDeleted(td)) {
            return true;
          }
        }
        return false;
      });
}

// An exact count sizes a projection; an estimate can instead be retried. Admit only
// filters whose complete input is versioned and whose literals stringify losslessly.
std::optional<CardinalityCacheKey> make_filtered_count_cache_key(
    const RelAlgExecutionUnit& unit,
    const RelAlgExecutionUnit& count_unit,
    const std::vector<InputTableInfo>& input_tables_info,
    const CompilationOptions& co,
    const Executor* executor,
    const std::vector<size_t>& outer_fragment_indices) {
  if (g_multi_instance || !is_projection(unit) || unit.union_all ||
      unit.input_descs.size() != size_t(1) || !unit.join_quals.empty() ||
      (unit.simple_quals.empty() && unit.quals.empty())) {
    return std::nullopt;
  }
  const auto& input = unit.input_descs.front();
  const auto table = input.getTableKey();
  if (input.getSourceType() != InputSourceType::TABLE || table.table_id <= 0 ||
      table.db_id <= 0 || input_tables_info.size() != 1 ||
      input_tables_info.front().table_key != table) {
    return std::nullopt;
  }
  const auto is_scan_column = [&](const Analyzer::Expr* expr) {
    const auto col = dynamic_cast<const Analyzer::ColumnVar*>(expr);
    return col && col->getTableKey() == table && col->get_rte_idx() == 0;
  };
  const auto is_repeatable_filter = [&](const auto& qual) {
    const auto cmp = dynamic_cast<const Analyzer::BinOper*>(qual.get());
    if (!cmp || !IS_COMPARISON(cmp->get_optype()) || cmp->get_qualifier() != kONE) {
      return false;
    }
    const auto lhs = cmp->get_left_operand();
    const auto rhs = cmp->get_right_operand();
    return is_scan_column(lhs) && lhs->get_type_info().is_integer() &&
           dynamic_cast<const Analyzer::Constant*>(rhs) &&
           rhs->get_type_info().is_integer();
  };
  if (!std::all_of(unit.target_exprs.begin(), unit.target_exprs.end(), is_scan_column) ||
      !std::all_of(
          unit.simple_quals.begin(), unit.simple_quals.end(), is_repeatable_filter) ||
      !std::all_of(unit.quals.begin(), unit.quals.end(), is_repeatable_filter)) {
    return std::nullopt;
  }
  const auto cat = Catalog_Namespace::SysCatalog::instance().getCatalog(table.db_id);
  const auto td = cat ? cat->getMetadataForTable(table.table_id, false) : nullptr;
  // Administrative epoch resets invalidate the logical table, not a direct shard scan.
  if (!td || td->shard >= 0 || td->isView || td->isTemporaryTable() ||
      td->isForeignTable() || td->is_system_table) {
    return std::nullopt;
  }
  std::ostringstream context;
  context << estimator_cache_context(co, executor, outer_fragment_indices);
  const auto shards = cat->getPhysicalTableIds(table.table_id);
  if (shards.empty()) {
    return std::nullopt;
  }
  try {
    for (const auto shard : shards) {
      context << "|epoch:" << table.db_id << ':' << shard << ':'
              << cat->getDataMgr().getTableEpoch(table.db_id, shard);
    }
  } catch (const std::runtime_error& e) {
    VLOG(1) << "Skip filtered count cache: cannot determine table epoch: " << e.what();
    return std::nullopt;
  }
  // An append can checkpoint after this query captured its fragments. Keep the
  // ordered extent actually counted; runs of consecutive full fragments are common.
  const auto& fragments = input_tables_info.front().info.fragments;
  for (size_t begin = 0; begin < fragments.size();) {
    const auto& first = fragments[begin];
    const auto rows = first.getPhysicalNumTuples();
    auto end = begin + 1;
    while (end < fragments.size() &&
           fragments[end].physicalTableId == first.physicalTableId &&
           fragments[end].getPhysicalNumTuples() == rows &&
           fragments[end].fragmentId == int64_t{fragments[end - 1].fragmentId} + 1) {
      ++end;
    }
    context << "|extent:" << first.physicalTableId << ':' << first.fragmentId << ':'
            << rows << ':' << (end - begin);
    begin = end;
  }
  return CardinalityCacheKey{count_unit, context.str()};
}

namespace {
std::string get_table_name_from_table_key(shared::TableKey const& table_key) {
  std::string table_name{""};
  if (table_key.db_id > 0) {
    auto catalog = Catalog_Namespace::SysCatalog::instance().getCatalog(table_key.db_id);
    CHECK(catalog);
    auto td = catalog->getMetadataForTable(table_key.table_id);
    CHECK(td);
    table_name = td->tableName;
  }
  return table_name;
}

}  // namespace

std::optional<size_t> RelAlgExecutor::getFilteredCountAll(
    const RelAlgExecutionUnit& ra_exe_unit,
    const bool is_agg,
    const CompilationOptions& co,
    const ExecutionOptions& eo) {
  auto const input_tables_info = get_table_infos(ra_exe_unit, executor_);
  // A single unfiltered scan fits its input bound. A product need not fit its
  // largest input, even when filtered-count caching is disabled.
  if (is_projection(ra_exe_unit) && ra_exe_unit.input_descs.size() == size_t(1) &&
      input_tables_info.size() == size_t(1) && ra_exe_unit.simple_quals.empty() &&
      ra_exe_unit.quals.empty() && ra_exe_unit.join_quals.empty() &&
      !hasDeletedRowInQuery(input_tables_info)) {
    const auto& input = input_tables_info.front();
    const auto num_rows = std::max(input.info.getNumTuplesUpperBound(), size_t(1));
    VLOG(1) << "Short-circuiting filtered count query for the projection query "
               "containing input table "
            << get_table_name_from_table_key(input.table_key)
            << ": return its table cardinality " << num_rows << " instead";
    return num_rows;
  }
  const auto count =
      makeExpr<Analyzer::AggExpr>(SQLTypeInfo(g_bigint_count ? kBIGINT : kINT, false),
                                  kCOUNT,
                                  nullptr,
                                  false,
                                  nullptr);
  const auto count_all_exe_unit = ra_exe_unit.createCountAllExecutionUnit(count.get());
  std::optional<CardinalityCacheKey> filtered_count_cache_key;
  if (g_enable_filtered_count_cache && !(eo.just_validate || eo.just_explain)) {
    filtered_count_cache_key = make_filtered_count_cache_key(ra_exe_unit,
                                                             count_all_exe_unit,
                                                             input_tables_info,
                                                             co,
                                                             executor_,
                                                             eo.outer_fragment_indices);
  }
  if (filtered_count_cache_key) {
    const auto cached_filtered_count =
        executor_->getCachedFilteredCount(*filtered_count_cache_key);
    if (cached_filtered_count.first) {
      VLOG(1) << "Use cached projection pre-flight count: "
              << cached_filtered_count.second.count;
      ra_exe_unit.per_device_cardinality =
          cached_filtered_count.second.per_device_cardinality;
      if (co.device_type == ExecutorDeviceType::GPU &&
          !fragment_dispatch::exact_per_device_projection_output_bound(
              ra_exe_unit, input_tables_info)) {
        ra_exe_unit.per_device_cardinality.clear();
      }
      return std::max(cached_filtered_count.second.count, size_t(1));
    }
  }
  size_t one{1};
  ResultSetPtr count_all_result;
  try {
    VLOG(1) << "Try to execute pre-flight counts query";
    ColumnCacheMap column_cache;
    ExecutionOptions copied_eo = eo;
    copied_eo.estimate_output_cardinality = true;
    count_all_result = executor_->executeWorkUnit(one,
                                                  is_agg,
                                                  input_tables_info,
                                                  count_all_exe_unit,
                                                  co,
                                                  copied_eo,
                                                  nullptr,
                                                  false,
                                                  column_cache);
    ra_exe_unit.per_device_cardinality = count_all_exe_unit.per_device_cardinality;
  } catch (const foreign_storage::ForeignStorageException& error) {
    throw;
  } catch (const QueryMustRunOnCpu&) {
    // force a retry of the top level query on CPU
    throw;
  } catch (const std::exception& e) {
    LOG(WARNING) << "Failed to run pre-flight filtered count with error " << e.what();
    return std::nullopt;
  }
  const auto count_row = count_all_result->getNextRow(false, false);
  CHECK_EQ(size_t(1), count_row.size());
  const auto& count_tv = count_row.front();
  const auto count_scalar_tv = boost::get<ScalarTargetValue>(&count_tv);
  CHECK(count_scalar_tv);
  const auto count_ptr = boost::get<int64_t>(count_scalar_tv);
  CHECK(count_ptr);
  CHECK_GE(*count_ptr, 0);
  auto count_upper_bound = static_cast<size_t>(*count_ptr);
  count_upper_bound = std::max(count_upper_bound, size_t(1));
  if (filtered_count_cache_key) {
    executor_->addToFilteredCountCache(
        *filtered_count_cache_key,
        Executor::FilteredCountCacheValue{count_upper_bound,
                                          count_all_exe_unit.per_device_cardinality});
  }
  return count_upper_bound;
}

bool RelAlgExecutor::isRowidLookup(const WorkUnit& work_unit) {
  const auto& ra_exe_unit = work_unit.exe_unit;
  if (ra_exe_unit.input_descs.size() != 1) {
    return false;
  }
  const auto& table_desc = ra_exe_unit.input_descs.front();
  if (table_desc.getSourceType() != InputSourceType::TABLE) {
    return false;
  }
  const auto& table_key = table_desc.getTableKey();
  for (const auto& simple_qual : ra_exe_unit.simple_quals) {
    const auto comp_expr =
        std::dynamic_pointer_cast<const Analyzer::BinOper>(simple_qual);
    if (!comp_expr || comp_expr->get_optype() != kEQ) {
      return false;
    }
    const auto lhs = comp_expr->get_left_operand();
    const auto lhs_col = dynamic_cast<const Analyzer::ColumnVar*>(lhs);
    if (!lhs_col || !lhs_col->getTableKey().table_id || lhs_col->get_rte_idx()) {
      return false;
    }
    const auto rhs = comp_expr->get_right_operand();
    const auto rhs_const = dynamic_cast<const Analyzer::Constant*>(rhs);
    if (!rhs_const) {
      return false;
    }
    const auto cd = get_column_descriptor(
        {table_key.db_id, table_key.table_id, lhs_col->getColumnKey().column_id});
    if (cd->isVirtualCol) {
      CHECK_EQ("rowid", cd->columnName);
      return true;
    }
  }
  return false;
}

ExecutionResult RelAlgExecutor::handleOutOfMemoryRetry(
    const RelAlgExecutor::WorkUnit& work_unit,
    ColumnCacheMap& column_cache,
    const std::vector<TargetMetaInfo>& targets_meta,
    const bool is_agg,
    const CompilationOptions& co,
    const ExecutionOptions& eo,
    RenderInfo* render_info,
    const QueryExecutionError& e,
    const int64_t queue_time_ms) {
  auto ra_exe_unit_in = work_unit.exe_unit;
  // The CPU fallback and legacy fragment attempt never use the GPU bump allocator.
  // An eligible enhanced GPU attempt can enable it on its own copy below.
  ra_exe_unit_in.use_bump_allocator = false;
  const bool enhanced =
      g_enable_gpu_oom_retry_policy && co.device_type == ExecutorDeviceType::GPU;

  auto result = ExecutionResult{std::make_shared<ResultSet>(std::vector<TargetInfo>{},
                                                            co.device_type,
                                                            QueryMemoryDescriptor(),
                                                            nullptr,
                                                            executor_->blockSize(),
                                                            executor_->gridSize()),
                                {}};

  const auto table_infos = get_table_infos(ra_exe_unit_in, executor_);
  auto max_groups_buffer_entry_guess = work_unit.max_groups_buffer_entry_guess;
  auto eo_no_multifrag = eo;
  eo_no_multifrag.setNoExplainExecutionOptions(true);
  eo_no_multifrag.allow_multifrag = false;
  eo_no_multifrag.find_push_down_candidates = false;
  const bool can_use_projection_bump_allocator_retry =
      enhanced && g_enable_bump_allocator && eo.executor_type != ::ExecutorType::Extern &&
      !render_info && ra_exe_unit_in.sort_info.order_entries.empty() &&
      compute_output_buffer_size(ra_exe_unit_in);
  if (e.wasMultifragKernelLaunch()) {
    bool reduced_group_guess = false;
    if (enhanced) {
      LOG(WARNING) << "Releasing transient GPU query buffers before "
                      "kernel-per-fragment OOM retry.";
      eo_no_multifrag.max_gpu_kernel_concurrency = 1;
      result_set_column_cache_.clear();
#ifdef HAVE_CUDA
      executor_->clearCudaAllocator();
      executor_->initializeCudaAllocator();
#endif
      // Only the outer input is restricted to a fragment. Do not lower a join
      // guess using the product of the per-table fragment sizes.
      if (is_groupby_execution_unit(ra_exe_unit_in) &&
          (ra_exe_unit_in.input_descs.size() == size_t(1) ||
           outer_only_join_groupby_fragment_upper_bound(
               ra_exe_unit_in, table_infos, executor_))) {
        const auto fragment_groups_buffer_entry_guess =
            kernel_per_fragment_groupby_entry_guess(
                ra_exe_unit_in, table_infos, executor_);
        if (fragment_groups_buffer_entry_guess < max_groups_buffer_entry_guess) {
          LOG(WARNING) << "Lowering max groups buffer entry guess from "
                       << max_groups_buffer_entry_guess << " to "
                       << fragment_groups_buffer_entry_guess
                       << " for kernel-per-fragment GPU retry.";
          max_groups_buffer_entry_guess = fragment_groups_buffer_entry_guess;
          reduced_group_guess = true;
        } else if (temporary_result_groupby_entry_floor(
                       ra_exe_unit_in, table_infos, executor_) &&
                   fragment_groups_buffer_entry_guess > max_groups_buffer_entry_guess) {
          LOG(WARNING) << "Raising max groups buffer entry guess from "
                       << max_groups_buffer_entry_guess << " to "
                       << fragment_groups_buffer_entry_guess
                       << " for temporary-result kernel-per-fragment GPU retry.";
          max_groups_buffer_entry_guess = fragment_groups_buffer_entry_guess;
        }
      }
    }
    constexpr size_t max_kernel_per_fragment_gpu_retry_shrinks = 8;
    size_t kernel_per_fragment_gpu_retry_shrinks = 0;
    while (true) {
      try {
        // Attempt to retry using the kernel per fragment path. The smaller input size
        // required may allow the entire kernel to execute in GPU memory.
        LOG(WARNING) << "Multifrag query ran out of memory, retrying with multifragment "
                        "kernels disabled.";
        auto ra_exe_unit = decide_approx_count_distinct_implementation(
            ra_exe_unit_in,
            table_infos,
            executor_,
            co.device_type,
            eo_no_multifrag.allow_local_distinct_planning,
            target_exprs_owned_);
        if (can_use_projection_bump_allocator_retry) {
          LOG(WARNING) << "Using GPU projection bump allocator for kernel-per-fragment "
                          "OOM retry.";
          ra_exe_unit.scan_limit = 0;
          ra_exe_unit.use_bump_allocator = true;
          eo_no_multifrag.output_columnar_hint = false;
        }
        result = {executor_->executeWorkUnit(max_groups_buffer_entry_guess,
                                             is_agg,
                                             table_infos,
                                             ra_exe_unit,
                                             co,
                                             eo_no_multifrag,
                                             nullptr,
                                             true,
                                             column_cache),
                  targets_meta};
        result.setQueueTime(queue_time_ms);
        if (enhanced) {
          return result;
        }
        // The established retry path completes on CPU even after the fragment attempt.
      } catch (const QueryExecutionError& new_e) {
        if (enhanced &&
            (new_e.hasErrorCode(ErrorCode::OUT_OF_GPU_MEM) ||
             new_e.hasErrorCode(ErrorCode::OUT_OF_CPU_MEM)) &&
            is_groupby_execution_unit(ra_exe_unit_in) &&
            kernel_per_fragment_gpu_retry_shrinks <
                max_kernel_per_fragment_gpu_retry_shrinks &&
            max_groups_buffer_entry_guess > size_t(1)) {
          const auto next_groups_buffer_entry_guess =
              std::max(max_groups_buffer_entry_guess / 2, size_t(1));
          if (next_groups_buffer_entry_guess < max_groups_buffer_entry_guess) {
            LOG(WARNING) << "Kernel-per-fragment GPU retry exhausted memory; lowering "
                            "max groups buffer entry guess from "
                         << max_groups_buffer_entry_guess << " to "
                         << next_groups_buffer_entry_guess << " and retrying on GPU.";
            max_groups_buffer_entry_guess = next_groups_buffer_entry_guess;
            reduced_group_guess = true;
            ++kernel_per_fragment_gpu_retry_shrinks;
            result_set_column_cache_.clear();
#ifdef HAVE_CUDA
            executor_->clearCudaAllocator();
            executor_->initializeCudaAllocator();
#endif
            continue;
          }
        }
        // A speculative smaller table may run out of slots. Do not lose the
        // original memory fallback because our own GPU retry reduced the guess.
        const auto failure =
            gpu_oom_retry::fragment_failure(e.getErrorCode(),
                                            new_e.getErrorCode(),
                                            reduced_group_guess,
                                            enhanced,
                                            g_allow_cpu_retry,
                                            g_allow_query_step_cpu_retry);
        if (failure.restart_step_on_cpu) {
          throw QueryMustRunOnCpu(failure.error == new_e.getErrorCode() ? new_e.what()
                                                                        : e.what());
        }
        handlePersistentError(failure.error);
        if (enhanced) {
          max_groups_buffer_entry_guess = work_unit.max_groups_buffer_entry_guess;
        }
        LOG(WARNING) << "Kernel per fragment query ran out of memory, retrying on CPU: "
                     << new_e.what();
      }
      break;
    }
  }

  if (render_info) {
    render_info->forceNonInSitu();
  }

  const auto co_cpu = CompilationOptions::makeCpuOnly(co);
  if (e.getErrorCode() < 0) {
    // Only reset the group buffer entry guess if we ran out of slots, which
    // suggests a highly pathological input which prevented a good estimation of distinct
    // tuple count. For projection queries, this will force a per-fragment scan limit,
    // which is compatible with the CPU path
    VLOG(1) << "Resetting max groups buffer entry guess.";
    max_groups_buffer_entry_guess = 0;
  }

  int iteration_ctr = -1;
  while (true) {
    iteration_ctr++;
    auto ra_exe_unit =
        decide_approx_count_distinct_implementation(ra_exe_unit_in,
                                                    table_infos,
                                                    executor_,
                                                    co_cpu.device_type,
                                                    eo.allow_local_distinct_planning,
                                                    target_exprs_owned_);
    try {
      result = {executor_->executeWorkUnit(max_groups_buffer_entry_guess,
                                           is_agg,
                                           table_infos,
                                           ra_exe_unit,
                                           co_cpu,
                                           eo_no_multifrag,
                                           nullptr,
                                           true,
                                           column_cache),
                targets_meta};
    } catch (const QueryExecutionError& new_e) {
      // Ran out of slots
      if (new_e.getErrorCode() < 0) {
        // Even the conservative guess failed; it should only happen when we group
        // by a huge cardinality array. Maybe we should throw an exception instead?
        // Such a heavy query is entirely capable of exhausting all the host memory.
        CHECK(max_groups_buffer_entry_guess);
        // Only allow two iterations of increasingly large entry guesses up to a maximum
        // of 512MB per column per kernel
        if (g_enable_watchdog || iteration_ctr > 1) {
          throw std::runtime_error("Query ran out of output slots in the result");
        }
        max_groups_buffer_entry_guess *= 2;
        LOG(WARNING) << "Query ran out of slots in the output buffer, retrying with max "
                        "groups buffer entry "
                        "guess equal to "
                     << max_groups_buffer_entry_guess;
      } else {
        handlePersistentError(new_e.getErrorCode());
      }
      continue;
    }
    result.setQueueTime(queue_time_ms);
    return result;
  }
  return result;
}

void RelAlgExecutor::handlePersistentError(const int32_t error_code) {
  LOG(ERROR) << "Query execution failed with error "
             << getErrorMessageFromCode(error_code);
  if (error_code == int32_t(ErrorCode::OUT_OF_GPU_MEM)) {
    // We ran out of GPU memory, this doesn't count as an error if the query is
    // allowed to continue on CPU because retry on CPU is explicitly allowed through
    // --allow-cpu-retry.
    LOG(INFO) << "Query ran out of GPU memory, attempting punt to CPU";
    if (!g_allow_cpu_retry) {
      throw std::runtime_error(
          "Query ran out of GPU memory, unable to automatically retry on CPU");
    }
    return;
  }
  throw std::runtime_error(getErrorMessageFromCode(error_code));
}

namespace {
struct ErrorInfo {
  const char* code{nullptr};
  const char* description{nullptr};
};
ErrorInfo getErrorDescription(const int32_t error_code) {
  if (0 < error_code && error_code < int32_t(ErrorCode::N_)) {
    auto const ec = static_cast<ErrorCode>(error_code);
    return {to_string(ec), to_description(ec)};
  }
  return {nullptr, nullptr};
}
}  // namespace

std::string RelAlgExecutor::getErrorMessageFromCode(const int32_t error_code) {
  if (error_code < 0) {
    return "Ran out of slots in the query output buffer";
  }
  const auto errorInfo = getErrorDescription(error_code);

  if (errorInfo.code) {
    return errorInfo.code + ": "s + errorInfo.description;
  } else {
    return "Other error: code "s + std::to_string(error_code);
  }
}

void RelAlgExecutor::executePostExecutionCallback() {
  if (post_execution_callback_) {
    VLOG(1) << "Running post execution callback.";
    (*post_execution_callback_)();
  }
}

RelAlgExecutor::WorkUnit RelAlgExecutor::createWorkUnit(const RelAlgNode* node,
                                                        const SortInfo& sort_info,
                                                        const ExecutionOptions& eo) {
  const auto compound = dynamic_cast<const RelCompound*>(node);
  if (compound) {
    return createCompoundWorkUnit(compound, sort_info, eo);
  }
  const auto project = dynamic_cast<const RelProject*>(node);
  if (project) {
    return createProjectWorkUnit(project, sort_info, eo);
  }
  const auto aggregate = dynamic_cast<const RelAggregate*>(node);
  if (aggregate) {
    return createAggregateWorkUnit(aggregate, sort_info, eo.just_explain);
  }
  const auto filter = dynamic_cast<const RelFilter*>(node);
  if (filter) {
    return createFilterWorkUnit(filter, sort_info, eo.just_explain);
  }
  LOG(FATAL) << "Unhandled node type: "
             << node->toString(RelRexToStringConfig::defaults());
  return {};
}

namespace {

JoinType get_join_type(const RelAlgNode* ra) {
  auto sink = get_data_sink(ra);
  if (auto join = dynamic_cast<const RelJoin*>(sink)) {
    return join->getJoinType();
  }
  if (dynamic_cast<const RelLeftDeepInnerJoin*>(sink)) {
    return JoinType::INNER;
  }

  return JoinType::INVALID;
}

std::unique_ptr<const RexOperator> get_bitwise_equals(const RexScalar* scalar) {
  const auto condition = dynamic_cast<const RexOperator*>(scalar);
  if (!condition || condition->getOperator() != kOR || condition->size() != 2) {
    return nullptr;
  }
  const auto equi_join_condition =
      dynamic_cast<const RexOperator*>(condition->getOperand(0));
  if (!equi_join_condition || equi_join_condition->getOperator() != kEQ) {
    return nullptr;
  }
  const auto both_are_null_condition =
      dynamic_cast<const RexOperator*>(condition->getOperand(1));
  if (!both_are_null_condition || both_are_null_condition->getOperator() != kAND ||
      both_are_null_condition->size() != 2) {
    return nullptr;
  }
  const auto lhs_is_null =
      dynamic_cast<const RexOperator*>(both_are_null_condition->getOperand(0));
  const auto rhs_is_null =
      dynamic_cast<const RexOperator*>(both_are_null_condition->getOperand(1));
  if (!lhs_is_null || !rhs_is_null || lhs_is_null->getOperator() != kISNULL ||
      rhs_is_null->getOperator() != kISNULL) {
    return nullptr;
  }
  CHECK_EQ(size_t(1), lhs_is_null->size());
  CHECK_EQ(size_t(1), rhs_is_null->size());
  CHECK_EQ(size_t(2), equi_join_condition->size());
  const auto eq_lhs = dynamic_cast<const RexInput*>(equi_join_condition->getOperand(0));
  const auto eq_rhs = dynamic_cast<const RexInput*>(equi_join_condition->getOperand(1));
  const auto is_null_lhs = dynamic_cast<const RexInput*>(lhs_is_null->getOperand(0));
  const auto is_null_rhs = dynamic_cast<const RexInput*>(rhs_is_null->getOperand(0));
  if (!eq_lhs || !eq_rhs || !is_null_lhs || !is_null_rhs) {
    return nullptr;
  }
  std::vector<std::unique_ptr<const RexScalar>> eq_operands;
  if (*eq_lhs == *is_null_lhs && *eq_rhs == *is_null_rhs) {
    RexDeepCopyVisitor deep_copy_visitor;
    auto lhs_op_copy = deep_copy_visitor.visit(equi_join_condition->getOperand(0));
    auto rhs_op_copy = deep_copy_visitor.visit(equi_join_condition->getOperand(1));
    eq_operands.emplace_back(lhs_op_copy.release());
    eq_operands.emplace_back(rhs_op_copy.release());
    return boost::make_unique<const RexOperator>(
        kBW_EQ, eq_operands, equi_join_condition->getType());
  }
  return nullptr;
}

std::unique_ptr<const RexOperator> get_bitwise_equals_conjunction(
    const RexScalar* scalar) {
  const auto condition = dynamic_cast<const RexOperator*>(scalar);
  if (condition && condition->getOperator() == kAND) {
    CHECK_GE(condition->size(), size_t(2));
    auto acc = get_bitwise_equals(condition->getOperand(0));
    if (!acc) {
      return nullptr;
    }
    for (size_t i = 1; i < condition->size(); ++i) {
      std::vector<std::unique_ptr<const RexScalar>> and_operands;
      and_operands.emplace_back(std::move(acc));
      and_operands.emplace_back(get_bitwise_equals_conjunction(condition->getOperand(i)));
      acc =
          boost::make_unique<const RexOperator>(kAND, and_operands, condition->getType());
    }
    return acc;
  }
  return get_bitwise_equals(scalar);
}

std::vector<JoinType> left_deep_join_types(const RelLeftDeepInnerJoin* left_deep_join) {
  CHECK_GE(left_deep_join->inputCount(), size_t(2));
  std::vector<JoinType> join_types(left_deep_join->inputCount() - 1, JoinType::INNER);
  for (size_t nesting_level = 1; nesting_level <= left_deep_join->inputCount() - 1;
       ++nesting_level) {
    if (left_deep_join->getOuterCondition(nesting_level)) {
      join_types[nesting_level - 1] = JoinType::LEFT;
    }
    auto cur_level_join_type = left_deep_join->getJoinType(nesting_level);
    if (cur_level_join_type == JoinType::SEMI || cur_level_join_type == JoinType::ANTI) {
      join_types[nesting_level - 1] = cur_level_join_type;
    }
  }
  return join_types;
}

bool only_inner_joins(const std::vector<JoinType>& join_types) {
  return std::all_of(join_types.begin(), join_types.end(), [](const auto join_type) {
    return join_type == JoinType::INNER;
  });
}

bool is_join_hint_source(const RelAlgNode* node) {
  return dynamic_cast<const RelLeftDeepInnerJoin*>(node) ||
         dynamic_cast<const RelJoin*>(node);
}

void merge_query_hint(RegisteredQueryHint& merged_hint,
                      bool& has_hint,
                      const RegisteredQueryHint& hint) {
  merged_hint = has_hint ? (merged_hint || hint) : hint;
  has_hint = true;
}

std::optional<RegisteredQueryHint> get_local_query_hint(const RelAlgDag* query_dag,
                                                        const RelAlgNode* node) {
  if (!query_dag || !node) {
    return std::nullopt;
  }
  const auto& query_hints = query_dag->getQueryHints();
  const auto node_it = query_hints.find(node);
  if (node_it == query_hints.end()) {
    return std::nullopt;
  }
  const auto hint_it = node_it->second.find(node->getId());
  if (hint_it == node_it->second.end()) {
    return std::nullopt;
  }
  return hint_it->second;
}

RegisteredQueryHint extract_hash_table_query_hints(const RegisteredQueryHint& hint) {
  RegisteredQueryHint hash_table_hint = RegisteredQueryHint::defaults();
  if (hint.isHintRegistered(QueryHint::kBBoxIntersectBucketThreshold)) {
    hash_table_hint.registerHint(QueryHint::kBBoxIntersectBucketThreshold);
    hash_table_hint.bbox_intersect_bucket_threshold =
        hint.bbox_intersect_bucket_threshold;
  }
  if (hint.isHintRegistered(QueryHint::kBBoxIntersectMaxSize)) {
    hash_table_hint.registerHint(QueryHint::kBBoxIntersectMaxSize);
    hash_table_hint.bbox_intersect_max_size = hint.bbox_intersect_max_size;
  }
  if (hint.isHintRegistered(QueryHint::kBBoxIntersectAllowGpuBuild)) {
    hash_table_hint.registerHint(QueryHint::kBBoxIntersectAllowGpuBuild);
    hash_table_hint.bbox_intersect_allow_gpu_build = hint.bbox_intersect_allow_gpu_build;
  }
  if (hint.isHintRegistered(QueryHint::kBBoxIntersectNoCache)) {
    hash_table_hint.registerHint(QueryHint::kBBoxIntersectNoCache);
    hash_table_hint.bbox_intersect_no_cache = hint.bbox_intersect_no_cache;
  }
  if (hint.isHintRegistered(QueryHint::kBBoxIntersectKeysPerBin)) {
    hash_table_hint.registerHint(QueryHint::kBBoxIntersectKeysPerBin);
    hash_table_hint.bbox_intersect_keys_per_bin = hint.bbox_intersect_keys_per_bin;
  }
  if (hint.isHintRegistered(QueryHint::kMaxJoinHashTableSize)) {
    hash_table_hint.registerHint(QueryHint::kMaxJoinHashTableSize);
    hash_table_hint.max_join_hash_table_size = hint.max_join_hash_table_size;
  }
  if (hint.isHintRegistered(QueryHint::kforceBaselineHashJoin)) {
    hash_table_hint.registerHint(QueryHint::kforceBaselineHashJoin);
    hash_table_hint.force_baseline_hash_join = hint.force_baseline_hash_join;
  }
  if (hint.isHintRegistered(QueryHint::kforceOneToManyHashJoin)) {
    hash_table_hint.registerHint(QueryHint::kforceOneToManyHashJoin);
    hash_table_hint.force_one_to_many_hash_join = hint.force_one_to_many_hash_join;
  }
  return hash_table_hint;
}

void clear_query_hint(RegisteredQueryHint& hint, const QueryHint query_hint) {
  hint.registered_hint.at(static_cast<int>(query_hint)) = false;
}

RegisteredQueryHint extract_work_unit_query_hints(const RegisteredQueryHint& hint) {
  auto work_unit_hint = hint;
  clear_query_hint(work_unit_hint, QueryHint::kBBoxIntersectBucketThreshold);
  clear_query_hint(work_unit_hint, QueryHint::kBBoxIntersectMaxSize);
  clear_query_hint(work_unit_hint, QueryHint::kBBoxIntersectAllowGpuBuild);
  clear_query_hint(work_unit_hint, QueryHint::kBBoxIntersectNoCache);
  clear_query_hint(work_unit_hint, QueryHint::kBBoxIntersectKeysPerBin);
  clear_query_hint(work_unit_hint, QueryHint::kMaxJoinHashTableSize);
  clear_query_hint(work_unit_hint, QueryHint::kforceBaselineHashJoin);
  clear_query_hint(work_unit_hint, QueryHint::kforceOneToManyHashJoin);
  return RegisteredQueryHint::defaults() || work_unit_hint;
}

RegisteredQueryHint get_query_hint_for_work_unit(const RelAlgDag* query_dag,
                                                 const RelAlgNode* body) {
  RegisteredQueryHint query_hint = RegisteredQueryHint::defaults();
  if (!query_dag || !body) {
    return query_hint;
  }

  if (query_dag->getQueryHints().empty()) {
    return query_dag->getGlobalHints();
  }
  const auto add_local_work_hint = [&](const RelAlgNode* owner) {
    if (auto local = get_local_query_hint(query_dag, owner)) {
      query_hint = query_hint || extract_work_unit_query_hints(*local);
    }
  };
  for (auto input : body->getInputs()) {
    if (is_join_hint_source(input)) {
      if (auto join = dynamic_cast<const RelLeftDeepInnerJoin*>(input)) {
        for (const auto& original : join->getOriginalJoins()) {
          add_local_work_hint(original.get());
        }
      }
      add_local_work_hint(input);
    }
  }
  // The block's own hints and explicit global settings take precedence.
  if (auto hint = query_dag->getQueryHint(body)) {
    query_hint = query_hint || *hint;
  }
  return query_hint;
}

bool has_pinned_join_levels(const RelAlgDag* dag, const RelLeftDeepInnerJoin* join) {
  if (!dag || dag->getQueryHints().empty() || join->inputCount() <= 2) {
    return false;
  }
  if (auto hint = get_local_query_hint(dag, join)) {
    if (extract_hash_table_query_hints(*hint).isAnyQueryHintDelivered()) {
      return true;
    }
  }
  for (const auto& original : join->getOriginalJoins()) {
    if (auto hint = get_local_query_hint(dag, original.get())) {
      if (extract_hash_table_query_hints(*hint).isAnyQueryHintDelivered()) {
        return true;
      }
    }
  }
  return false;
}

void apply_hash_table_query_hint_to_join_level(const RelAlgDag* query_dag,
                                               const RelAlgNode* join,
                                               JoinCondition& join_condition) {
  if (auto candidate = get_local_query_hint(query_dag, join)) {
    auto hash_table_hint = extract_hash_table_query_hints(*candidate);
    if (hash_table_hint.isAnyQueryHintDelivered()) {
      bool has_hint = join_condition.query_hint.isAnyQueryHintDelivered();
      merge_query_hint(join_condition.query_hint, has_hint, hash_table_hint);
    }
  }
}

template <class RA>
std::vector<size_t> do_table_reordering(
    std::vector<InputDescriptor>& input_descs,
    std::list<std::shared_ptr<const InputColDescriptor>>& input_col_descs,
    const JoinQualsPerNestingLevel& left_deep_join_quals,
    std::unordered_map<const RelAlgNode*, int>& input_to_nest_level,
    const RA* node,
    const std::vector<InputTableInfo>& query_infos,
    const Executor* executor) {
  if (node->isUpdateViaSelect() || node->isDeleteViaSelect()) {
    // Do not reorder tables for UPDATE and DELETE queries, since the outer table always
    // has to be the physical table.
    return {};
  }
  const auto input_permutation =
      get_node_input_permutation(left_deep_join_quals, query_infos, executor);
  input_to_nest_level = get_input_nest_levels(node, input_permutation);
  std::tie(input_descs, input_col_descs, std::ignore) =
      get_input_desc(node, input_to_nest_level, input_permutation);
  return input_permutation;
}

std::vector<size_t> get_left_deep_join_input_sizes(
    const RelLeftDeepInnerJoin* left_deep_join) {
  std::vector<size_t> input_sizes;
  for (size_t i = 0; i < left_deep_join->inputCount(); ++i) {
    const auto inputs = get_node_output(left_deep_join->getInput(i));
    input_sizes.push_back(inputs.size());
  }
  return input_sizes;
}

std::list<std::shared_ptr<Analyzer::Expr>> rewrite_quals(
    const std::list<std::shared_ptr<Analyzer::Expr>>& quals) {
  std::list<std::shared_ptr<Analyzer::Expr>> rewritten_quals;
  for (const auto& qual : quals) {
    const auto rewritten_qual = rewrite_expr(qual.get());
    rewritten_quals.push_back(rewritten_qual ? rewritten_qual : qual);
  }
  return rewritten_quals;
}

}  // namespace

RelAlgExecutor::WorkUnit RelAlgExecutor::createCompoundWorkUnit(
    const RelCompound* compound,
    const SortInfo& sort_info,
    const ExecutionOptions& eo) {
  std::vector<InputDescriptor> input_descs;
  std::list<std::shared_ptr<const InputColDescriptor>> input_col_descs;
  auto input_to_nest_level = get_input_nest_levels(compound, {});
  std::tie(input_descs, input_col_descs, std::ignore) =
      get_input_desc(compound, input_to_nest_level, {});
  VLOG(3) << "input_descs=" << shared::printContainer(input_descs);
  VLOG(3) << "input_col_descs=" << shared::printContainer(input_col_descs);
  auto query_infos = get_table_infos(input_descs, executor_);
  CHECK_EQ(size_t(1), compound->inputCount());
  const auto left_deep_join =
      dynamic_cast<const RelLeftDeepInnerJoin*>(compound->getInput(0));
  JoinQualsPerNestingLevel left_deep_join_quals;
  const auto join_types = left_deep_join ? left_deep_join_types(left_deep_join)
                                         : std::vector<JoinType>{get_join_type(compound)};
  std::vector<size_t> input_permutation;
  std::vector<size_t> left_deep_join_input_sizes;
  std::optional<unsigned> left_deep_tree_id;
  if (left_deep_join) {
    left_deep_tree_id = left_deep_join->getId();
    left_deep_join_input_sizes = get_left_deep_join_input_sizes(left_deep_join);
    left_deep_join_quals = translateLeftDeepJoinFilter(
        left_deep_join, input_descs, input_to_nest_level, eo.just_explain);
    if (eo.table_reordering && only_inner_joins(join_types) &&
        !has_pinned_join_levels(query_dag_.get(), left_deep_join)) {
      input_permutation = do_table_reordering(input_descs,
                                              input_col_descs,
                                              left_deep_join_quals,
                                              input_to_nest_level,
                                              compound,
                                              query_infos,
                                              executor_);
      query_infos = get_table_infos(input_descs, executor_);
      input_to_nest_level = get_input_nest_levels(compound, input_permutation);
      std::tie(input_descs, input_col_descs, std::ignore) =
          get_input_desc(compound, input_to_nest_level, input_permutation);
      left_deep_join_quals = translateLeftDeepJoinFilter(
          left_deep_join, input_descs, input_to_nest_level, eo.just_explain);
    }
  } else if (const auto join = dynamic_cast<const RelJoin*>(compound->getInput(0))) {
    CHECK_GE(input_descs.size(), size_t(2));
    left_deep_join_quals.resize(input_descs.size() - 1);
    left_deep_join_quals.front().type = join->getJoinType();
    apply_hash_table_query_hint_to_join_level(
        query_dag_.get(), join, left_deep_join_quals.front());
    if (join->getCondition()) {
      left_deep_join_quals.front().quals = makeJoinQuals(
          join->getCondition(), join_types, input_to_nest_level, eo.just_explain);
    }
  }
  auto const bbox_intersect_qual_info = convert_bbox_intersect_join(left_deep_join_quals,
                                                                    input_descs,
                                                                    input_to_nest_level,
                                                                    input_permutation,
                                                                    input_col_descs,
                                                                    executor_);
  if (bbox_intersect_qual_info.is_reordered) {
    query_infos = get_table_infos(input_descs, executor_);
    VLOG(3) << "input_descs=" << shared::printContainer(input_descs);
    VLOG(3) << "input_col_descs=" << shared::printContainer(input_col_descs);
  }
  if (bbox_intersect_qual_info.has_bbox_intersect_join) {
    left_deep_join_quals = bbox_intersect_qual_info.join_quals;
  }
  RelAlgTranslator translator(
      query_state_, executor_, input_to_nest_level, join_types, now_, eo.just_explain);
  const auto quals_cf = translate_quals(compound, translator);
  const auto quals = rewrite_quals(quals_cf.quals);
  const auto scalar_sources =
      translate_scalar_sources(compound, translator, eo.executor_type);
  const auto groupby_exprs = translate_groupby_exprs(compound, scalar_sources);
  const auto target_exprs = translate_targets(
      target_exprs_owned_,
      scalar_sources,
      groupby_exprs,
      compound,
      translator,
      eo.executor_type,
      g_enable_scalable_decimal_ops && eo.executor_type == ExecutorType::Native &&
          eo.accepts_wide_decimal_result && !compound->isUpdateViaSelect() &&
          !compound->isDeleteViaSelect() &&
          (is_final_result_input(terminal_node(query_dag_.get()), compound) ||
           wide_decimal_project::match(terminal_node(query_dag_.get()), compound)
               .has_value()),
      eo.executor_type == ExecutorType::Native && eo.accepts_wide_decimal_result &&
          !compound->isUpdateViaSelect() && !compound->isDeleteViaSelect());

  auto query_hint = get_query_hint_for_work_unit(query_dag_.get(), compound);
  CHECK_EQ(compound->size(), target_exprs.size());
  const RelAlgExecutionUnit exe_unit = {input_descs,
                                        input_col_descs,
                                        quals_cf.simple_quals,
                                        quals,
                                        left_deep_join_quals,
                                        groupby_exprs,
                                        target_exprs,
                                        nullptr,
                                        sort_info,
                                        0,
                                        query_hint,
                                        QueryPlanDagExtractor::applyLimitClauseToCacheKey(
                                            compound->getQueryPlanDagHash(), sort_info),
                                        {},
                                        {},
                                        false,
                                        std::nullopt,
                                        query_state_};
  auto query_rewriter = std::make_unique<QueryRewriter>(query_infos, executor_);
  auto rewritten_exe_unit = query_rewriter->rewrite(exe_unit);
  const auto targets_meta = get_targets_meta(compound, rewritten_exe_unit.target_exprs);
  compound->setOutputMetainfo(targets_meta);
  auto& left_deep_trees_info = getLeftDeepJoinTreesInfo();
  if (left_deep_tree_id && left_deep_tree_id.has_value()) {
    left_deep_trees_info.emplace(left_deep_tree_id.value(),
                                 rewritten_exe_unit.join_quals);
  }
  if (has_valid_query_plan_dag(compound)) {
    auto join_info = QueryPlanDagExtractor::extractJoinInfo(
        compound, left_deep_tree_id, left_deep_trees_info, executor_);
    rewritten_exe_unit.hash_table_build_plan_dag = join_info.hash_table_plan_dag;
    rewritten_exe_unit.table_id_to_node_map = join_info.table_id_to_node_map;
    addTemporaryTableSourceNodes(rewritten_exe_unit.table_id_to_node_map);
  }
  return {rewritten_exe_unit,
          compound,
          g_default_max_groups_buffer_entry_guess,
          std::move(query_rewriter),
          input_permutation,
          left_deep_join_input_sizes};
}

std::shared_ptr<RelAlgTranslator> RelAlgExecutor::getRelAlgTranslator(
    const RelAlgNode* node) {
  auto input_to_nest_level = get_input_nest_levels(node, {});
  const auto left_deep_join =
      dynamic_cast<const RelLeftDeepInnerJoin*>(node->getInput(0));
  const auto join_types = left_deep_join ? left_deep_join_types(left_deep_join)
                                         : std::vector<JoinType>{get_join_type(node)};
  return std::make_shared<RelAlgTranslator>(
      query_state_, executor_, input_to_nest_level, join_types, now_, false);
}

namespace {

std::vector<const RexScalar*> rex_to_conjunctive_form(const RexScalar* qual_expr) {
  CHECK(qual_expr);
  const auto bin_oper = dynamic_cast<const RexOperator*>(qual_expr);
  if (!bin_oper || bin_oper->getOperator() != kAND) {
    return {qual_expr};
  }
  CHECK_GE(bin_oper->size(), size_t(2));
  auto lhs_cf = rex_to_conjunctive_form(bin_oper->getOperand(0));
  for (size_t i = 1; i < bin_oper->size(); ++i) {
    const auto rhs_cf = rex_to_conjunctive_form(bin_oper->getOperand(i));
    lhs_cf.insert(lhs_cf.end(), rhs_cf.begin(), rhs_cf.end());
  }
  return lhs_cf;
}

std::shared_ptr<Analyzer::Expr> build_logical_expression(
    const std::vector<std::shared_ptr<Analyzer::Expr>>& factors,
    const SQLOps sql_op) {
  CHECK(!factors.empty());
  auto acc = factors.front();
  for (size_t i = 1; i < factors.size(); ++i) {
    acc = Parser::OperExpr::normalize(sql_op, kONE, acc, factors[i]);
  }
  return acc;
}

template <class QualsList>
bool list_contains_expression(const QualsList& haystack,
                              const std::shared_ptr<Analyzer::Expr>& needle) {
  for (const auto& qual : haystack) {
    if (*qual == *needle) {
      return true;
    }
  }
  return false;
}

// Transform `(p AND q) OR (p AND r)` to `p AND (q OR r)`. Avoids redundant
// evaluations of `p` and allows use of the original form in joins if `p`
// can be used for hash joins.
std::shared_ptr<Analyzer::Expr> reverse_logical_distribution(
    const std::shared_ptr<Analyzer::Expr>& expr) {
  const auto expr_terms = qual_to_disjunctive_form(expr);
  CHECK_GE(expr_terms.size(), size_t(1));
  const auto& first_term = expr_terms.front();
  const auto first_term_factors = qual_to_conjunctive_form(first_term);
  std::vector<std::shared_ptr<Analyzer::Expr>> common_factors;
  // First, collect the conjunctive components common to all the disjunctive components.
  // Don't do it for simple qualifiers, we only care about expensive or join qualifiers.
  for (const auto& first_term_factor : first_term_factors.quals) {
    bool is_common =
        expr_terms.size() > 1;  // Only report common factors for disjunction.
    for (size_t i = 1; i < expr_terms.size(); ++i) {
      const auto crt_term_factors = qual_to_conjunctive_form(expr_terms[i]);
      if (!list_contains_expression(crt_term_factors.quals, first_term_factor)) {
        is_common = false;
        break;
      }
    }
    if (is_common) {
      common_factors.push_back(first_term_factor);
    }
  }
  if (common_factors.empty()) {
    return expr;
  }
  // Now that the common expressions are known, collect the remaining expressions.
  std::vector<std::shared_ptr<Analyzer::Expr>> remaining_terms;
  for (const auto& term : expr_terms) {
    const auto term_cf = qual_to_conjunctive_form(term);
    std::vector<std::shared_ptr<Analyzer::Expr>> remaining_quals(
        term_cf.simple_quals.begin(), term_cf.simple_quals.end());
    for (const auto& qual : term_cf.quals) {
      if (!list_contains_expression(common_factors, qual)) {
        remaining_quals.push_back(qual);
      }
    }
    if (!remaining_quals.empty()) {
      remaining_terms.push_back(build_logical_expression(remaining_quals, kAND));
    }
  }
  // Reconstruct the expression with the transformation applied.
  const auto common_expr = build_logical_expression(common_factors, kAND);
  if (remaining_terms.empty()) {
    return common_expr;
  }
  const auto remaining_expr = build_logical_expression(remaining_terms, kOR);
  return Parser::OperExpr::normalize(kAND, kONE, common_expr, remaining_expr);
}

}  // namespace

std::list<std::shared_ptr<Analyzer::Expr>> RelAlgExecutor::makeJoinQuals(
    const RexScalar* join_condition,
    const std::vector<JoinType>& join_types,
    const std::unordered_map<const RelAlgNode*, int>& input_to_nest_level,
    const bool just_explain) const {
  RelAlgTranslator translator(
      query_state_, executor_, input_to_nest_level, join_types, now_, just_explain);
  const auto rex_condition_cf = rex_to_conjunctive_form(join_condition);
  std::list<std::shared_ptr<Analyzer::Expr>> join_condition_quals;
  for (const auto rex_condition_component : rex_condition_cf) {
    const auto bw_equals = get_bitwise_equals_conjunction(rex_condition_component);
    const auto join_condition = reverse_logical_distribution(
        translator.translate(bw_equals ? bw_equals.get() : rex_condition_component));
    auto join_condition_cf = qual_to_conjunctive_form(join_condition);

    auto append_folded_cf_quals = [&join_condition_quals](const auto& cf_quals) {
      for (const auto& cf_qual : cf_quals) {
        join_condition_quals.emplace_back(fold_expr(cf_qual.get()));
      }
    };

    append_folded_cf_quals(join_condition_cf.quals);
    append_folded_cf_quals(join_condition_cf.simple_quals);
  }
  return combine_equi_join_conditions(join_condition_quals);
}

// Translate left deep join filter and separate the conjunctive form qualifiers
// per nesting level. The code generated for hash table lookups on each level
// must dominate its uses in deeper nesting levels.
JoinQualsPerNestingLevel RelAlgExecutor::translateLeftDeepJoinFilter(
    const RelLeftDeepInnerJoin* join,
    const std::vector<InputDescriptor>& input_descs,
    const std::unordered_map<const RelAlgNode*, int>& input_to_nest_level,
    const bool just_explain) {
  const auto join_types = left_deep_join_types(join);
  const auto join_condition_quals = makeJoinQuals(
      join->getInnerCondition(), join_types, input_to_nest_level, just_explain);
  MaxRangeTableIndexVisitor rte_idx_visitor;
  JoinQualsPerNestingLevel result(input_descs.size() - 1);
  std::unordered_set<std::shared_ptr<Analyzer::Expr>> visited_quals;
  for (size_t rte_idx = 1; rte_idx < input_descs.size(); ++rte_idx) {
    const auto outer_condition = join->getOuterCondition(rte_idx);
    if (outer_condition) {
      result[rte_idx - 1].quals =
          makeJoinQuals(outer_condition, join_types, input_to_nest_level, just_explain);
      CHECK_LE(rte_idx, join_types.size());
      CHECK(join_types[rte_idx - 1] == JoinType::LEFT);
      result[rte_idx - 1].type = JoinType::LEFT;
      continue;
    }
    for (const auto& qual : join_condition_quals) {
      if (visited_quals.count(qual)) {
        continue;
      }
      const auto qual_rte_idx = rte_idx_visitor.visit(qual.get());
      if (static_cast<size_t>(qual_rte_idx) <= rte_idx) {
        const auto it_ok = visited_quals.emplace(qual);
        CHECK(it_ok.second);
        result[rte_idx - 1].quals.push_back(qual);
      }
    }
    CHECK_LE(rte_idx, join_types.size());
    CHECK(join_types[rte_idx - 1] == JoinType::INNER ||
          join_types[rte_idx - 1] == JoinType::SEMI ||
          join_types[rte_idx - 1] == JoinType::ANTI);
    result[rte_idx - 1].type = join_types[rte_idx - 1];
  }
  // Original binary joins are stored outermost first. Preserve that order
  // during table reordering when a hash-table hint is pinned to a level.
  if (query_dag_ && !query_dag_->getQueryHints().empty()) {
    const auto originals = join->getOriginalJoins();
    CHECK_EQ(originals.size(), result.size());
    for (size_t level = 0; level < result.size(); ++level) {
      apply_hash_table_query_hint_to_join_level(
          query_dag_.get(), originals[result.size() - 1 - level].get(), result[level]);
    }
    // A filter absorbed into this join owns the full prefix, i.e. the last build.
    apply_hash_table_query_hint_to_join_level(query_dag_.get(), join, result.back());
  }
  return result;
}

namespace {

std::vector<std::shared_ptr<Analyzer::Expr>> synthesize_inputs(
    const RelAlgNode* ra_node,
    const size_t nest_level,
    const std::vector<TargetMetaInfo>& in_metainfo,
    const std::unordered_map<const RelAlgNode*, int>& input_to_nest_level) {
  CHECK_LE(size_t(1), ra_node->inputCount());
  CHECK_GE(size_t(2), ra_node->inputCount());
  const auto input = ra_node->getInput(nest_level);
  const auto it_rte_idx = input_to_nest_level.find(input);
  CHECK(it_rte_idx != input_to_nest_level.end())
      << "Missing nest level for aggregate input "
      << input->toString(RelRexToStringConfig::defaults()) << " while translating "
      << ra_node->toString(RelRexToStringConfig::defaults());
  const int rte_idx = it_rte_idx->second;
  const auto table_key = table_key_from_ra(input);
  std::vector<std::shared_ptr<Analyzer::Expr>> inputs;
  const auto scan_ra = dynamic_cast<const RelScan*>(input);
  int input_idx = 0;
  for (const auto& input_meta : in_metainfo) {
    inputs.push_back(std::make_shared<Analyzer::ColumnVar>(
        input_meta.get_type_info(),
        shared::ColumnKey{table_key, scan_ra ? input_idx + 1 : input_idx},
        rte_idx));
    ++input_idx;
  }
  return inputs;
}

bool can_fuse_aggregate_input_project(const RelAggregate* aggregate,
                                      const RelProject* project) {
  if (!g_enable_result_reduction_pipeline || !aggregate || !project ||
      aggregate->inputCount() != size_t(1) || project->inputCount() != size_t(1) ||
      aggregate->getInput(0) != project || !project->isSimple() ||
      project->hasWindowFunctionExpr() || project->isUpdateViaSelect() ||
      project->isDeleteViaSelect()) {
    return false;
  }

  const auto project_source = project->getInput(0);
  if (dynamic_cast<const RelSort*>(project_source)) {
    // A sort may also enforce LIMIT/OFFSET. Do not bypass that materialization
    // boundary unless it has been represented in the fused work unit.
    return false;
  }
  if (dynamic_cast<const RelJoin*>(project_source) ||
      dynamic_cast<const RelLeftDeepInnerJoin*>(project_source)) {
    // The aggregate translator can consume the materialized project output, but it
    // cannot currently codegen a multi-source project directly inside the aggregate
    // work unit.
    return false;
  }
  const auto used_project_inputs = get_used_inputs(project);
  for (const auto rex_input : std::get<0>(used_project_inputs)) {
    const auto source_node = rex_input->getSourceNode();
    if (!source_node) {
      return false;
    }
    const auto resolved_input =
        resolve_output_reference_for_descriptor(source_node, rex_input->getIndex());
    if (!dynamic_cast<const RelScan*>(resolved_input.getSourceNode())) {
      return false;
    }
  }

  const auto project_size = project->size();
  if (aggregate->getGroupByCount() > project_size) {
    return false;
  }
  for (const auto& agg_expr : aggregate->getAggExprs()) {
    for (size_t i = 0; i < agg_expr->size(); ++i) {
      if (static_cast<size_t>(agg_expr->getOperand(i)) >= project_size) {
        return false;
      }
    }
  }
  return true;
}

std::optional<ResultSetEntryLiteral> make_result_set_entry_literal(
    const RexLiteral* literal) {
  if (!literal) {
    return std::nullopt;
  }
  ResultSetEntryLiteral result;
  result.type_info = SQLTypeInfo(
      literal->getType(), literal->getPrecision(), literal->getScale(), false);
  result.is_null = literal->getType() == kNULLT;
  switch (literal->getType()) {
    case kINT:
    case kBIGINT:
    case kDECIMAL:
    case kINTERVAL_DAY_TIME:
    case kINTERVAL_YEAR_MONTH:
    case kTIME:
    case kTIMESTAMP:
    case kDATE:
      result.int_val = literal->getVal<int64_t>();
      return result;
    case kDOUBLE:
      result.double_val = literal->getVal<double>();
      return result;
    case kBOOLEAN:
      result.bool_val = literal->getVal<bool>();
      return result;
    case kNULLT:
      return result;
    default:
      return std::nullopt;
  }
}

bool same_rel_alg_node(const RelAlgNode* lhs, const RelAlgNode* rhs) {
  return lhs && rhs && (lhs == rhs || lhs->getId() == rhs->getId());
}

std::optional<ResultSetEntryComparison> make_result_set_entry_comparison(
    const RexScalar* rex,
    const RelAlgNode* source_node) {
  const auto oper = dynamic_cast<const RexOperator*>(rex);
  if (!oper || !IS_COMPARISON(oper->getOperator()) || oper->size() != size_t(2)) {
    return std::nullopt;
  }

  const auto lhs_input = dynamic_cast<const RexInput*>(oper->getOperand(0));
  const auto rhs_input = dynamic_cast<const RexInput*>(oper->getOperand(1));
  const auto lhs_literal = dynamic_cast<const RexLiteral*>(oper->getOperand(0));
  const auto rhs_literal = dynamic_cast<const RexLiteral*>(oper->getOperand(1));

  const RexInput* input{nullptr};
  const RexLiteral* literal{nullptr};
  auto comparison_op = oper->getOperator();
  if (lhs_input && same_rel_alg_node(lhs_input->getSourceNode(), source_node) &&
      rhs_literal) {
    input = lhs_input;
    literal = rhs_literal;
  } else if (rhs_input && same_rel_alg_node(rhs_input->getSourceNode(), source_node) &&
             lhs_literal) {
    input = rhs_input;
    literal = lhs_literal;
    comparison_op = COMMUTE_COMPARISON(comparison_op);
  } else {
    return std::nullopt;
  }

  auto entry_literal = make_result_set_entry_literal(literal);
  // ResultSet entry compaction intentionally handles ordinary scalar comparisons
  // only. NULL predicates require SQL three-valued and null-safe comparison semantics,
  // so leave them for the relational filter.
  if (!entry_literal || entry_literal->is_null) {
    return std::nullopt;
  }
  ResultSetEntryComparison comparison;
  comparison.target_idx = input->getIndex();
  comparison.op = comparison_op;
  comparison.literal = *entry_literal;
  return comparison;
}

bool append_result_set_entry_filter(const RexScalar* rex,
                                    const RelAlgNode* source_node,
                                    ResultSetEntryFilter& entry_filter) {
  const auto oper = dynamic_cast<const RexOperator*>(rex);
  if (oper && oper->getOperator() == kAND) {
    for (size_t operand_idx = 0; operand_idx < oper->size(); ++operand_idx) {
      if (!append_result_set_entry_filter(
              oper->getOperand(operand_idx), source_node, entry_filter)) {
        return false;
      }
    }
    return true;
  }

  auto comparison = make_result_set_entry_comparison(rex, source_node);
  if (!comparison) {
    return false;
  }
  entry_filter.push_back(*comparison);
  return true;
}

std::optional<ResultSetEntryFilter> make_result_set_entry_filter(
    const RexScalar* condition,
    const RelAlgNode* source_node) {
  if (!condition || !source_node) {
    return std::nullopt;
  }
  ResultSetEntryFilter entry_filter;
  if (!append_result_set_entry_filter(condition, source_node, entry_filter) ||
      entry_filter.empty()) {
    return std::nullopt;
  }
  return entry_filter;
}

std::optional<ResultSetEntryFilter> make_result_set_entry_filter(
    const RelFilter* filter,
    const RelAlgNode* source_node) {
  if (!filter || !source_node || filter->inputCount() != size_t(1) ||
      !same_rel_alg_node(filter->getInput(0), source_node)) {
    return std::nullopt;
  }
  return make_result_set_entry_filter(filter->getCondition(), source_node);
}

std::optional<ResultSetEntryFilter> make_result_set_entry_filter_for_next_node(
    const RelAlgNode* next_node,
    const RelAlgNode* source_node) {
  if (!next_node || !source_node || next_node->inputCount() != size_t(1) ||
      !same_rel_alg_node(next_node->getInput(0), source_node)) {
    return std::nullopt;
  }
  if (const auto filter = dynamic_cast<const RelFilter*>(next_node)) {
    return make_result_set_entry_filter(filter, source_node);
  }
  if (const auto compound = dynamic_cast<const RelCompound*>(next_node)) {
    if (const auto filter_expr = compound->getFilterExpr()) {
      return make_result_set_entry_filter(filter_expr, source_node);
    }
  }
  return std::nullopt;
}

std::vector<Analyzer::Expr*> get_raw_pointers(
    std::vector<std::shared_ptr<Analyzer::Expr>> const& input) {
  std::vector<Analyzer::Expr*> output(input.size());
  auto const raw_ptr = [](auto& shared_ptr) { return shared_ptr.get(); };
  std::transform(input.cbegin(), input.cend(), output.begin(), raw_ptr);
  return output;
}

}  // namespace

RelAlgExecutor::WorkUnit RelAlgExecutor::createAggregateWorkUnit(
    const RelAggregate* aggregate,
    const SortInfo& sort_info,
    const bool just_explain) {
  std::vector<InputDescriptor> input_descs;
  std::list<std::shared_ptr<const InputColDescriptor>> input_col_descs;
  std::vector<std::shared_ptr<RexInput>> used_inputs_owned;
  CHECK_EQ(size_t(1), aggregate->inputCount());
  const auto input_project = dynamic_cast<const RelProject*>(aggregate->getInput(0));
  const auto fuse_input_project =
      can_fuse_aggregate_input_project(aggregate, input_project);
  const auto input_ra = fuse_input_project ? static_cast<const RelAlgNode*>(input_project)
                                           : static_cast<const RelAlgNode*>(aggregate);
  const auto input_to_nest_level = get_input_nest_levels(input_ra, {});
  std::tie(input_descs, input_col_descs, used_inputs_owned) =
      fuse_input_project ? get_input_desc(input_project, input_to_nest_level, {})
                         : get_input_desc(aggregate, input_to_nest_level, {});
  const auto join_type = get_join_type(input_ra);

  RelAlgTranslator translator(
      query_state_, executor_, input_to_nest_level, {join_type}, now_, just_explain);
  const auto source = aggregate->getInput(0);
  std::vector<std::shared_ptr<Analyzer::Expr>> scalar_sources;
  if (fuse_input_project) {
    CHECK(input_project);
    auto project_scalar_sources =
        translate_scalar_sources(input_project, translator, ExecutorType::Native);
    input_project->setOutputMetainfo(
        get_targets_meta(input_project, get_raw_pointers(project_scalar_sources)));
    scalar_sources = std::move(project_scalar_sources);
  } else {
    const auto& in_metainfo = source->getOutputMetainfo();
    scalar_sources =
        synthesize_inputs(aggregate, size_t(0), in_metainfo, input_to_nest_level);
  }
  const auto groupby_exprs = translate_groupby_exprs(aggregate, scalar_sources);
  const auto target_exprs = translate_targets(
      target_exprs_owned_, scalar_sources, groupby_exprs, aggregate, translator);

  const auto query_infos = get_table_infos(input_descs, executor_);

  const auto targets_meta = get_targets_meta(aggregate, target_exprs);
  aggregate->setOutputMetainfo(targets_meta);
  auto query_hint = get_query_hint_for_work_unit(query_dag_.get(), aggregate);
  auto join_info = QueryPlanDagExtractor::extractJoinInfo(
      aggregate, std::nullopt, getLeftDeepJoinTreesInfo(), executor_);
  auto table_id_to_node_map = join_info.table_id_to_node_map;
  addTemporaryTableSourceNodes(table_id_to_node_map);
  return {RelAlgExecutionUnit{input_descs,
                              input_col_descs,
                              {},
                              {},
                              {},
                              groupby_exprs,
                              target_exprs,
                              nullptr,
                              sort_info,
                              0,
                              query_hint,
                              QueryPlanDagExtractor::applyLimitClauseToCacheKey(
                                  aggregate->getQueryPlanDagHash(), sort_info),
                              join_info.hash_table_plan_dag,
                              table_id_to_node_map,
                              false,
                              std::nullopt,
                              query_state_},
          aggregate,
          g_default_max_groups_buffer_entry_guess,
          nullptr};
}

RelAlgExecutor::WorkUnit RelAlgExecutor::createProjectWorkUnit(
    const RelProject* project,
    const SortInfo& sort_info,
    const ExecutionOptions& eo) {
  std::vector<InputDescriptor> input_descs;
  std::list<std::shared_ptr<const InputColDescriptor>> input_col_descs;
  auto input_to_nest_level = get_input_nest_levels(project, {});
  std::tie(input_descs, input_col_descs, std::ignore) =
      get_input_desc(project, input_to_nest_level, {});
  VLOG(3) << "input_descs=" << shared::printContainer(input_descs);
  VLOG(3) << "input_col_descs=" << shared::printContainer(input_col_descs);
  auto query_infos = get_table_infos(input_descs, executor_);
  const auto left_deep_join =
      dynamic_cast<const RelLeftDeepInnerJoin*>(project->getInput(0));
  JoinQualsPerNestingLevel left_deep_join_quals;
  const auto join_types = left_deep_join ? left_deep_join_types(left_deep_join)
                                         : std::vector<JoinType>{get_join_type(project)};
  std::vector<size_t> input_permutation;
  std::vector<size_t> left_deep_join_input_sizes;
  std::optional<unsigned> left_deep_tree_id;
  if (left_deep_join) {
    left_deep_tree_id = left_deep_join->getId();
    left_deep_join_input_sizes = get_left_deep_join_input_sizes(left_deep_join);
    left_deep_join_quals = translateLeftDeepJoinFilter(
        left_deep_join, input_descs, input_to_nest_level, eo.just_explain);
    if (eo.table_reordering && only_inner_joins(join_types) &&
        !has_pinned_join_levels(query_dag_.get(), left_deep_join)) {
      input_permutation = do_table_reordering(input_descs,
                                              input_col_descs,
                                              left_deep_join_quals,
                                              input_to_nest_level,
                                              project,
                                              query_infos,
                                              executor_);
      query_infos = get_table_infos(input_descs, executor_);
      input_to_nest_level = get_input_nest_levels(project, input_permutation);
      std::tie(input_descs, input_col_descs, std::ignore) =
          get_input_desc(project, input_to_nest_level, input_permutation);
      left_deep_join_quals = translateLeftDeepJoinFilter(
          left_deep_join, input_descs, input_to_nest_level, eo.just_explain);
    }
  } else if (const auto join = dynamic_cast<const RelJoin*>(project->getInput(0))) {
    CHECK_GE(input_descs.size(), size_t(2));
    left_deep_join_quals.resize(input_descs.size() - 1);
    left_deep_join_quals.front().type = join->getJoinType();
    apply_hash_table_query_hint_to_join_level(
        query_dag_.get(), join, left_deep_join_quals.front());
    if (join->getCondition()) {
      left_deep_join_quals.front().quals = makeJoinQuals(
          join->getCondition(), join_types, input_to_nest_level, eo.just_explain);
    }
  }
  auto const bbox_intersect_qual_info = convert_bbox_intersect_join(left_deep_join_quals,
                                                                    input_descs,
                                                                    input_to_nest_level,
                                                                    input_permutation,
                                                                    input_col_descs,
                                                                    executor_);
  if (bbox_intersect_qual_info.is_reordered) {
    query_infos = get_table_infos(input_descs, executor_);
    VLOG(3) << "input_descs=" << shared::printContainer(input_descs);
    VLOG(3) << "input_col_descs=" << shared::printContainer(input_col_descs);
  }
  if (bbox_intersect_qual_info.has_bbox_intersect_join) {
    left_deep_join_quals = bbox_intersect_qual_info.join_quals;
  }
  RelAlgTranslator translator(
      query_state_, executor_, input_to_nest_level, join_types, now_, eo.just_explain);
  const auto target_exprs_owned = translate_scalar_sources(
      project,
      translator,
      eo.executor_type,
      g_enable_scalable_decimal_ops && eo.executor_type == ExecutorType::Native &&
          eo.accepts_wide_decimal_result && !project->isUpdateViaSelect() &&
          !project->isDeleteViaSelect() &&
          is_final_result_input(terminal_node(query_dag_.get()), project));

  target_exprs_owned_.insert(
      target_exprs_owned_.end(), target_exprs_owned.begin(), target_exprs_owned.end());
  const auto target_exprs = get_raw_pointers(target_exprs_owned);
  auto query_hint = get_query_hint_for_work_unit(query_dag_.get(), project);
  const RelAlgExecutionUnit exe_unit = {input_descs,
                                        input_col_descs,
                                        {},
                                        {},
                                        left_deep_join_quals,
                                        {nullptr},
                                        target_exprs,
                                        nullptr,
                                        sort_info,
                                        0,
                                        query_hint,
                                        QueryPlanDagExtractor::applyLimitClauseToCacheKey(
                                            project->getQueryPlanDagHash(), sort_info),
                                        {},
                                        {},
                                        false,
                                        std::nullopt,
                                        query_state_};
  auto query_rewriter = std::make_unique<QueryRewriter>(query_infos, executor_);
  auto rewritten_exe_unit = query_rewriter->rewrite(exe_unit);
  const auto targets_meta = get_targets_meta(project, rewritten_exe_unit.target_exprs);
  project->setOutputMetainfo(targets_meta);
  auto& left_deep_trees_info = getLeftDeepJoinTreesInfo();
  if (left_deep_tree_id && left_deep_tree_id.has_value()) {
    left_deep_trees_info.emplace(left_deep_tree_id.value(),
                                 rewritten_exe_unit.join_quals);
  }
  if (has_valid_query_plan_dag(project)) {
    auto join_info = QueryPlanDagExtractor::extractJoinInfo(
        project, left_deep_tree_id, left_deep_trees_info, executor_);
    rewritten_exe_unit.hash_table_build_plan_dag = join_info.hash_table_plan_dag;
    rewritten_exe_unit.table_id_to_node_map = join_info.table_id_to_node_map;
    addTemporaryTableSourceNodes(rewritten_exe_unit.table_id_to_node_map);
  }
  return {rewritten_exe_unit,
          project,
          g_default_max_groups_buffer_entry_guess,
          std::move(query_rewriter),
          input_permutation,
          left_deep_join_input_sizes};
}

namespace {

std::vector<std::shared_ptr<Analyzer::Expr>> target_exprs_for_union(
    RelAlgNode const* input_node) {
  std::vector<TargetMetaInfo> const& tmis = input_node->getOutputMetainfo();
  VLOG(3) << "input_node->getOutputMetainfo()=" << shared::printContainer(tmis);
  const int negative_node_id = -input_node->getId();
  int32_t db_id{0};
  if (auto rel_scan = dynamic_cast<const RelScan*>(input_node)) {
    db_id = rel_scan->getCatalog().getDatabaseId();
  }
  std::vector<std::shared_ptr<Analyzer::Expr>> target_exprs;
  target_exprs.reserve(tmis.size());
  for (size_t i = 0; i < tmis.size(); ++i) {
    target_exprs.push_back(std::make_shared<Analyzer::ColumnVar>(
        tmis[i].get_type_info(),
        shared::ColumnKey{db_id, negative_node_id, int32_t(i)},
        0));
  }
  return target_exprs;
}

}  // namespace

RelAlgExecutor::WorkUnit RelAlgExecutor::createUnionWorkUnit(
    const RelLogicalUnion* logical_union,
    const SortInfo& sort_info,
    const ExecutionOptions& eo) {
  std::vector<InputDescriptor> input_descs;
  std::list<std::shared_ptr<const InputColDescriptor>> input_col_descs;
  // Map ra input ptr to index (0, 1).
  auto input_to_nest_level = get_input_nest_levels(logical_union, {});
  std::tie(input_descs, input_col_descs, std::ignore) =
      get_input_desc(logical_union, input_to_nest_level, {});
  const auto query_infos = get_table_infos(input_descs, executor_);
  auto const max_num_tuples =
      std::accumulate(query_infos.cbegin(),
                      query_infos.cend(),
                      size_t(0),
                      [](auto max, auto const& query_info) {
                        return std::max(max, query_info.info.getNumTuples());
                      });

  VLOG(3) << "input_to_nest_level.size()=" << input_to_nest_level.size() << " Pairs are:";
  for (auto& pair : input_to_nest_level) {
    VLOG(3) << "  (" << pair.first->toString(RelRexToStringConfig::defaults()) << ", "
            << pair.second << ')';
  }

  // For UNION queries, we need to keep the target_exprs from both subqueries since they
  // may differ on StringDictionaries.
  std::vector<Analyzer::Expr*> target_exprs_pair[2];
  for (unsigned i = 0; i < 2; ++i) {
    auto input_exprs_owned = target_exprs_for_union(logical_union->getInput(i));
    CHECK(!input_exprs_owned.empty())
        << "No metainfo found for input node(" << i << ") "
        << logical_union->getInput(i)->toString(RelRexToStringConfig::defaults());
    VLOG(3) << "i(" << i << ") input_exprs_owned.size()=" << input_exprs_owned.size();
    for (auto& input_expr : input_exprs_owned) {
      VLOG(3) << "  " << input_expr->toString();
    }
    target_exprs_pair[i] = get_raw_pointers(input_exprs_owned);
    shared::append_move(target_exprs_owned_, std::move(input_exprs_owned));
  }

  VLOG(3) << "input_descs=" << shared::printContainer(input_descs)
          << " input_col_descs=" << shared::printContainer(input_col_descs)
          << " target_exprs.size()=" << target_exprs_pair[0].size()
          << " max_num_tuples=" << max_num_tuples;

  const RelAlgExecutionUnit exe_unit = {input_descs,
                                        input_col_descs,
                                        {},  // quals_cf.simple_quals,
                                        {},  // rewrite_quals(quals_cf.quals),
                                        {},
                                        {nullptr},
                                        target_exprs_pair[0],
                                        nullptr,
                                        sort_info,
                                        max_num_tuples,
                                        RegisteredQueryHint::defaults(),
                                        EMPTY_HASHED_PLAN_DAG_KEY,
                                        {},
                                        {},
                                        false,
                                        logical_union->isAll(),
                                        query_state_,
                                        target_exprs_pair[1]};
  auto query_rewriter = std::make_unique<QueryRewriter>(query_infos, executor_);
  const auto rewritten_exe_unit = query_rewriter->rewrite(exe_unit);

  // Use the input dictionary for its IDs, but expose the nullability of both arms.
  const auto& compatible_types = logical_union->getOutputMetainfo();
  auto set_output = [&](const auto* node) {
    auto meta = get_targets_meta(node, rewritten_exe_unit.target_exprs);
    CHECK_EQ(meta.size(), compatible_types.size());
    for (size_t i = 0; i < meta.size(); ++i) {
      auto ti = meta[i].get_type_info();
      if (ti.is_dict_encoded_string() && ti.get_notnull() &&
          !compatible_types[i].get_type_info().get_notnull()) {
        auto physical = meta[i].get_physical_type_info();
        ti.set_notnull(false);
        physical.set_notnull(false);
        meta[i] = TargetMetaInfo(meta[i].get_resname(), ti, physical);
      }
    }
    logical_union->setOutputMetainfo(meta);
  };
  RelAlgNode const* input0 = logical_union->getInput(0);
  if (auto const* node = dynamic_cast<const RelCompound*>(input0)) {
    set_output(node);
  } else if (auto const* node = dynamic_cast<const RelProject*>(input0)) {
    set_output(node);
  } else if (auto const* node = dynamic_cast<const RelLogicalUnion*>(input0)) {
    set_output(node);
  } else if (auto const* node = dynamic_cast<const RelAggregate*>(input0)) {
    set_output(node);
  } else if (auto const* node = dynamic_cast<const RelScan*>(input0)) {
    set_output(node);
  } else if (auto const* node = dynamic_cast<const RelFilter*>(input0)) {
    set_output(node);
  } else if (auto const* node = dynamic_cast<const RelLogicalValues*>(input0)) {
    set_output(node);
  } else if (dynamic_cast<const RelSort*>(input0)) {
    throw QueryNotSupported("LIMIT and OFFSET are not currently supported with UNION.");
  } else {
    throw QueryNotSupported("Unsupported input type: " +
                            input0->toString(RelRexToStringConfig::defaults()));
  }
  VLOG(3) << "logical_union->getOutputMetainfo()="
          << shared::printContainer(logical_union->getOutputMetainfo())
          << " rewritten_exe_unit.input_col_descs.front()->getScanDesc().getTableKey()="
          << rewritten_exe_unit.input_col_descs.front()->getScanDesc().getTableKey();

  return {rewritten_exe_unit,
          logical_union,
          g_default_max_groups_buffer_entry_guess,
          std::move(query_rewriter)};
}

RelAlgExecutor::TableFunctionWorkUnit RelAlgExecutor::createTableFunctionWorkUnit(
    const RelTableFunction* rel_table_func,
    const bool just_explain,
    const bool is_gpu) {
  std::vector<InputDescriptor> input_descs;
  std::list<std::shared_ptr<const InputColDescriptor>> input_col_descs;
  auto input_to_nest_level = get_input_nest_levels(rel_table_func, {});
  std::tie(input_descs, input_col_descs, std::ignore) =
      get_input_desc(rel_table_func, input_to_nest_level, {});
  const auto query_infos = get_table_infos(input_descs, executor_);
  RelAlgTranslator translator(
      query_state_, executor_, input_to_nest_level, {}, now_, just_explain);
  auto input_exprs_owned = translate_scalar_sources(
      rel_table_func, translator, ::ExecutorType::TableFunctions);
  target_exprs_owned_.insert(
      target_exprs_owned_.end(), input_exprs_owned.begin(), input_exprs_owned.end());

  const auto table_function_impl_and_type_infos = [=]() {
    if (is_gpu) {
      try {
        return bind_table_function(
            rel_table_func->getFunctionName(), input_exprs_owned, is_gpu);
      } catch (ExtensionFunctionBindingError& e) {
        LOG(WARNING) << "createTableFunctionWorkUnit[GPU]: " << e.what()
                     << " Redirecting " << rel_table_func->getFunctionName()
                     << " step to run on CPU.";
        throw QueryMustRunOnCpu();
      }
    } else {
      try {
        return bind_table_function(
            rel_table_func->getFunctionName(), input_exprs_owned, is_gpu);
      } catch (ExtensionFunctionBindingError& e) {
        LOG(WARNING) << "createTableFunctionWorkUnit[CPU]: " << e.what();
        throw;
      }
    }
  }();
  const auto& table_function_impl = std::get<0>(table_function_impl_and_type_infos);
  const auto& table_function_type_infos = std::get<1>(table_function_impl_and_type_infos);
  size_t output_row_sizing_param = 0;
  if (table_function_impl
          .hasUserSpecifiedOutputSizeParameter()) {  // constant and row multiplier
    const auto parameter_index =
        table_function_impl.getOutputRowSizeParameter(table_function_type_infos);
    CHECK_GT(parameter_index, size_t(0));
    if (rel_table_func->countRexLiteralArgs() == table_function_impl.countScalarArgs()) {
      const auto parameter_expr =
          rel_table_func->getTableFuncInputAt(parameter_index - 1);
      const auto parameter_expr_literal = dynamic_cast<const RexLiteral*>(parameter_expr);
      if (!parameter_expr_literal) {
        throw std::runtime_error(
            "Provided output buffer sizing parameter is not a literal. Only literal "
            "values are supported with output buffer sizing configured table "
            "functions.");
      }
      int64_t literal_val = parameter_expr_literal->getVal<int64_t>();
      if (literal_val < 0) {
        throw std::runtime_error("Provided output sizing parameter " +
                                 std::to_string(literal_val) +
                                 " must be positive integer.");
      }
      output_row_sizing_param = static_cast<size_t>(literal_val);
    } else {
      // RowMultiplier not specified in the SQL query. Set it to 1
      output_row_sizing_param = 1;  // default value for RowMultiplier
      static Datum d = {DEFAULT_ROW_MULTIPLIER_VALUE};
      static Analyzer::ExpressionPtr DEFAULT_ROW_MULTIPLIER_EXPR =
          makeExpr<Analyzer::Constant>(kINT, false, d);
      // Push the constant 1 to input_exprs
      input_exprs_owned.insert(input_exprs_owned.begin() + parameter_index - 1,
                               DEFAULT_ROW_MULTIPLIER_EXPR);
    }
  } else if (table_function_impl.hasNonUserSpecifiedOutputSize()) {
    output_row_sizing_param = table_function_impl.getOutputRowSizeParameter();
  } else {
    UNREACHABLE();
  }

  std::vector<Analyzer::ColumnVar*> input_col_exprs;
  size_t input_index = 0;
  size_t arg_index = 0;
  const auto table_func_args = table_function_impl.getInputArgs();
  CHECK_EQ(table_func_args.size(), table_function_type_infos.size());
  for (const auto& ti : table_function_type_infos) {
    if (ti.is_column_list()) {
      for (int i = 0; i < ti.get_dimension(); i++) {
        auto& input_expr = input_exprs_owned[input_index];
        auto col_var = dynamic_cast<Analyzer::ColumnVar*>(input_expr.get());
        CHECK(col_var);

        // avoid setting type info to ti here since ti doesn't have all the
        // properties correctly set
        auto type_info = input_expr->get_type_info();
        if (ti.is_column_array()) {
          type_info.set_compression(kENCODING_ARRAY);
          type_info.set_subtype(type_info.get_subtype());  // set type to be subtype
        } else {
          type_info.set_subtype(type_info.get_type());  // set type to be subtype
        }
        type_info.set_type(ti.get_type());  // set type to column list
        type_info.set_dimension(ti.get_dimension());
        type_info.setUsesFlatBuffer(type_info.get_elem_type().supportsFlatBuffer());
        input_expr->set_type_info(type_info);

        input_col_exprs.push_back(col_var);
        input_index++;
      }
    } else if (ti.is_column()) {
      auto& input_expr = input_exprs_owned[input_index];
      auto col_var = dynamic_cast<Analyzer::ColumnVar*>(input_expr.get());
      CHECK(col_var);
      // same here! avoid setting type info to ti since it doesn't have all the
      // properties correctly set
      auto type_info = input_expr->get_type_info();
      if (ti.is_column_array()) {
        type_info.set_compression(kENCODING_ARRAY);
        type_info.set_subtype(type_info.get_subtype());  // set type to be subtype
      } else {
        type_info.set_subtype(type_info.get_type());  // set type to be subtype
      }
      type_info.set_type(ti.get_type());  // set type to column
      type_info.setUsesFlatBuffer(type_info.get_elem_type().supportsFlatBuffer());
      input_expr->set_type_info(type_info);
      input_col_exprs.push_back(col_var);
      input_index++;
    } else {
      auto input_expr = input_exprs_owned[input_index];
      auto ext_func_arg_ti = ext_arg_type_to_type_info(table_func_args[arg_index]);
      if (ext_func_arg_ti != input_expr->get_type_info()) {
        input_exprs_owned[input_index] = input_expr->add_cast(ext_func_arg_ti);
      }
      input_index++;
    }
    arg_index++;
  }
  CHECK_EQ(input_col_exprs.size(), rel_table_func->getColInputsSize());
  std::vector<Analyzer::Expr*> table_func_outputs;
  constexpr int32_t transient_pos{-1};
  for (size_t i = 0; i < table_function_impl.getOutputsSize(); i++) {
    auto ti = table_function_impl.getOutputSQLType(i);
    ti.setUsesFlatBuffer(ti.supportsFlatBuffer());
    if (ti.is_geometry()) {
      auto p = table_function_impl.getInputID(i);
      int32_t input_pos = p.first;
      if (input_pos != transient_pos) {
        CHECK(!ti.is_column_list());  // see QE-472
        CHECK_LT(input_pos, input_exprs_owned.size());
        const auto& reference_ti = input_exprs_owned[input_pos]->get_type_info();
        CHECK(IS_GEO(reference_ti.get_type()) || IS_GEO(reference_ti.get_subtype()));
        ti.set_input_srid(reference_ti.get_input_srid());
        ti.set_output_srid(reference_ti.get_output_srid());
        ti.set_compression(reference_ti.get_compression());
        ti.set_comp_param(reference_ti.get_comp_param());
      } else {
        ti.set_input_srid(0);
        ti.set_output_srid(0);
        ti.set_compression(kENCODING_NONE);
        ti.set_comp_param(0);
      }
    } else if (ti.is_dict_encoded_string() || ti.is_text_encoding_dict_array()) {
      auto p = table_function_impl.getInputID(i);

      int32_t input_pos = p.first;
      if (input_pos == transient_pos) {
        ti.set_comp_param(TRANSIENT_DICT_ID);
        ti.setStringDictKey(shared::StringDictKey::kTransientDictKey);
      } else {
        // Iterate over the list of arguments to compute the offset. Use this offset to
        // get the corresponding input
        int32_t offset = 0;
        for (int j = 0; j < input_pos; j++) {
          const auto ti = table_function_type_infos[j];
          offset += ti.is_column_list() ? ti.get_dimension() : 1;
        }
        input_pos = offset + p.second;

        CHECK_LT(input_pos, input_exprs_owned.size());
        const auto& dict_key =
            input_exprs_owned[input_pos]->get_type_info().getStringDictKey();
        ti.set_comp_param(dict_key.dict_id);
        ti.setStringDictKey(dict_key);
      }
    }
    target_exprs_owned_.push_back(std::make_shared<Analyzer::ColumnVar>(
        ti, shared::ColumnKey{0, 0, int32_t(i)}, -1));
    table_func_outputs.push_back(target_exprs_owned_.back().get());
  }
  auto input_exprs = get_raw_pointers(input_exprs_owned);
  const TableFunctionExecutionUnit exe_unit = {
      input_descs,
      input_col_descs,
      input_exprs,              // table function inputs
      input_col_exprs,          // table function column inputs (duplicates w/ above)
      table_func_outputs,       // table function projected exprs
      output_row_sizing_param,  // output buffer sizing param
      table_function_impl};
  const auto targets_meta = get_targets_meta(rel_table_func, exe_unit.target_exprs);
  rel_table_func->setOutputMetainfo(targets_meta);
  return {exe_unit, rel_table_func};
}

namespace {

std::pair<std::vector<TargetMetaInfo>, std::vector<std::shared_ptr<Analyzer::Expr>>>
get_inputs_meta(const RelFilter* filter,
                const RelAlgTranslator& translator,
                const std::vector<std::shared_ptr<RexInput>>& inputs_owned,
                const std::unordered_map<const RelAlgNode*, int>& input_to_nest_level) {
  std::vector<TargetMetaInfo> in_metainfo;
  std::vector<std::shared_ptr<Analyzer::Expr>> exprs_owned;
  const auto data_sink_node = get_data_sink(filter);
  auto input_it = inputs_owned.begin();
  for (size_t nest_level = 0; nest_level < data_sink_node->inputCount(); ++nest_level) {
    const auto source = data_sink_node->getInput(nest_level);
    const auto scan_source = dynamic_cast<const RelScan*>(source);
    if (scan_source) {
      CHECK(source->getOutputMetainfo().empty());
      std::vector<std::shared_ptr<Analyzer::Expr>> scalar_sources_owned;
      for (size_t i = 0; i < scan_source->size(); ++i, ++input_it) {
        scalar_sources_owned.push_back(translator.translate(input_it->get()));
      }
      const auto source_metadata =
          get_targets_meta(scan_source, get_raw_pointers(scalar_sources_owned));
      in_metainfo.insert(
          in_metainfo.end(), source_metadata.begin(), source_metadata.end());
      exprs_owned.insert(
          exprs_owned.end(), scalar_sources_owned.begin(), scalar_sources_owned.end());
    } else {
      const auto& source_metadata = source->getOutputMetainfo();
      input_it += source_metadata.size();
      in_metainfo.insert(
          in_metainfo.end(), source_metadata.begin(), source_metadata.end());
      const auto scalar_sources_owned = synthesize_inputs(
          data_sink_node, nest_level, source_metadata, input_to_nest_level);
      exprs_owned.insert(
          exprs_owned.end(), scalar_sources_owned.begin(), scalar_sources_owned.end());
    }
  }
  return std::make_pair(in_metainfo, exprs_owned);
}

}  // namespace

RelAlgExecutor::WorkUnit RelAlgExecutor::createFilterWorkUnit(const RelFilter* filter,
                                                              const SortInfo& sort_info,
                                                              const bool just_explain) {
  CHECK_EQ(size_t(1), filter->inputCount());
  std::vector<InputDescriptor> input_descs;
  std::list<std::shared_ptr<const InputColDescriptor>> input_col_descs;
  std::vector<TargetMetaInfo> in_metainfo;
  std::vector<std::shared_ptr<RexInput>> used_inputs_owned;
  std::vector<std::shared_ptr<Analyzer::Expr>> target_exprs_owned;

  const auto input_to_nest_level = get_input_nest_levels(filter, {});
  std::tie(input_descs, input_col_descs, used_inputs_owned) =
      get_input_desc(filter, input_to_nest_level, {});
  const auto join_type = get_join_type(filter);
  RelAlgTranslator translator(
      query_state_, executor_, input_to_nest_level, {join_type}, now_, just_explain);
  std::tie(in_metainfo, target_exprs_owned) =
      get_inputs_meta(filter, translator, used_inputs_owned, input_to_nest_level);
  const auto filter_expr = translator.translate(filter->getCondition());
  const auto query_infos = get_table_infos(input_descs, executor_);

  const auto qual = fold_expr(filter_expr.get());
  target_exprs_owned_.insert(
      target_exprs_owned_.end(), target_exprs_owned.begin(), target_exprs_owned.end());

  const auto target_exprs = get_raw_pointers(target_exprs_owned);
  filter->setOutputMetainfo(in_metainfo);
  const auto rewritten_qual = rewrite_expr(qual.get());
  auto query_hint = get_query_hint_for_work_unit(query_dag_.get(), filter);
  auto join_info = QueryPlanDagExtractor::extractJoinInfo(
      filter, std::nullopt, getLeftDeepJoinTreesInfo(), executor_);
  auto table_id_to_node_map = join_info.table_id_to_node_map;
  addTemporaryTableSourceNodes(table_id_to_node_map);
  return {{input_descs,
           input_col_descs,
           {},
           {rewritten_qual ? rewritten_qual : qual},
           {},
           {nullptr},
           target_exprs,
           nullptr,
           sort_info,
           0,
           query_hint,
           QueryPlanDagExtractor::applyLimitClauseToCacheKey(
               filter->getQueryPlanDagHash(), sort_info),
           join_info.hash_table_plan_dag,
           table_id_to_node_map},
          filter,
          g_default_max_groups_buffer_entry_guess,
          nullptr};
}

SpeculativeTopNBlacklist RelAlgExecutor::speculative_topn_blacklist_;

void RelAlgExecutor::initializeParallelismHints() {
  if (auto foreign_storage_mgr =
          executor_->getDataMgr()->getPersistentStorageMgr()->getForeignStorageMgr()) {
    // Parallelism hints need to be reset to empty so that we don't accidentally re-use
    // them from a prior query execution.
    foreign_storage_mgr->setParallelismHints({});
  }
}

void RelAlgExecutor::setupCaching(const RelAlgNode* ra) {
  CHECK(executor_);
  const auto phys_inputs = get_physical_inputs_with_spi_col_id(ra);
  const auto phys_table_ids = get_physical_table_inputs(ra);
  executor_->setupCaching(phys_inputs, phys_table_ids);
}

void RelAlgExecutor::prepareForeignTables() {
  const auto& ra = query_dag_->getRootNode();
  prepare_foreign_table_for_execution(ra);
}

std::unordered_set<shared::TableKey> RelAlgExecutor::getPhysicalTableIds() const {
  return get_physical_table_inputs(&getRootRelAlgNode());
}

void RelAlgExecutor::prepareForSystemTableExecution(const CompilationOptions& co) const {
  prepare_for_system_table_execution(getRootRelAlgNode(), co);
}
