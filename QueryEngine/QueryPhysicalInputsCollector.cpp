/*
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "QueryPhysicalInputsCollector.h"

#include "RelAlgDag.h"
#include "RelAlgVisitor.h"
#include "RexVisitor.h"
#include "Shared/misc.h"
#include "Visitors/RelRexDagVisitor.h"

namespace {

using PhysicalInputSet = std::unordered_set<PhysicalInput>;

enum class GeoInputs { LogicalOnly, IncludeStorage };
class RexPhysicalInputsVisitor;

class RelAlgPhysicalInputsVisitor : public RelAlgVisitor<PhysicalInputSet> {
 public:
  explicit RelAlgPhysicalInputsVisitor(const RexPhysicalInputsVisitor& rex_visitor)
      : rex_visitor_(rex_visitor) {}

  PhysicalInputSet visitCompound(const RelCompound* compound) const override;
  PhysicalInputSet visitFilter(const RelFilter* filter) const override;
  PhysicalInputSet visitJoin(const RelJoin* join) const override;
  PhysicalInputSet visitLeftDeepInnerJoin(const RelLeftDeepInnerJoin*) const override;
  PhysicalInputSet visitProject(const RelProject* project) const override;
  PhysicalInputSet visitSort(const RelSort* sort) const override;

 protected:
  PhysicalInputSet aggregateResult(const PhysicalInputSet& aggregate,
                                   const PhysicalInputSet& next_result) const override;

 private:
  const RexPhysicalInputsVisitor& rex_visitor_;
};

class RexPhysicalInputsVisitor : public RexVisitor<PhysicalInputSet> {
 public:
  explicit RexPhysicalInputsVisitor(const GeoInputs geo_inputs)
      : geo_inputs_(geo_inputs) {}

  PhysicalInputSet visitInput(const RexInput* input) const override {
    const auto source_ra = input->getSourceNode();
    const auto scan_ra = dynamic_cast<const RelScan*>(source_ra);
    if (!scan_ra) {
      const auto join_ra = dynamic_cast<const RelJoin*>(source_ra);
      if (join_ra) {
        const auto node_inputs = get_node_output(join_ra);
        CHECK_LT(input->getIndex(), node_inputs.size());
        return visitInput(&node_inputs[input->getIndex()]);
      }
      return PhysicalInputSet{};
    }
    const auto scan_td = scan_ra->getTableDescriptor();
    CHECK(scan_td);
    const int col_id = input->getIndex() + 1;
    const int table_id = scan_td->tableId;
    CHECK_GT(table_id, 0);
    auto db_id = scan_ra->getCatalog().getDatabaseId();
    PhysicalInputSet inputs{{col_id, table_id, db_id}};
    if (geo_inputs_ == GeoInputs::LogicalOnly) {
      return inputs;
    }
    const auto cd = scan_ra->getCatalog().getMetadataForColumnBySpi(table_id, col_id);
    if (cd && cd->columnType.get_physical_cols() > 0) {
      CHECK(cd->columnType.is_geometry());
      for (auto i = 1; i <= cd->columnType.get_physical_cols(); ++i) {
        inputs.insert({static_cast<int>(SPIMAP_GEO_PHYSICAL_INPUT(input->getIndex(), i)),
                       table_id,
                       db_id});
      }
    }
    return inputs;
  }

  PhysicalInputSet visitSubQuery(const RexSubQuery* subquery) const override {
    const auto ra = subquery->getRelAlg();
    CHECK(ra);
    RelAlgPhysicalInputsVisitor visitor(*this);
    return visitor.visit(ra);
  }

  PhysicalInputSet visitOperator(const RexOperator* oper) const override {
    PhysicalInputSet result;
    if (auto window_oper = dynamic_cast<const RexWindowFunctionOperator*>(oper)) {
      for (const auto& partition_key : window_oper->getPartitionKeys()) {
        if (auto input = dynamic_cast<const RexInput*>(partition_key.get())) {
          const auto source_node = input->getSourceNode();
          if (auto filter_node = dynamic_cast<const RelFilter*>(source_node)) {
            // Partitions utilize string dictionary translation in the hash join framework
            // if the partition key is a dictionary encoded string. Ensure we reach the
            // source for all partition keys, so we can access string dictionaries for the
            // partition keys while we build the partition (hash) table
            CHECK_EQ(filter_node->inputCount(), size_t(1));
            const auto parent_node = filter_node->getInput(0);
            const auto node_inputs = get_node_output(parent_node);
            CHECK_LT(input->getIndex(), node_inputs.size());
            result = aggregateResult(result, visitInput(&node_inputs[input->getIndex()]));
          }
          result = aggregateResult(result, visit(input));
        }
      }
    }
    for (size_t i = 0; i < oper->size(); i++) {
      result = aggregateResult(result, visit(oper->getOperand(i)));
    }
    return result;
  }

 protected:
  PhysicalInputSet aggregateResult(const PhysicalInputSet& aggregate,
                                   const PhysicalInputSet& next_result) const override {
    auto result = aggregate;
    result.insert(next_result.begin(), next_result.end());
    return result;
  }

 private:
  const GeoInputs geo_inputs_;
};

PhysicalInputSet RelAlgPhysicalInputsVisitor::visitCompound(
    const RelCompound* compound) const {
  PhysicalInputSet result;
  for (size_t i = 0; i < compound->getScalarSourcesSize(); ++i) {
    const auto rex = compound->getScalarSource(i);
    CHECK(rex);
    const auto rex_phys_inputs = rex_visitor_.visit(rex);
    result.insert(rex_phys_inputs.begin(), rex_phys_inputs.end());
  }
  const auto filter = compound->getFilterExpr();
  if (filter) {
    const auto filter_phys_inputs = rex_visitor_.visit(filter);
    result.insert(filter_phys_inputs.begin(), filter_phys_inputs.end());
  }
  return result;
}

PhysicalInputSet RelAlgPhysicalInputsVisitor::visitFilter(const RelFilter* filter) const {
  const auto condition = filter->getCondition();
  CHECK(condition);
  return rex_visitor_.visit(condition);
}

PhysicalInputSet RelAlgPhysicalInputsVisitor::visitJoin(const RelJoin* join) const {
  const auto condition = join->getCondition();
  if (!condition) {
    return PhysicalInputSet{};
  }
  return rex_visitor_.visit(condition);
}

PhysicalInputSet RelAlgPhysicalInputsVisitor::visitLeftDeepInnerJoin(
    const RelLeftDeepInnerJoin* left_deep_inner_join) const {
  PhysicalInputSet result;
  const auto condition = left_deep_inner_join->getInnerCondition();
  if (condition) {
    result = rex_visitor_.visit(condition);
  }
  CHECK_GE(left_deep_inner_join->inputCount(), size_t(2));
  for (size_t nesting_level = 1; nesting_level <= left_deep_inner_join->inputCount() - 1;
       ++nesting_level) {
    const auto outer_condition = left_deep_inner_join->getOuterCondition(nesting_level);
    if (outer_condition) {
      const auto outer_result = rex_visitor_.visit(outer_condition);
      result.insert(outer_result.begin(), outer_result.end());
    }
  }
  return result;
}

PhysicalInputSet RelAlgPhysicalInputsVisitor::visitProject(
    const RelProject* project) const {
  PhysicalInputSet result;
  for (size_t i = 0; i < project->size(); ++i) {
    const auto rex = project->getProjectAt(i);
    CHECK(rex);
    const auto rex_phys_inputs = rex_visitor_.visit(rex);
    result.insert(rex_phys_inputs.begin(), rex_phys_inputs.end());
  }
  return result;
}

PhysicalInputSet RelAlgPhysicalInputsVisitor::visitSort(const RelSort* sort) const {
  CHECK_EQ(sort->inputCount(), size_t(1));
  return visit(sort->getInput(0));
}

PhysicalInputSet RelAlgPhysicalInputsVisitor::aggregateResult(
    const PhysicalInputSet& aggregate,
    const PhysicalInputSet& next_result) const {
  auto result = aggregate;
  result.insert(next_result.begin(), next_result.end());
  return result;
}

class RelAlgPhysicalTableInputsVisitor : public RelRexDagVisitor {
 public:
  using RelRexDagVisitor::visit;
  using TableKeys = std::unordered_set<shared::TableKey>;

  static TableKeys getTableIds(RelAlgNode const* node) {
    RelAlgPhysicalTableInputsVisitor visitor;
    visitor.visit(node);
    return std::move(visitor.table_ids_);
  }

 private:
  TableKeys table_ids_;

  void visit(RelScan const* scan) override {
    table_ids_.insert(
        {scan->getCatalog().getDatabaseId(), scan->getTableDescriptor()->tableId});
  }

  // Only RelScan nodes have physical table ids, so we may prune any nodes that can never
  // have a RelScan node as a descendant.
  void visit(RelLogicalValues const*) override {}
};

}  // namespace

std::unordered_set<PhysicalInput> get_physical_inputs(const RelAlgNode* ra) {
  const RexPhysicalInputsVisitor visitor(GeoInputs::IncludeStorage);
  return RelAlgPhysicalInputsVisitor(visitor).visit(ra);
}

std::unordered_set<PhysicalInput> get_logical_column_inputs(const RelAlgNode* ra) {
  const RexPhysicalInputsVisitor visitor(GeoInputs::LogicalOnly);
  return RelAlgPhysicalInputsVisitor(visitor).visit(ra);
}

std::unordered_set<shared::TableKey> get_physical_table_inputs(const RelAlgNode* ra) {
  return RelAlgPhysicalTableInputsVisitor::getTableIds(ra);
}

std::ostream& operator<<(std::ostream& os, PhysicalInput const& physical_input) {
  return os << '(' << physical_input.col_id << ',' << physical_input.table_id << ','
            << physical_input.db_id << ')';
}

size_t PhysicalInput::hash() const {
  auto hash_value = shared::compute_hash(col_id, table_id);
  return hash_value;
}

bool PhysicalInput::operator==(const PhysicalInput& that) const {
  return col_id == that.col_id && table_id == that.table_id && db_id == that.db_id;
}
