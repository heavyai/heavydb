/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "WideDecimalAvgPlan.h"

#include "Catalog/Catalog.h"
#include "QueryEngine/RelAlgDag.h"
#include "Shared/ScalableDecimalOps.h"

#include <map>
#include <set>

namespace {
enum class Product { None, Direct, Indirect };
struct Value {
  SQLTypes type{kNULLT};
  Product product{Product::None};
};

Value indirect(Value v) {
  if (v.product != Product::None) {
    v.product = Product::Indirect;
  }
  return v;
}

// A CASE predicate is not a value being averaged. Union arms and CASE result arms
// are alternatives; an explicitly floating-point result uses ordinary SQL AVG.
Value alternative(Value a, Value b) {
  if (SQLTypeInfo(a.type).is_fp() || SQLTypeInfo(b.type).is_fp()) {
    return {kDOUBLE};
  }
  if (a.product != Product::None || b.product != Product::None) {
    return {kDECIMAL, Product::Indirect};
  }
  return IS_DECIMAL(a.type) || b.type == kNULLT ? a : b;
}

class AvgPlan {
 public:
  void visit(const RelAlgNode* node) {
    if (!node || !visited_.insert(node).second) {
      return;
    }
    if (const auto compound = dynamic_cast<const RelCompound*>(node)) {
      for (size_t i = 0; i < compound->size(); ++i) {
        const auto agg = dynamic_cast<const RexAgg*>(compound->getTargetExpr(i));
        if (agg && agg->getKind() == kAVG && agg->size() == 1 &&
            agg->getOperand(0) < compound->getScalarSourcesSize()) {
          const auto* arg = compound->getScalarSource(agg->getOperand(0));
          // translate_targets owns direct product eligibility, including factor
          // count, scales and a single explicit DECIMAL result cast.
          if (const auto cast = dynamic_cast<const RexOperator*>(arg);
              cast && cast->getOperator() == kCAST && cast->size() == 1 &&
              cast->getType().is_decimal()) {
            arg = cast->getOperand(0);
          }
          check(value(arg), !agg->isDistinct());
        }
      }
      for (size_t i = 0; i < compound->getScalarSourcesSize(); ++i) {
        windows(compound->getScalarSource(i));
      }
    } else if (const auto agg = dynamic_cast<const RelAggregate*>(node)) {
      for (const auto& target : agg->getAggExprs()) {
        if (target->getKind() == kAVG && target->size() == 1) {
          check(column(agg->getInput(0), target->getOperand(0)), false);
        }
      }
    } else if (const auto project = dynamic_cast<const RelProject*>(node)) {
      for (size_t i = 0; i < project->size(); ++i) {
        windows(project->getProjectAt(i));
      }
    }
    for (size_t i = 0; i < node->inputCount(); ++i) {
      visit(node->getInput(i));
    }
  }

 private:
  static void check(Value v, bool allows_direct) {
    if (v.product == Product::Indirect ||
        (v.product == Product::Direct && !allows_direct)) {
      throw std::runtime_error(
          "Unsupported scalable DECIMAL product AVG plan: the "
          "product must feed a fused, non-window, non-DISTINCT AVG");
    }
  }

  void windows(const RexScalar* expr) {
    if (const auto op = dynamic_cast<const RexOperator*>(expr)) {
      if (const auto win = dynamic_cast<const RexWindowFunctionOperator*>(op);
          win && win->getKind() == SqlWindowFunctionKind::AVG && win->size() == 1) {
        check(value(win->getOperand(0)), false);
      }
      for (size_t i = 0; i < op->size(); ++i) {
        windows(op->getOperand(i));
      }
    } else if (const auto c = dynamic_cast<const RexCase*>(expr)) {
      for (size_t i = 0; i < c->branchCount(); ++i) {
        windows(c->getWhen(i));
        windows(c->getThen(i));
      }
      windows(c->getElse());
    }
  }

  Value value(const RexScalar* expr) {
    if (const auto ref = dynamic_cast<const RexInput*>(expr)) {
      return indirect(column(ref->getSourceNode(), ref->getIndex()));
    }
    if (const auto lit = dynamic_cast<const RexLiteral*>(expr)) {
      return {lit->getTargetType()};
    }
    if (const auto c = dynamic_cast<const RexCase*>(expr)) {
      Value v = value(c->getElse());
      for (size_t i = 0; i < c->branchCount(); ++i) {
        v = alternative(v, value(c->getThen(i)));
      }
      return indirect(v);
    }
    if (const auto sub = dynamic_cast<const RexSubQuery*>(expr)) {
      return indirect(column(sub->getRelAlg(), 0));
    }
    const auto op = dynamic_cast<const RexOperator*>(expr);
    if (!op) {
      return {};
    }
    const auto type = op->getType().get_type();
    if (!IS_DECIMAL(type)) {
      return {type};
    }
    if (op->getOperator() == kMULTIPLY && op->size() == 2) {
      const auto lhs = value(op->getOperand(0));
      const auto rhs = value(op->getOperand(1));
      if (IS_DECIMAL(lhs.type) && IS_DECIMAL(rhs.type) &&
          lhs.product != Product::Indirect && rhs.product != Product::Indirect) {
        return {type, Product::Direct};
      }
      return {type,
              lhs.product == Product::None && rhs.product == Product::None
                  ? Product::None
                  : Product::Indirect};
    }
    for (size_t i = 0; i < op->size(); ++i) {
      if (value(op->getOperand(i)).product != Product::None) {
        return {type, Product::Indirect};
      }
    }
    return {type};
  }

  Value column(const RelAlgNode* node, size_t i) {
    if (!node || i >= node->size()) {
      return {};
    }
    auto [it, fresh] = columns_.try_emplace({node, i}, Value{});
    if (fresh) {
      it->second = trace_column(node, i);
    }
    return it->second;
  }

  Value trace_column(const RelAlgNode* node, size_t i) {
    if (const auto p = dynamic_cast<const RelProject*>(node)) {
      return value(p->getProjectAt(i));
    }
    if (const auto c = dynamic_cast<const RelCompound*>(node)) {
      const auto t = c->getTargetExpr(i);
      if (const auto ref = dynamic_cast<const RexRef*>(t);
          ref && ref->getIndex() > 0 && ref->getIndex() <= c->getGroupByCount()) {
        return value(c->getScalarSource(ref->getIndex() - 1));
      }
      if (const auto agg = dynamic_cast<const RexAgg*>(t)) {
        return {agg->getType().get_type()};
      }
      return value(dynamic_cast<const RexScalar*>(t));
    }
    if (const auto scan = dynamic_cast<const RelScan*>(node)) {
      const auto* cd = scan->getCatalog().getMetadataForColumn(
          scan->getTableDescriptor()->tableId, scan->getFieldName(i));
      return {cd ? cd->columnType.get_type() : kNULLT};
    }
    if (dynamic_cast<const RelFilter*>(node) || dynamic_cast<const RelSort*>(node)) {
      return column(node->getInput(0), i);
    }
    if (dynamic_cast<const RelJoin*>(node) ||
        dynamic_cast<const RelLeftDeepInnerJoin*>(node)) {
      const auto outputs = get_node_output(node);
      return i < outputs.size()
                 ? column(outputs[i].getSourceNode(), outputs[i].getIndex())
                 : Value{};
    }
    if (dynamic_cast<const RelLogicalUnion*>(node)) {
      Value v;
      for (size_t arm = 0; arm < node->inputCount(); ++arm) {
        v = alternative(v, column(node->getInput(arm), i));
      }
      return v;
    }
    if (const auto agg = dynamic_cast<const RelAggregate*>(node)) {
      return i < agg->getGroupByCount()
                 ? column(agg->getInput(0), i)
                 : Value{agg->getAggExprs()[i - agg->getGroupByCount()]
                             ->getType()
                             .get_type()};
    }
    if (const auto vals = dynamic_cast<const RelLogicalValues*>(node)) {
      return {vals->getTupleType()[i].get_type_info().get_type()};
    }
    return {};
  }

  std::set<const RelAlgNode*> visited_;
  std::map<std::pair<const RelAlgNode*, size_t>, Value> columns_;
};
}  // namespace

void validate_wide_decimal_avg_plan(const RelAlgDag& dag) {
  if (!g_enable_scalable_decimal_ops) {
    return;
  }
  AvgPlan plan;
  plan.visit(&dag.getRootNode());
  for (const auto& sub : dag.getSubqueries()) {
    plan.visit(sub->getRelAlg());
  }
}
