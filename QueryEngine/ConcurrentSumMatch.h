/*
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "ConcurrentSum.h"
#include "RelAlgExecutionUnit.h"
#include "Shared/TargetInfo.h"

namespace concurrent_sum {
// Only accept the same typed physical inputs and the same deterministic
// expression tree. In particular, an equal join graph is not enough.
inline bool same(const Analyzer::Expr* a, const Analyzer::Expr* b) {
  if (!a || !b || typeid(*a) != typeid(*b) ||
      !(a->get_type_info() == b->get_type_info()) || !(*a == *b)) {
    return false;
  }
  if (typeid(*a) == typeid(Analyzer::ColumnVar)) {
    return true;
  }
  if (typeid(*a) == typeid(Analyzer::Constant)) {
    return !static_cast<const Analyzer::Constant*>(a)->get_is_null() &&
           a->get_type_info().is_string();
  }
  if (typeid(*a) == typeid(Analyzer::UOper)) {
    const auto* x = static_cast<const Analyzer::UOper*>(a);
    const auto* y = static_cast<const Analyzer::UOper*>(b);
    return x->get_optype() == kCAST && y->get_optype() == kCAST &&
           same(x->get_operand(), y->get_operand());
  }
  if (typeid(*a) != typeid(Analyzer::BinOper)) {
    return false;
  }
  const auto* x = static_cast<const Analyzer::BinOper*>(a);
  const auto* y = static_cast<const Analyzer::BinOper*>(b);
  return (x->get_optype() == kEQ || x->get_optype() == kMULTIPLY) &&
         x->get_optype() == y->get_optype() && x->get_qualifier() == y->get_qualifier() &&
         same(x->get_left_operand(), y->get_left_operand()) &&
         same(x->get_right_operand(), y->get_right_operand());
}

inline const Analyzer::AggExpr* sum(const RelAlgExecutionUnit& u, bool grouped) {
  if (u.estimator || u.union_all || u.use_bump_allocator || u.scan_limit ||
      u.sort_info.limit || u.sort_info.offset || !u.simple_quals.empty() ||
      !u.quals.empty() || !u.sort_info.order_entries.empty() ||
      u.input_descs.size() != 3 || u.join_quals.size() != 2 ||
      u.target_exprs.size() != (grouped ? 2u : 1u) ||
      u.groupby_exprs.size() != (grouped ? 1u : 0u)) {
    return nullptr;
  }
  if (grouped &&
      (!dynamic_cast<const Analyzer::ColumnVar*>(u.groupby_exprs.front().get()) ||
       !dynamic_cast<const Analyzer::Var*>(u.target_exprs.front()))) {
    return nullptr;
  }
  for (const auto& d : u.input_descs) {
    if (d.getTableKey().table_id <= 0) {
      return nullptr;
    }
  }
  for (const auto& join : u.join_quals) {
    if (join.type != JoinType::INNER || join.quals.empty()) {
      return nullptr;
    }
  }
  const auto* agg = dynamic_cast<const Analyzer::AggExpr*>(u.target_exprs.back());
  if (!agg || agg->get_aggtype() != kSUM || agg->get_is_distinct() || agg->get_arg1() ||
      !agg->get_type_info().is_decimal() || agg->get_type_info().get_size() != 8 ||
      get_target_info(agg, false).wide_decimal_layout != WideDecimalLayout::None) {
    return nullptr;
  }
  const auto* arg = dynamic_cast<const Analyzer::BinOper*>(agg->get_arg());
  if (!arg || arg->get_optype() != kMULTIPLY || !arg->get_type_info().is_decimal() ||
      !arg->get_type_info().get_notnull() || arg->get_type_info().get_size() != 8 ||
      arg->get_type_info().get_scale() != agg->get_type_info().get_scale()) {
    return nullptr;
  }
  return agg;
}

struct Signature {
  std::vector<InputDescriptor> inputs;
  JoinQualsPerNestingLevel joins;
  SQLTypeInfo type;
  std::shared_ptr<Analyzer::Expr> arg;

  Signature(const RelAlgExecutionUnit& u, const Analyzer::AggExpr& agg)
      : inputs(u.input_descs)
      , joins(u.join_quals)
      , type(agg.get_type_info())
      , arg(agg.get_arg()->deep_copy()) {}

  bool matches(const RelAlgExecutionUnit& u) const {
    const auto* agg = sum(u, false);
    if (!agg || inputs != u.input_descs || !(type == agg->get_type_info()) ||
        !same(arg.get(), agg->get_arg())) {
      return false;
    }
    for (size_t i = 0; i < joins.size(); ++i) {
      const auto& a = joins[i].quals;
      const auto& b = u.join_quals[i].quals;
      if (!std::equal(
              a.begin(), a.end(), b.begin(), b.end(), [](const auto& x, const auto& y) {
                return same(x.get(), y.get());
              })) {
        return false;
      }
    }
    return true;
  }
};

}  // namespace concurrent_sum
