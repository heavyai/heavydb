/*
 * SPDX-FileCopyrightText: Copyright (c) 2017-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "CodeGenerator.h"
#include "Execute.h"
#include "RelAlgOptimizer.h"
#include "Visitors/CommonVisitors.h"

#include <algorithm>
#include <optional>
#include <typeinfo>

#include "../Parser/ParserNode.h"

extern bool g_enable_deferred_lazy_fetch;

namespace {

llvm::CmpInst::Predicate llvm_icmp_pred(const SQLOps op_type) {
  switch (op_type) {
    case kEQ:
      return llvm::ICmpInst::ICMP_EQ;
    case kNE:
      return llvm::ICmpInst::ICMP_NE;
    case kLT:
      return llvm::ICmpInst::ICMP_SLT;
    case kGT:
      return llvm::ICmpInst::ICMP_SGT;
    case kLE:
      return llvm::ICmpInst::ICMP_SLE;
    case kGE:
      return llvm::ICmpInst::ICMP_SGE;
    default:
      abort();
  }
}

std::string icmp_name(const SQLOps op_type) {
  switch (op_type) {
    case kEQ:
      return "eq";
    case kNE:
      return "ne";
    case kLT:
      return "lt";
    case kGT:
      return "gt";
    case kLE:
      return "le";
    case kGE:
      return "ge";
    default:
      abort();
  }
}

std::string icmp_arr_name(const SQLOps op_type) {
  switch (op_type) {
    case kEQ:
      return "eq";
    case kNE:
      return "ne";
    case kLT:
      return "gt";
    case kGT:
      return "lt";
    case kLE:
      return "ge";
    case kGE:
      return "le";
    default:
      abort();
  }
}

llvm::CmpInst::Predicate llvm_fcmp_pred(const SQLOps op_type) {
  switch (op_type) {
    case kEQ:
      return llvm::CmpInst::FCMP_OEQ;
    case kNE:
      return llvm::CmpInst::FCMP_ONE;
    case kLT:
      return llvm::CmpInst::FCMP_OLT;
    case kGT:
      return llvm::CmpInst::FCMP_OGT;
    case kLE:
      return llvm::CmpInst::FCMP_OLE;
    case kGE:
      return llvm::CmpInst::FCMP_OGE;
    default:
      abort();
  }
}

}  // namespace

namespace {

std::string string_cmp_func(const SQLOps optype) {
  switch (optype) {
    case kLT:
      return "string_lt";
    case kLE:
      return "string_le";
    case kGT:
      return "string_gt";
    case kGE:
      return "string_ge";
    case kEQ:
      return "string_eq";
    case kNE:
      return "string_ne";
    default:
      abort();
  }
}

SQLTypes integer_type_for_bit_width(const size_t bit_width) {
  switch (bit_width) {
    case 8:
      return kTINYINT;
    case 16:
      return kSMALLINT;
    case 32:
      return kINT;
    case 64:
      return kBIGINT;
    default:
      CHECK(false) << "Unexpected integer bit width: " << bit_width;
  }
  return kNULLT;
}

std::shared_ptr<Analyzer::BinOper> lower_bw_eq(const Analyzer::BinOper* bw_eq) {
  const auto eq_oper =
      std::make_shared<Analyzer::BinOper>(bw_eq->get_type_info(),
                                          bw_eq->get_contains_agg(),
                                          kEQ,
                                          bw_eq->get_qualifier(),
                                          bw_eq->get_own_left_operand(),
                                          bw_eq->get_own_right_operand());
  const auto lhs_is_null =
      std::make_shared<Analyzer::UOper>(kBOOLEAN, kISNULL, bw_eq->get_own_left_operand());
  const auto rhs_is_null = std::make_shared<Analyzer::UOper>(
      kBOOLEAN, kISNULL, bw_eq->get_own_right_operand());
  const auto both_are_null =
      Parser::OperExpr::normalize(kAND, kONE, lhs_is_null, rhs_is_null);
  const auto bw_eq_oper = std::dynamic_pointer_cast<Analyzer::BinOper>(
      Parser::OperExpr::normalize(kOR, kONE, eq_oper, both_are_null));
  CHECK(bw_eq_oper);
  return bw_eq_oper;
}

std::shared_ptr<Analyzer::BinOper> make_eq(const std::shared_ptr<Analyzer::Expr>& lhs,
                                           const std::shared_ptr<Analyzer::Expr>& rhs,
                                           const SQLOps optype) {
  CHECK(IS_EQUIVALENCE(optype));
  // Sides of a tuple equality are stripped of cast operators to simplify the logic
  // in the hash table construction algorithm. Add them back here.
  auto eq_oper = std::dynamic_pointer_cast<Analyzer::BinOper>(
      Parser::OperExpr::normalize(optype, kONE, lhs, rhs));
  CHECK(eq_oper);
  return optype == kBW_EQ ? lower_bw_eq(eq_oper.get()) : eq_oper;
}

std::optional<int64_t> get_int_literal_value(const Analyzer::Expr* expr) {
  const auto constant = dynamic_cast<const Analyzer::Constant*>(extract_cast_arg(expr));
  if (!constant || constant->get_is_null()) {
    return std::nullopt;
  }
  const auto& ti = constant->get_type_info();
  const auto& datum = constant->get_constval();
  switch (ti.get_type()) {
    case kTINYINT:
      return datum.tinyintval;
    case kSMALLINT:
      return datum.smallintval;
    case kINT:
      return datum.intval;
    case kBIGINT:
      return datum.bigintval;
    case kNUMERIC:
    case kDECIMAL:
      if (ti.get_scale() != 0) {
        return std::nullopt;
      }
      return datum.bigintval;
    default:
      return std::nullopt;
  }
}

std::optional<std::string> get_string_literal_value(const Analyzer::Expr* expr) {
  const auto constant = dynamic_cast<const Analyzer::Constant*>(extract_cast_arg(expr));
  if (!constant || constant->get_is_null()) {
    return std::nullopt;
  }
  const auto& ti = constant->get_type_info();
  if (!ti.is_string() || !constant->get_constval().stringval) {
    return std::nullopt;
  }
  return *constant->get_constval().stringval;
}

std::string escape_like_prefix(std::string_view prefix) {
  std::string pattern;
  pattern.reserve(prefix.size() + 1);
  for (const auto ch : prefix) {
    if (ch == '\\' || ch == '%' || ch == '_') {
      pattern.push_back('\\');
    }
    pattern.push_back(ch);
  }
  pattern.push_back('%');
  return pattern;
}

// Convert a column tuple equality expression back to a conjunction of comparisons
// so that it can be handled by the regular code generation methods.
std::shared_ptr<Analyzer::BinOper> lower_multicol_compare(
    const Analyzer::BinOper* multicol_compare) {
  const auto left_tuple_expr = dynamic_cast<const Analyzer::ExpressionTuple*>(
      multicol_compare->get_left_operand());
  const auto right_tuple_expr = dynamic_cast<const Analyzer::ExpressionTuple*>(
      multicol_compare->get_right_operand());
  CHECK(left_tuple_expr && right_tuple_expr);
  const auto& left_tuple = left_tuple_expr->getTuple();
  const auto& right_tuple = right_tuple_expr->getTuple();
  CHECK_EQ(left_tuple.size(), right_tuple.size());
  CHECK_GT(left_tuple.size(), size_t(1));
  auto acc =
      make_eq(left_tuple.front(), right_tuple.front(), multicol_compare->get_optype());
  for (size_t i = 1; i < left_tuple.size(); ++i) {
    auto crt = make_eq(left_tuple[i], right_tuple[i], multicol_compare->get_optype());
    const bool not_null =
        acc->get_type_info().get_notnull() && crt->get_type_info().get_notnull();
    acc = makeExpr<Analyzer::BinOper>(
        SQLTypeInfo(kBOOLEAN, not_null), false, kAND, kONE, acc, crt);
  }
  return acc;
}

void check_array_comp_cond(const Analyzer::BinOper* bin_oper) {
  auto lhs_cv = dynamic_cast<const Analyzer::ColumnVar*>(bin_oper->get_left_operand());
  auto rhs_cv = dynamic_cast<const Analyzer::ColumnVar*>(bin_oper->get_right_operand());
  auto comp_op = IS_COMPARISON(bin_oper->get_optype());
  if (lhs_cv && rhs_cv && comp_op) {
    auto lhs_ti = lhs_cv->get_type_info();
    auto rhs_ti = rhs_cv->get_type_info();
    if (lhs_ti.is_array() && rhs_ti.is_array()) {
      throw std::runtime_error(
          "Comparing two full array columns is not supported yet. Please consider "
          "rewriting the full array comparison to a comparison between indexed array "
          "columns "
          "(i.e., arr1[1] {<, <=, >, >=} arr2[1]).");
    }
  }
  auto lhs_bin_oper =
      dynamic_cast<const Analyzer::BinOper*>(bin_oper->get_left_operand());
  auto rhs_bin_oper =
      dynamic_cast<const Analyzer::BinOper*>(bin_oper->get_right_operand());
  // we can do (non-)equivalence check of two encoded string
  // even if they are (indexed) array cols
  auto theta_comp = IS_COMPARISON(bin_oper->get_optype()) &&
                    !IS_EQUIVALENCE(bin_oper->get_optype()) &&
                    bin_oper->get_optype() != SQLOps::kNE;
  if (lhs_bin_oper && rhs_bin_oper && theta_comp &&
      lhs_bin_oper->get_optype() == SQLOps::kARRAY_AT &&
      rhs_bin_oper->get_optype() == SQLOps::kARRAY_AT) {
    auto lhs_arr_cv =
        dynamic_cast<const Analyzer::ColumnVar*>(lhs_bin_oper->get_left_operand());
    auto lhs_arr_idx =
        dynamic_cast<const Analyzer::Constant*>(lhs_bin_oper->get_right_operand());
    auto rhs_arr_cv =
        dynamic_cast<const Analyzer::ColumnVar*>(rhs_bin_oper->get_left_operand());
    auto rhs_arr_idx =
        dynamic_cast<const Analyzer::Constant*>(rhs_bin_oper->get_right_operand());
    if (lhs_arr_cv && rhs_arr_cv && lhs_arr_idx && rhs_arr_idx &&
        ((lhs_arr_cv->get_type_info().is_array() &&
          lhs_arr_cv->get_type_info().get_subtype() == SQLTypes::kTEXT) ||
         (rhs_arr_cv->get_type_info().is_string() &&
          rhs_arr_cv->get_type_info().get_subtype() == SQLTypes::kTEXT))) {
      throw std::runtime_error(
          "Comparison between string array columns is not supported yet.");
    }
  }
}

void mark_comparison_columns_to_fetch(PlanState* plan_state,
                                      const Analyzer::Expr* lhs,
                                      const Analyzer::Expr* rhs) {
  if (!plan_state || !plan_state->allow_lazy_fetch_) {
    return;
  }
  AllColumnVarsVisitor column_visitor;
  std::set<const Analyzer::ColumnVar*> columns = column_visitor.visit(lhs);
  const auto rhs_columns = column_visitor.visit(rhs);
  columns.insert(rhs_columns.begin(), rhs_columns.end());
  for (const auto column : columns) {
    if (plan_state->isLazyFetchColumn(column)) {
      plan_state->addColumnToFetch(column->getColumnKey(), /*unmark_lazy_fetch=*/true);
    }
  }
}

}  // namespace

std::optional<CodeGenerator::DictPrefixEqInfo> CodeGenerator::getDictPrefixEqInfo(
    const Analyzer::BinOper* bin_oper) {
  const auto optype = bin_oper->get_optype();
  if (optype != kEQ || bin_oper->get_qualifier() != kONE) {
    return std::nullopt;
  }

  auto get_prefix_info =
      [&](const Analyzer::Expr* lhs,
          const Analyzer::Expr* rhs) -> std::optional<DictPrefixEqInfo> {
    const auto substring =
        dynamic_cast<const Analyzer::StringOper*>(extract_cast_arg(lhs));
    const auto literal = get_string_literal_value(rhs);
    if (!substring || !literal || substring->get_kind() != SqlStringOpKind::SUBSTRING ||
        substring->getArity() != 3) {
      return std::nullopt;
    }

    const auto source_arg = substring->getOwnArg(0);
    if (extract_cast_arg(source_arg.get()) != source_arg.get()) {
      return std::nullopt;
    }
    const auto source_col = dynamic_cast<const Analyzer::ColumnVar*>(source_arg.get());
    if (!source_col) {
      return std::nullopt;
    }
    const auto& source_ti = source_col->get_type_info();
    if (!source_ti.get_notnull() || !source_ti.is_dict_encoded_string()) {
      return std::nullopt;
    }

    const auto start_pos = get_int_literal_value(substring->getArg(1));
    const auto substring_len = get_int_literal_value(substring->getArg(2));
    if (!start_pos || !substring_len || *start_pos != 1 || *substring_len <= 0 ||
        static_cast<size_t>(*substring_len) != literal->size()) {
      return std::nullopt;
    }

    const auto sdp = executor()->getStringDictionaryProxy(
        source_ti.getStringDictKey(), executor()->getRowSetMemoryOwner(), true);
    CHECK(sdp);

    return DictPrefixEqInfo{
        source_arg,
        source_ti,
        source_col->getColumnKey(),
        source_col->get_rte_idx(),
        sdp->getLike<int64_t>(escape_like_prefix(*literal), false, false, '\\')};
  };

  if (auto prefix_info =
          get_prefix_info(bin_oper->get_left_operand(), bin_oper->get_right_operand())) {
    return prefix_info;
  }
  return get_prefix_info(bin_oper->get_right_operand(), bin_oper->get_left_operand());
}

llvm::Value* CodeGenerator::codegenDictPrefixInSet(const DictPrefixEqInfo& prefix_info,
                                                   std::vector<int64_t> matching_ids,
                                                   const CompilationOptions& co) {
  AUTOMATIC_IR_METADATA(cgen_state_);
  if (plan_state_ && plan_state_->allow_lazy_fetch_) {
    plan_state_->addColumnToFetch(prefix_info.source_col_key,
                                  /*unmark_lazy_fetch=*/true);
  }

  std::sort(matching_ids.begin(), matching_ids.end());
  matching_ids.erase(std::unique(matching_ids.begin(), matching_ids.end()),
                     matching_ids.end());
  if (matching_ids.empty()) {
    return llvm::ConstantInt::get(llvm::IntegerType::getInt1Ty(cgen_state_->context_),
                                  false);
  }

  const auto in_values = std::make_shared<Analyzer::InIntegerSet>(
      prefix_info.source_arg, matching_ids, prefix_info.source_ti.get_notnull());
  auto result_lvs = codegen(in_values.get(), true, co);
  CHECK_EQ(size_t(1), result_lvs.size());
  return result_lvs.front();
}

llvm::Value* CodeGenerator::codegenDictPrefixCmp(const Analyzer::BinOper* bin_oper,
                                                 const CompilationOptions& co) {
  if (auto prefix_info = getDictPrefixEqInfo(bin_oper)) {
    return codegenDictPrefixInSet(*prefix_info, std::move(prefix_info->matching_ids), co);
  }
  return nullptr;
}

llvm::Value* CodeGenerator::codegenCmp(const Analyzer::BinOper* bin_oper,
                                       const CompilationOptions& co) {
  AUTOMATIC_IR_METADATA(cgen_state_);
  const auto qualifier = bin_oper->get_qualifier();
  const auto lhs = bin_oper->get_left_operand();
  const auto rhs = bin_oper->get_right_operand();
  if (dynamic_cast<const Analyzer::ExpressionTuple*>(lhs)) {
    CHECK(dynamic_cast<const Analyzer::ExpressionTuple*>(rhs));
    const auto lowered = lower_multicol_compare(bin_oper);
    const auto lowered_lvs = codegen(lowered.get(), true, co);
    CHECK_EQ(size_t(1), lowered_lvs.size());
    return lowered_lvs.front();
  }
  const auto optype = bin_oper->get_optype();
  if (optype == kBW_EQ) {
    const auto bw_eq_oper = lower_bw_eq(bin_oper);
    return codegenLogical(bw_eq_oper.get(), co);
  }
  if (optype == kBBOX_INTERSECT) {
    return codegenBoundingBoxIntersect(optype,
                                       qualifier,
                                       bin_oper->get_own_left_operand(),
                                       bin_oper->get_own_right_operand(),
                                       co);
  }
  if (is_unnest(lhs) || is_unnest(rhs)) {
    throw std::runtime_error("Unnest not supported in comparisons");
  }
  if (g_enable_deferred_lazy_fetch) {
    mark_comparison_columns_to_fetch(plan_state_, lhs, rhs);
  }
  check_array_comp_cond(bin_oper);
  const auto& lhs_ti = lhs->get_type_info();
  const auto& rhs_ti = rhs->get_type_info();

  if (lhs_ti.is_array() || rhs_ti.is_array()) {
    if (qualifier == kONE) {
      throw std::runtime_error("Full array comparisons are not supported yet.");
    }
    if (lhs_ti.is_array()) {
      if (rhs_ti.is_array()) {
        throw std::runtime_error(
            "Array-to-array qualified comparisons are not supported.");
      }
      auto rhs_lvs = codegen(rhs, true, co);
      return codegenQualifierCmp(COMMUTE_COMPARISON(optype), qualifier, rhs_lvs, lhs, co);
    }
  }

  if (lhs_ti.is_string() && rhs_ti.is_string() &&
      !(IS_EQUIVALENCE(optype) || optype == kNE)) {
    auto cmp_str = codegenStrCmp(optype,
                                 qualifier,
                                 bin_oper->get_own_left_operand(),
                                 bin_oper->get_own_right_operand(),
                                 co);
    if (cmp_str) {
      return cmp_str;
    }
  }

  if (lhs_ti.is_decimal()) {
    auto cmp_decimal_const =
        codegenCmpDecimalConst(optype, qualifier, lhs, lhs_ti, rhs, co);
    if (cmp_decimal_const) {
      return cmp_decimal_const;
    }
  }
  if (g_enable_experimental_query_rewrites && lhs_ti.is_string() && rhs_ti.is_string() &&
      qualifier == kONE && IS_EQUIVALENCE(optype)) {
    auto prefix_cmp = codegenDictPrefixCmp(bin_oper, co);
    if (prefix_cmp) {
      return prefix_cmp;
    }
  }
  if ((optype == kEQ || optype == kNE) && qualifier == kONE && lhs_ti.is_string() &&
      rhs_ti.is_string() && executor_ && executor_->containsLeftDeepOuterJoin()) {
    if (auto* comparison = codegenOuterJoinTextEquality(bin_oper, co)) {
      return comparison;
    }
  }
  auto lhs_lvs = codegen(lhs, true, co);
  return codegenCmp(optype, qualifier, lhs_lvs, lhs_ti, rhs, co);
}

llvm::Value* CodeGenerator::codegenOuterJoinTextEquality(
    const Analyzer::BinOper* bin_oper,
    const CompilationOptions& co) {
  // Different dictionaries may have a decoding cast on each side. Normalize before
  // that cast, so each ID is decoded by its own dictionary.
  const auto column = [](const Analyzer::Expr* expr) {
    if (const auto* cast = dynamic_cast<const Analyzer::UOper*>(expr);
        cast && cast->get_optype() == kCAST &&
        cast->get_type_info().is_text_encoding_none()) {
      expr = cast->get_operand();
    }
    return dynamic_cast<const Analyzer::ColumnVar*>(expr);
  };
  const auto* stored_expr = bin_oper->get_left_operand();
  const auto* widened_expr = bin_oper->get_right_operand();
  auto* stored = column(stored_expr);
  auto* widened = column(widened_expr);
  if (!stored || !widened) {
    return nullptr;
  }
  if (!stored->get_type_info().get_notnull()) {
    std::swap(stored, widened);
    std::swap(stored_expr, widened_expr);
  }
  const auto& type = stored->get_type_info();
  if (!type.get_notnull() || widened->get_type_info().get_notnull() ||
      widened->get_rte_idx() <= 0 || !executor_->getStoredEmptyTextId(widened)) {
    return nullptr;
  }
  const auto id = executor_->getStoredEmptyTextId(stored);
  if (!id) {
    return nullptr;
  }
  plan_state_->addColumnToFetch(stored->getColumnKey());
  auto* value = codegen(stored, true, co).front();
  value = replaceStoredEmptyText(value, inline_fixed_encoding_null_val(type), *id, co);
  if (stored != stored_expr) {
    value = codegenCast(value, type, stored_expr->get_type_info(), false, co);
  }
  return codegenCmp(bin_oper->get_optype(),
                    kONE,
                    {value},
                    stored_expr->get_type_info(),
                    widened_expr,
                    co);
}

llvm::Value* CodeGenerator::codegenBoundingBoxIntersect(
    const SQLOps optype,
    const SQLQualifier qualifier,
    const std::shared_ptr<Analyzer::Expr> lhs,
    const std::shared_ptr<Analyzer::Expr> rhs,
    const CompilationOptions& co) {
  AUTOMATIC_IR_METADATA(cgen_state_);
  const auto lhs_ti = lhs->get_type_info();
  if (g_enable_bbox_intersect_hashjoin) {
    // failed to build a suitable hash table. short circuit the bounding box interesect
    // expression by always returning true. this will fall into the ST_Contains check,
    // which will do bounding box intersection before the heavier contains computation.
    VLOG(1) << "Failed to build bounding box intersect hash table, short circuiting "
               "bounding box intersect operator.";
    return llvm::ConstantInt::get(get_int_type(8, cgen_state_->context_), true);
  }
  // TODO(adb): we should never get here, but going to leave this in place for now since
  // it will likely be useful in factoring the bounds check out of ST_Contains
  CHECK(lhs_ti.is_geometry());

  if (lhs_ti.is_geometry()) {
    // only point in linestring/poly/mpoly is currently supported
    CHECK(lhs_ti.get_type() == kPOINT);
    const auto lhs_col = dynamic_cast<Analyzer::ColumnVar*>(lhs.get());
    CHECK(lhs_col);

    // Get the actual point data column descriptor
    auto lhs_column_key = lhs_col->getColumnKey();
    lhs_column_key.column_id = lhs_column_key.column_id + 1;
    const auto coords_cd = Catalog_Namespace::get_metadata_for_column(lhs_column_key);
    CHECK(coords_cd);

    std::vector<std::shared_ptr<Analyzer::Expr>> geoargs;
    geoargs.push_back(makeExpr<Analyzer::ColumnVar>(
        coords_cd->columnType,
        shared::ColumnKey{lhs_col->getTableKey(), coords_cd->columnId},
        lhs_col->get_rte_idx()));

    Datum input_compression;
    input_compression.intval =
        (lhs_ti.get_compression() == kENCODING_GEOINT && lhs_ti.get_comp_param() == 32)
            ? 1
            : 0;
    geoargs.push_back(makeExpr<Analyzer::Constant>(kINT, false, input_compression));
    Datum input_srid;
    input_srid.intval = lhs_ti.get_input_srid();
    geoargs.push_back(makeExpr<Analyzer::Constant>(kINT, false, input_srid));
    Datum output_srid;
    output_srid.intval = lhs_ti.get_output_srid();
    geoargs.push_back(makeExpr<Analyzer::Constant>(kINT, false, output_srid));

    const auto x_ptr_oper = makeExpr<Analyzer::FunctionOper>(
        SQLTypeInfo(kDOUBLE, true), "ST_X_Point", geoargs);
    const auto y_ptr_oper = makeExpr<Analyzer::FunctionOper>(
        SQLTypeInfo(kDOUBLE, true), "ST_Y_Point", geoargs);

    const auto rhs_ti = rhs->get_type_info();
    CHECK(IS_GEO_POLY(rhs_ti.get_type()));
    const auto rhs_col = dynamic_cast<Analyzer::ColumnVar*>(rhs.get());
    CHECK(rhs_col);

    auto rhs_column_key = rhs_col->getColumnKey();
    rhs_column_key.column_id =
        rhs_column_key.column_id + rhs_ti.get_physical_coord_cols() + 1;
    const auto poly_bounds_cd =
        Catalog_Namespace::get_metadata_for_column(rhs_column_key);
    CHECK(poly_bounds_cd);

    auto bbox_col_var = makeExpr<Analyzer::ColumnVar>(
        poly_bounds_cd->columnType,
        shared::ColumnKey{rhs_col->getTableKey(), poly_bounds_cd->columnId},
        rhs_col->get_rte_idx());

    const auto bbox_contains_func_oper =
        makeExpr<Analyzer::FunctionOper>(SQLTypeInfo(kBOOLEAN, false),
                                         "Point_Overlaps_Box",
                                         std::vector<std::shared_ptr<Analyzer::Expr>>{
                                             bbox_col_var, x_ptr_oper, y_ptr_oper});

    return codegenFunctionOper(bbox_contains_func_oper.get(), co);
  }

  CHECK(false) << "Unsupported type for bounding box intersect operator: "
               << lhs_ti.get_type_name();
  return nullptr;
}

llvm::Value* CodeGenerator::codegenStrCmp(const SQLOps optype,
                                          const SQLQualifier qualifier,
                                          const std::shared_ptr<Analyzer::Expr> lhs,
                                          const std::shared_ptr<Analyzer::Expr> rhs,
                                          const CompilationOptions& co) {
  AUTOMATIC_IR_METADATA(cgen_state_);
  const auto lhs_ti = lhs->get_type_info();
  const auto rhs_ti = rhs->get_type_info();

  CHECK(lhs_ti.is_string());
  CHECK(rhs_ti.is_string());

  const auto null_check_suffix = get_null_check_suffix(lhs_ti, rhs_ti);
  if (lhs_ti.get_compression() == kENCODING_DICT &&
      rhs_ti.get_compression() == kENCODING_DICT) {
    if (lhs_ti.getStringDictKey() == rhs_ti.getStringDictKey()) {
      // Both operands share a dictionary
      // check if query is trying to compare a column against literal
      auto ir = codegenDictStrCmp(lhs, rhs, optype, co);
      if (ir) {
        return ir;
      }
    } else {
      // Both operands don't share a dictionary
      return nullptr;
    }
  }
  return nullptr;
}

llvm::Value* CodeGenerator::codegenCmpDecimalConst(const SQLOps optype,
                                                   const SQLQualifier qualifier,
                                                   const Analyzer::Expr* lhs,
                                                   const SQLTypeInfo& lhs_ti,
                                                   const Analyzer::Expr* rhs,
                                                   const CompilationOptions& co) {
  AUTOMATIC_IR_METADATA(cgen_state_);
  auto u_oper = dynamic_cast<const Analyzer::UOper*>(lhs);
  if (!u_oper || u_oper->get_optype() != kCAST) {
    return nullptr;
  }
  auto rhs_constant = dynamic_cast<const Analyzer::Constant*>(rhs);
  if (!rhs_constant) {
    return nullptr;
  }
  const auto operand = u_oper->get_operand();
  const auto& operand_ti = operand->get_type_info();
  if (operand_ti.is_decimal() && operand_ti.get_scale() < lhs_ti.get_scale()) {
    // lhs decimal type has smaller scale
  } else if (operand_ti.is_integer() && 0 < lhs_ti.get_scale()) {
    // lhs is integer, no need to scale it all the way up to the cmp expr scale
  } else {
    return nullptr;
  }

  auto scale_diff = lhs_ti.get_scale() - operand_ti.get_scale() - 1;
  int64_t bigintval = rhs_constant->get_constval().bigintval;
  bool negative = false;
  if (bigintval < 0) {
    negative = true;
    bigintval = -bigintval;
  }
  int64_t truncated_decimal = bigintval / exp_to_scale(scale_diff);
  int64_t decimal_tail = bigintval % exp_to_scale(scale_diff);
  if (truncated_decimal % 10 == 0 && decimal_tail > 0) {
    truncated_decimal += 1;
  }
  SQLTypeInfo new_ti = SQLTypeInfo(kDECIMAL,
                                   sql_constants::kMaxRepresentableNumericPrecision,
                                   lhs_ti.get_scale() - scale_diff,
                                   operand_ti.get_notnull());
  if (negative) {
    truncated_decimal = -truncated_decimal;
  }
  Datum d;
  d.bigintval = truncated_decimal;
  const auto new_rhs_lit =
      makeExpr<Analyzer::Constant>(new_ti, rhs_constant->get_is_null(), d);
  const auto operand_lv = codegen(operand, true, co).front();
  const auto lhs_lv = codegenCast(operand_lv, operand_ti, new_ti, false, co);
  return codegenCmp(optype, qualifier, {lhs_lv}, new_ti, new_rhs_lit.get(), co);
}

namespace {
void unpack_none_encoded_string(CgenState* cgen_state, std::vector<llvm::Value*>& lvs) {
  if (lvs.size() != 3) {
    CHECK_EQ(size_t(1), lvs.size());
    auto* struct_val = lvs[0];
    if (struct_val->getType()->isPointerTy()) {
      // Buffer-returning FunctionOper results arrive as a pointer to the
      // {ptr,size,is_null} struct; extractvalue needs the loaded aggregate.
      struct_val = cgen_state->ir_builder_.CreateLoad(
          struct_val->getType()->getPointerElementType(), struct_val);
    }
    lvs.push_back(cgen_state->ir_builder_.CreateExtractValue(struct_val, 0));
    lvs.push_back(cgen_state->ir_builder_.CreateExtractValue(struct_val, 1));
    lvs.back() = cgen_state->ir_builder_.CreateTrunc(
        lvs.back(), llvm::Type::getInt32Ty(cgen_state->context_));
  }
  CHECK_EQ(lvs.size(), size_t(3));
}
void unpack_dict_encoded_string(CgenState* cgen_state,
                                Executor* executor,
                                SQLTypeInfo const ti,
                                llvm::StructType* string_view_struct_type,
                                std::vector<llvm::Value*>& lvs) {
  const auto sdp_ptr = reinterpret_cast<int64_t>(executor->getStringDictionaryProxy(
      ti.getStringDictKey(), executor->getRowSetMemoryOwner(), true));
  const auto sv = cgen_state->emitExternalCall(
      "string_decompress", string_view_struct_type, {lvs[0], cgen_state->llInt(sdp_ptr)});
  lvs.push_back(cgen_state->ir_builder_.CreateExtractValue(sv, 0));
  lvs.push_back(cgen_state->ir_builder_.CreateExtractValue(sv, 1));
  lvs.back() = cgen_state->ir_builder_.CreateTrunc(
      lvs.back(), llvm::Type::getInt32Ty(cgen_state->context_));
}
}  // namespace

llvm::Value* CodeGenerator::codegenCmp(const SQLOps optype,
                                       const SQLQualifier qualifier,
                                       std::vector<llvm::Value*> lhs_lvs,
                                       const SQLTypeInfo& lhs_ti,
                                       const Analyzer::Expr* rhs,
                                       const CompilationOptions& co) {
  AUTOMATIC_IR_METADATA(cgen_state_);
  CHECK(IS_COMPARISON(optype));
  const auto& rhs_ti = rhs->get_type_info();
  if (rhs_ti.is_array()) {
    return codegenQualifierCmp(optype, qualifier, lhs_lvs, rhs, co);
  }
  auto rhs_lvs = codegen(rhs, true, co);
  CHECK_EQ(kONE, qualifier);
  auto lhs_cmp_ti = lhs_ti;
  auto rhs_cmp_ti = rhs_ti;
  if (lhs_ti.is_integer() && rhs_ti.is_integer() &&
      lhs_ti.get_type() != rhs_ti.get_type()) {
    const auto common_bit_width = std::max(get_bit_width(lhs_ti), get_bit_width(rhs_ti));
    lhs_cmp_ti =
        SQLTypeInfo(integer_type_for_bit_width(common_bit_width), lhs_ti.get_notnull());
    rhs_cmp_ti =
        SQLTypeInfo(integer_type_for_bit_width(common_bit_width), rhs_ti.get_notnull());
    lhs_lvs.front() = codegenCastBetweenIntTypes(lhs_lvs.front(), lhs_ti, lhs_cmp_ti);
    rhs_lvs.front() = codegenCastBetweenIntTypes(rhs_lvs.front(), rhs_ti, rhs_cmp_ti);
  }
  if (optype == kBBOX_INTERSECT) {
    CHECK(lhs_cmp_ti.is_geometry());
    CHECK(rhs_cmp_ti.is_array() ||
          rhs_cmp_ti.is_geometry());  // allow geo col or bounds col to pass
  } else {
    CHECK((lhs_cmp_ti.get_type() == rhs_cmp_ti.get_type()) ||
          (lhs_cmp_ti.is_string() && rhs_cmp_ti.is_string()))
        << "lhs type: " << lhs_cmp_ti.get_type_name()
        << ", rhs type: " << rhs_cmp_ti.get_type_name()
        << ", rhs expr: " << rhs->toString();
  }
  const auto null_check_suffix = get_null_check_suffix(lhs_cmp_ti, rhs_cmp_ti);
  if (lhs_cmp_ti.is_integer() || lhs_cmp_ti.is_decimal() || lhs_cmp_ti.is_time() ||
      lhs_cmp_ti.is_boolean() || lhs_cmp_ti.is_string() || lhs_cmp_ti.is_timeinterval()) {
    if (lhs_cmp_ti.is_string()) {
      CHECK(rhs_cmp_ti.is_string());
      // we sync two string col's encoding scheme
      // if one of them is dict-encoded before reaching here,
      // i.e., call `codegenCastNonStringToString` or `codegenCastFromString`
      bool unpack_strings = true;
      const auto unpack_string = [this](const SQLTypeInfo& ti,
                                        std::vector<llvm::Value*>& lvs,
                                        llvm::StructType* string_view_struct_type) {
        if (ti.get_compression() == kENCODING_NONE) {
          unpack_none_encoded_string(cgen_state_, lvs);
        } else if (ti.get_compression() == kENCODING_DICT) {
          unpack_dict_encoded_string(
              cgen_state_, executor_, ti, string_view_struct_type, lvs);
        } else {
          CHECK(false) << "Unsupported string compression: " << ti.get_compression();
        }
      };
      if (lhs_cmp_ti.get_compression() != rhs_cmp_ti.get_compression()) {
        auto sv_struct_type_lv = createStringViewStructType();
        unpack_string(lhs_cmp_ti, lhs_lvs, sv_struct_type_lv);
        unpack_string(rhs_cmp_ti, rhs_lvs, sv_struct_type_lv);
      } else if (lhs_cmp_ti.get_compression() == kENCODING_NONE) {
        unpack_none_encoded_string(cgen_state_, lhs_lvs);
        unpack_none_encoded_string(cgen_state_, rhs_lvs);
      } else if (lhs_cmp_ti.get_compression() == kENCODING_DICT) {
        if ((IS_EQUIVALENCE(optype) || optype == kNE) &&
            lhs_cmp_ti.getStringDictKey() == rhs_cmp_ti.getStringDictKey()) {
          // Same-dictionary equality can compare encoded ids directly.
          unpack_strings = false;
        } else {
          auto sv_struct_type_lv = createStringViewStructType();
          unpack_dict_encoded_string(
              cgen_state_, executor_, lhs_cmp_ti, sv_struct_type_lv, lhs_lvs);
          unpack_dict_encoded_string(
              cgen_state_, executor_, rhs_cmp_ti, sv_struct_type_lv, rhs_lvs);
        }
      }
      if (unpack_strings) {
        // we directly compare two unpacked (i.e., raw) strings
        std::vector<llvm::Value*> str_cmp_args{
            lhs_lvs[1], lhs_lvs[2], rhs_lvs[1], rhs_lvs[2]};
        if (!null_check_suffix.empty()) {
          str_cmp_args.push_back(
              cgen_state_->inlineIntNull(SQLTypeInfo(kBOOLEAN, false)));
        }
        return cgen_state_->emitCall(
            string_cmp_func(optype) + (null_check_suffix.empty() ? "" : "_nullable"),
            str_cmp_args);
      }
    }

    if (lhs_cmp_ti.is_boolean() && rhs_cmp_ti.is_boolean()) {
      auto& lhs_lv = lhs_lvs.front();
      auto& rhs_lv = rhs_lvs.front();
      CHECK(lhs_lv->getType()->isIntegerTy());
      CHECK(rhs_lv->getType()->isIntegerTy());
      if (lhs_lv->getType()->getIntegerBitWidth() <
          rhs_lv->getType()->getIntegerBitWidth()) {
        lhs_lv =
            cgen_state_->castToTypeIn(lhs_lv, rhs_lv->getType()->getIntegerBitWidth());
      } else {
        rhs_lv =
            cgen_state_->castToTypeIn(rhs_lv, lhs_lv->getType()->getIntegerBitWidth());
      }
    }

    return null_check_suffix.empty()
               ? cgen_state_->ir_builder_.CreateICmp(
                     llvm_icmp_pred(optype), lhs_lvs.front(), rhs_lvs.front())
               : cgen_state_->emitCall(
                     icmp_name(optype) + "_" + numeric_type_name(lhs_cmp_ti) +
                         null_check_suffix,
                     {lhs_lvs.front(),
                      rhs_lvs.front(),
                      cgen_state_->llInt(inline_int_null_val(lhs_cmp_ti)),
                      cgen_state_->inlineIntNull(SQLTypeInfo(kBOOLEAN, false))});
  }
  if (lhs_cmp_ti.get_type() == kFLOAT || lhs_cmp_ti.get_type() == kDOUBLE) {
    return null_check_suffix.empty()
               ? cgen_state_->ir_builder_.CreateFCmp(
                     llvm_fcmp_pred(optype), lhs_lvs.front(), rhs_lvs.front())
               : cgen_state_->emitCall(
                     icmp_name(optype) + "_" + numeric_type_name(lhs_cmp_ti) +
                         null_check_suffix,
                     {lhs_lvs.front(),
                      rhs_lvs.front(),
                      lhs_cmp_ti.get_type() == kFLOAT ? cgen_state_->llFp(NULL_FLOAT)
                                                      : cgen_state_->llFp(NULL_DOUBLE),
                      cgen_state_->inlineIntNull(SQLTypeInfo(kBOOLEAN, false))});
  }
  CHECK(false);
  return nullptr;
}

llvm::Value* CodeGenerator::codegenQualifierCmp(const SQLOps optype,
                                                const SQLQualifier qualifier,
                                                std::vector<llvm::Value*> lhs_lvs,
                                                const Analyzer::Expr* rhs,
                                                const CompilationOptions& co) {
  AUTOMATIC_IR_METADATA(cgen_state_);
  const auto& rhs_ti = rhs->get_type_info();
  const Analyzer::Expr* arr_expr{rhs};
  if (dynamic_cast<const Analyzer::UOper*>(rhs)) {
    const auto cast_arr = static_cast<const Analyzer::UOper*>(rhs);
    CHECK_EQ(kCAST, cast_arr->get_optype());
    arr_expr = cast_arr->get_operand();
  }
  const auto& arr_ti = arr_expr->get_type_info();
  const auto& elem_ti = arr_ti.get_elem_type();
  auto rhs_lvs = codegen(arr_expr, true, co);
  CHECK_NE(kONE, qualifier);
  std::string fname{std::string("array_") + (qualifier == kANY ? "any" : "all") + "_" +
                    icmp_arr_name(optype)};
  const auto& target_ti = rhs_ti.get_elem_type();
  const bool is_real_string{target_ti.is_string() &&
                            target_ti.get_compression() != kENCODING_DICT};
  if (is_real_string) {
    if (g_enable_watchdog) {
      throw WatchdogException(
          "Comparison between a dictionary-encoded and a none-encoded string would be "
          "slow");
    }
    if (co.device_type == ExecutorDeviceType::GPU) {
      throw QueryMustRunOnCpu();
    }
    CHECK_EQ(kENCODING_NONE, target_ti.get_compression());
    fname += "_str";
  }
  if (elem_ti.is_integer() || elem_ti.is_boolean() || elem_ti.is_string() ||
      elem_ti.is_decimal()) {
    fname += ("_" + numeric_type_name(elem_ti));
  } else {
    CHECK(elem_ti.is_fp());
    fname += elem_ti.get_type() == kDOUBLE ? "_double" : "_float";
  }
  if (is_real_string) {
    CHECK_EQ(size_t(3), lhs_lvs.size());
    return cgen_state_->emitExternalCall(
        fname,
        get_int_type(1, cgen_state_->context_),
        {rhs_lvs.front(),
         posArg(arr_expr),
         lhs_lvs[1],
         lhs_lvs[2],
         cgen_state_->llInt(int64_t(executor()->getStringDictionaryProxy(
             elem_ti.getStringDictKey(), executor()->getRowSetMemoryOwner(), true))),
         cgen_state_->inlineIntNull(elem_ti)});
  }
  if (target_ti.is_integer() || target_ti.is_boolean() || target_ti.is_string() ||
      target_ti.is_decimal()) {
    fname += ("_" + numeric_type_name(target_ti));
  } else {
    CHECK(target_ti.is_fp());
    fname += target_ti.get_type() == kDOUBLE ? "_double" : "_float";
  }
  return cgen_state_->emitExternalCall(
      fname,
      get_int_type(1, cgen_state_->context_),
      {rhs_lvs.front(),
       posArg(arr_expr),
       lhs_lvs.front(),
       elem_ti.is_fp() ? static_cast<llvm::Value*>(cgen_state_->inlineFpNull(elem_ti))
                       : static_cast<llvm::Value*>(cgen_state_->inlineIntNull(elem_ti))});
}
