/*
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file    TargetInfo.h
 * @brief
 *
 */

#ifndef QUERYENGINE_TARGETINFO_H
#define QUERYENGINE_TARGETINFO_H

#include "Analyzer/Analyzer.h"
#include "misc.h"
#include "sqldefs.h"
#include "sqltypes.h"

inline const Analyzer::AggExpr* cast_to_agg_expr(const Analyzer::Expr* target_expr) {
  return dynamic_cast<const Analyzer::AggExpr*>(target_expr);
}

inline const Analyzer::AggExpr* cast_to_agg_expr(
    const std::shared_ptr<Analyzer::Expr> target_expr) {
  return dynamic_cast<const Analyzer::AggExpr*>(target_expr.get());
}

inline bool target_expr_has_varlen_projection(const Analyzer::Expr* target_expr) {
  return !(dynamic_cast<const Analyzer::GeoExpr*>(target_expr) == nullptr);
}

inline bool target_expr_has_varlen_projection(
    const std::shared_ptr<Analyzer::Expr> target_expr) {
  return !(dynamic_cast<const Analyzer::GeoExpr*>(target_expr.get()) == nullptr);
}

// The SQL precision alone does not identify the physical result layout.
enum class WideDecimalLayout : uint8_t { None, Value128, Sum256, Min256, Max256, Avg256 };

inline constexpr bool is_wide_decimal_aggregate(const WideDecimalLayout layout) {
  return layout == WideDecimalLayout::Sum256 || layout == WideDecimalLayout::Min256 ||
         layout == WideDecimalLayout::Max256 || layout == WideDecimalLayout::Avg256;
}

inline constexpr size_t wide_decimal_slot_count(const WideDecimalLayout layout) {
  return layout == WideDecimalLayout::Value128 ? 3
         : is_wide_decimal_aggregate(layout)   ? 5
                                               : 0;
}

struct TargetInfo {
  bool is_agg;
  SQLAgg agg_kind;
  SQLTypeInfo sql_type;
  SQLTypeInfo agg_arg_type;
  bool skip_null_val;
  bool is_distinct;
  bool is_varlen_projection;
  WideDecimalLayout wide_decimal_layout{WideDecimalLayout::None};
  int wide_decimal_source_scale{-1};  // -1 uses sql_type's scale.
  bool is_stored_notnull_dictionary{false};
#ifndef __CUDACC__
 public:
  inline std::string toString() const {
    auto result = std::string("TargetInfo(");
    result += "is_agg=" + std::string(is_agg ? "true" : "false") + ", ";
    if (is_agg) {
      result += "agg_kind=" + ::toString(agg_kind) + ", ";
    }
    result += "sql_type=" + sql_type.to_string() + ", ";
    if (is_agg) {
      result += "agg_arg_type=" + agg_arg_type.to_string() + ", ";
    }
    result += "skip_null_val=" + std::string(skip_null_val ? "true" : "false") + ", ";
    result += "is_distinct=" + std::string(is_distinct ? "true" : "false") + ", ";
    result +=
        "is_varlen_projection=" + std::string(is_varlen_projection ? "true" : "false") +
        (wide_decimal_layout == WideDecimalLayout::None
             ? ""
             : ", wide_decimal_slots=" +
                   std::to_string(wide_decimal_slot_count(wide_decimal_layout)) +
                   ", wide_decimal_source_scale=" +
                   std::to_string(wide_decimal_source_scale)) +
        ")";
    return result;
  }
#endif
};

/**
 * Returns true if the aggregate function always returns a value in the domain of the
 * argument. Returns false otherwise.
 */
inline bool is_agg_domain_range_equivalent(const SQLAgg agg_kind) {
  return shared::is_any<kMIN, kMAX, kSINGLE_VALUE, kSAMPLE, kMODE, kCOUNT_IF>(agg_kind);
}

namespace target_info {
TargetInfo get_target_info_impl(const Analyzer::Expr* target_expr,
                                const bool bigint_count);
}

inline TargetInfo get_target_info(const Analyzer::Expr* target_expr,
                                  const bool bigint_count) {
  return target_info::get_target_info_impl(target_expr, bigint_count);
}

inline TargetInfo get_target_info(const std::shared_ptr<Analyzer::Expr> target_expr,
                                  const bool bigint_count) {
  return target_info::get_target_info_impl(target_expr.get(), bigint_count);
}

inline bool is_distinct_target(const TargetInfo& target_info) {
  return target_info.is_distinct || target_info.agg_kind == kAPPROX_COUNT_DISTINCT;
}

inline bool takes_float_argument(const TargetInfo& target_info) {
  return target_info.is_agg && target_info.agg_arg_type.get_type() == kFLOAT &&
         shared::is_any<kAVG, kSUM, kSUM_IF, kMIN, kMAX, kSINGLE_VALUE, kMODE>(
             target_info.agg_kind);
}

#endif  // QUERYENGINE_TARGETINFO_H
