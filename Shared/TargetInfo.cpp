/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "TargetInfo.h"

namespace {
bool is_wide_product(const Analyzer::Expr* expr) {
  const auto* bin = dynamic_cast<const Analyzer::BinOper*>(expr);
  return bin && bin->get_optype() == kWIDE_DECIMAL_PRODUCT;
}
}  // namespace

namespace target_info {
TargetInfo get_target_info_impl(const Analyzer::Expr* target_expr,
                                const bool bigint_count) {
  const auto agg_expr = cast_to_agg_expr(target_expr);
  bool notnull = target_expr->get_type_info().get_notnull();
  if (!agg_expr) {
    const bool is_varlen_projection = target_expr_has_varlen_projection(target_expr);
    auto target_ti = target_expr ? get_logical_type_info(target_expr->get_type_info())
                                 : SQLTypeInfo(kBIGINT, notnull);
    return {false,
            kMIN,
            target_ti,
            SQLTypeInfo(kNULLT, false),
            false,
            false,
            is_varlen_projection,
            is_wide_product(target_expr) ? WideDecimalLayout::Value128
                                         : WideDecimalLayout::None};
  }
  const auto agg_type = agg_expr->get_aggtype();
  const auto agg_arg = agg_expr->get_arg();
  if (!agg_arg) {
    CHECK_EQ(kCOUNT, agg_type);
    CHECK(!agg_expr->get_is_distinct());
    return {true,
            kCOUNT,
            SQLTypeInfo(bigint_count ? kBIGINT : kINT, notnull),
            SQLTypeInfo(kNULLT, false),
            false,
            false,
            false};
  }

  const auto& agg_arg_ti = agg_arg->get_type_info();
  bool is_distinct{false};
  if (agg_expr->get_aggtype() == kCOUNT) {
    is_distinct = agg_expr->get_is_distinct();
  }

  if (agg_type == kAVG) {
    if (!agg_expr->get_is_distinct() &&
        Analyzer::BinOper::is_wide_decimal_aggregate_arg(agg_arg)) {
      return {true,
              kAVG,
              SQLTypeInfo(kDOUBLE, false),
              agg_arg_ti,
              !agg_arg_ti.get_notnull(),
              false,
              false,
              WideDecimalLayout::Avg256,
              agg_arg_ti.get_scale()};
    }
    // Upcast the target type for AVG, so that the integer argument does not overflow the
    // sum
    return {true,
            agg_expr->get_aggtype(),
            agg_arg_ti.is_integer() ? SQLTypeInfo(kBIGINT, agg_arg_ti.get_notnull())
                                    : agg_arg_ti,
            agg_arg_ti,
            !agg_arg_ti.get_notnull(),
            is_distinct,
            false};
  }

  const bool count_varlen_without_distinct =
      agg_type == kCOUNT && !is_distinct && agg_arg_ti.is_varlen();
  auto wide_layout = WideDecimalLayout::None;
  if (((agg_type == kSUM && !agg_expr->get_is_distinct()) ||
       shared::is_any<kMIN, kMAX>(agg_type)) &&
      Analyzer::BinOper::is_wide_decimal_aggregate_arg(agg_arg)) {
    wide_layout = agg_type == kSUM   ? WideDecimalLayout::Sum256
                  : agg_type == kMIN ? WideDecimalLayout::Min256
                                     : WideDecimalLayout::Max256;
  }
  return {true,
          agg_expr->get_aggtype(),
          shared::is_any<kCOUNT, kCOUNT_IF>(agg_type)
              ? SQLTypeInfo((is_distinct || bigint_count) ? kBIGINT : kINT, notnull)
              : agg_expr->get_type_info(),
          agg_arg_ti,
          count_varlen_without_distinct ? false : !agg_arg_ti.get_notnull(),
          is_distinct,
          false,
          wide_layout,
          wide_layout != WideDecimalLayout::None ? agg_arg_ti.get_scale() : -1};
}
}  // namespace target_info
