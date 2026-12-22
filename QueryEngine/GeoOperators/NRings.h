/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "QueryEngine/GeoOperators/Codegen.h"

namespace spatial_type {

class NRings : public Codegen {
 public:
  NRings(const Analyzer::GeoOperator* geo_operator) : Codegen(geo_operator) {}

  size_t size() const final { return 1; }

  SQLTypeInfo getNullType() const final { return SQLTypeInfo(kINT); }

  const Analyzer::Expr* getOperand(const size_t index) final {
    CHECK_EQ(index, size_t(0));
    if (operand_owned_) {
      return operand_owned_.get();
    }

    const auto operand = operator_->getOperand(0);
    auto col_var = dynamic_cast<const Analyzer::ColumnVar*>(operand);
    if (!col_var) {
      // Computed-geometry operand (GeoUOper/GeoBinOper/GeoH3Oper result): the
      // operand codegens its own component buffers — no physical column
      // rewrite is needed.
      const auto is_computed_geo =
          dynamic_cast<const Analyzer::GeoUOper*>(operand) ||
          dynamic_cast<const Analyzer::GeoBinOper*>(operand) ||
          dynamic_cast<const Analyzer::GeoH3Oper*>(operand);
      if (!is_computed_geo) {
        throw std::runtime_error("ST_NRings unsupported for input type");
      }
      is_nullable_ = !operand->get_type_info().get_notnull();
      return operand;
    }

    const auto& geo_ti = col_var->get_type_info();
    CHECK(geo_ti.is_geometry());
    is_nullable_ = !geo_ti.get_notnull();

    // create a new operand which is just the ring sizes and codegen it
    auto column_key = col_var->getColumnKey();
    column_key.column_id = column_key.column_id + 2;  // + 2 for ring sizes
    const auto ring_sizes_cd = get_column_descriptor(column_key);
    CHECK(ring_sizes_cd);

    operand_owned_ = std::make_unique<Analyzer::ColumnVar>(
        ring_sizes_cd->columnType, column_key, col_var->get_rte_idx());
    return operand_owned_.get();
  }

  // returns arguments lvs and null lv
  std::tuple<std::vector<llvm::Value*>, llvm::Value*> codegenLoads(
      const std::vector<llvm::Value*>& arg_lvs,
      const std::vector<llvm::Value*>& pos_lvs,
      CgenState* cgen_state) final {
    CHECK_EQ(pos_lvs.size(), size());

    auto const operand_expr = getOperand(0);
    if (dynamic_cast<const Analyzer::GeoUOper*>(operand_expr) ||
        dynamic_cast<const Analyzer::GeoBinOper*>(operand_expr) ||
        dynamic_cast<const Analyzer::GeoH3Oper*>(operand_expr)) {
      // Computed result: {coords, coords_size, ring_sizes, ring_sizes_size,
      // ...} — the meta size lvs from fromWkb() are element counts (not
      // bytes), so ring_sizes_size IS the ring count for POLY and MPOLY.
      // The coords ptr doubles as the null probe (nullptr when the input
      // is null).
      if (arg_lvs.size() < size_t(4)) {
        throw std::runtime_error("ST_NRings unsupported for input type");
      }
      auto num_rings_lv = cgen_state->ir_builder_.CreateZExtOrTrunc(
          arg_lvs[3], get_int_type(32, cgen_state->context_));
      const auto coords_ty =
          llvm::dyn_cast<llvm::PointerType>(arg_lvs.front()->getType());
      CHECK(coords_ty);
      auto coords_null_lv = cgen_state->ir_builder_.CreateICmpEQ(
          arg_lvs.front(), llvm::ConstantPointerNull::get(coords_ty));
      auto result_lv = cgen_state->ir_builder_.CreateSelect(
          coords_null_lv, cgen_state->inlineIntNull(getTypeInfo()), num_rings_lv);
      // The result itself doubles as the null probe — NULL_INT exactly when
      // coords was null.
      return std::make_tuple(std::vector<llvm::Value*>{result_lv}, result_lv);
    }

    CHECK_EQ(arg_lvs.size(), size_t(1));
    auto& argument_lv = arg_lvs.front();
    std::string fn_name("array_size");

    const auto& elem_ti = getOperand(0)->get_type_info().get_elem_type();
    std::vector<llvm::Value*> array_size_args{
        argument_lv,
        pos_lvs.front(),
        cgen_state->llInt(log2_bytes(elem_ti.get_logical_size()))};

    const bool is_nullable = isNullable();

    if (is_nullable) {
      fn_name += "_nullable";
      array_size_args.push_back(cgen_state->inlineIntNull(getTypeInfo()));
    }
    const auto total_num_rings_lv = cgen_state->emitExternalCall(
        fn_name, get_int_type(32, cgen_state->context_), array_size_args);
    return std::make_tuple(std::vector<llvm::Value*>{total_num_rings_lv},
                           total_num_rings_lv);
  }

  std::vector<llvm::Value*> codegen(const std::vector<llvm::Value*>& args,
                                    CodeGenerator::NullCheckCodegen* nullcheck_codegen,
                                    CgenState* cgen_state,
                                    const CompilationOptions& co) final {
    CHECK_EQ(args.size(), size_t(1));
    if (isNullable()) {
      CHECK(nullcheck_codegen);
      return {nullcheck_codegen->finalize(cgen_state->inlineIntNull(getTypeInfo()),
                                          args.front())};
    }
    return {args.front()};
  }

 protected:
  std::unique_ptr<Analyzer::ColumnVar> operand_owned_;
};

}  // namespace spatial_type
