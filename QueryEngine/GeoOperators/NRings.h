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
    // avoid crash pending proper fix
    // CHECK(col_var);
    if (!col_var) {
      throw std::runtime_error("ST_NRings unsupported for input type");
    }

    const auto& geo_ti = col_var->get_type_info();
    CHECK(geo_ti.is_geometry());
    is_nullable_ = !geo_ti.get_notnull();

    if (geo_ti.usesFlatBuffer()) {
      // flatbuffer-backed operand: the ring sizes component is decoded from
      // slot 1 of the single flatbuffer lv, no physical column rewrite
      return operand;
    }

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
        dynamic_cast<const Analyzer::GeoBinOper*>(operand_expr)) {
      // Computed POLYGON result: {coords, coords_size, ring_sizes,
      // ring_sizes_size} — ring count is ring_sizes_size / 4. The raw size
      // lv doubles as the null probe (NULL_INT when the input is null).
      if (arg_lvs.size() != size_t(4)) {
        throw std::runtime_error("ST_NRings unsupported for input type");
      }
      auto const ring_sz_lv = arg_lvs[3];
      auto num_rings_lv = cgen_state->ir_builder_.CreateZExtOrTrunc(
          cgen_state->ir_builder_.CreateUDiv(
              ring_sz_lv, llvm::ConstantInt::get(ring_sz_lv->getType(), 4)),
          get_int_type(32, cgen_state->context_));
      return std::make_tuple(std::vector<llvm::Value*>{num_rings_lv}, ring_sz_lv);
    }

    CHECK_EQ(arg_lvs.size(), size_t(1));
    auto& argument_lv = arg_lvs.front();
    std::string fn_name("array_size");

    const bool is_nullable = isNullable();

    if (auto col_var = dynamic_cast<const Analyzer::ColumnVar*>(getOperand(0));
        col_var && col_var->get_type_info().usesFlatBuffer()) {
      // ring sizes component lives at slot 1 of the flatbuffer (int32 elems)
      std::vector<llvm::Value*> fb_sz_args{argument_lv,
                                           pos_lvs.front(),
                                           cgen_state->llInt(int64_t(1)),
                                           cgen_state->llInt(2)};
      if (is_nullable) {
        fn_name = "flatbuffer_geo_size_nullable";
        fb_sz_args.push_back(cgen_state->inlineIntNull(getTypeInfo()));
      } else {
        fn_name = "flatbuffer_geo_size";
      }
      const auto total_num_rings_lv = cgen_state->emitExternalCall(
          fn_name, get_int_type(32, cgen_state->context_), fb_sz_args);
      return std::make_tuple(std::vector<llvm::Value*>{total_num_rings_lv},
                             total_num_rings_lv);
    }

    const auto& elem_ti = getOperand(0)->get_type_info().get_elem_type();
    std::vector<llvm::Value*> array_size_args{
        argument_lv,
        pos_lvs.front(),
        cgen_state->llInt(log2_bytes(elem_ti.get_logical_size()))};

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
