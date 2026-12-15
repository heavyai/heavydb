/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "QueryEngine/GeoOperators/Codegen.h"

namespace spatial_type {

class NumGeometries : public Codegen {
 public:
  NumGeometries(const Analyzer::GeoOperator* geo_operator) : Codegen(geo_operator) {}

  size_t size() const final { return 1; }

  SQLTypeInfo getNullType() const final { return SQLTypeInfo(kINT); }

  const SQLTypeInfo getOperandTypeInfo(const size_t index) {
    CHECK_EQ(index, size_t(0));
    const auto operand = operator_->getOperand(0);
    auto col_var = dynamic_cast<const Analyzer::ColumnVar*>(operand);
    if (!col_var) {
      throw std::runtime_error(getName() +
                               " requires a geo column as its input argument.");
    }
    return col_var->get_type_info();
  }

  const Analyzer::Expr* getOperand(const size_t index) final {
    CHECK_EQ(index, size_t(0));
    if (operand_owned_) {
      return operand_owned_.get();
    }

    const auto operand = operator_->getOperand(0);
    auto col_var = dynamic_cast<const Analyzer::ColumnVar*>(operand);
    if (!col_var) {
      throw std::runtime_error(getName() +
                               " requires a geo column as its input argument.");
    }

    const auto& geo_ti = col_var->get_type_info();
    if (!geo_ti.is_geometry()) {
      throw std::runtime_error(getName() +
                               " requires a geo column as its input argument.");
    }
    is_nullable_ = !geo_ti.get_notnull();

    if (geo_ti.usesFlatBuffer()) {
      // flatbuffer-backed operand: the counted component is decoded from a
      // slot of the single flatbuffer lv, no physical column rewrite
      return operand;
    }

    auto const geo_type = geo_ti.get_type();
    int column_offset{};
    switch (geo_type) {
      case kMULTIPOLYGON:
        column_offset = 3;  // poly_rings
        break;
      case kMULTILINESTRING:
        column_offset = 2;  // ring_sizes
        break;
      case kMULTIPOINT:
        column_offset = 1;  // points
        break;
      case kPOINT:
      case kLINESTRING:
      case kPOLYGON:
        column_offset = 1;  // nothing to count, but allow through
        break;
      default:
        UNREACHABLE();
    }

    // create a new operand which is just the column to count, and codegen it
    const auto column_id = col_var->getColumnKey().column_id + column_offset;
    shared::ColumnKey column_key{col_var->getTableKey(), column_id};
    const auto cd = get_column_descriptor(column_key);
    CHECK(cd);

    operand_owned_ = std::make_unique<Analyzer::ColumnVar>(
        cd->columnType, column_key, col_var->get_rte_idx());
    return operand_owned_.get();
  }

  // returns arguments lvs and null lv
  std::tuple<std::vector<llvm::Value*>, llvm::Value*> codegenLoads(
      const std::vector<llvm::Value*>& arg_lvs,
      const std::vector<llvm::Value*>& pos_lvs,
      CgenState* cgen_state) final {
    CHECK_EQ(pos_lvs.size(), size());
    const auto& oper_ti = getOperandTypeInfo(0);
    auto const is_multi_geo = IS_GEO_MULTI(oper_ti.get_type());

    // Computed-geometry operand (GeoUOper/GeoBinOper result): component
    // sizes arrive inline as (ptr,size) pairs — no array_size call needed.
    // Count the declared-type's count component directly.
    auto const operand_expr = getOperand(0);
    if (dynamic_cast<const Analyzer::GeoUOper*>(operand_expr) ||
        dynamic_cast<const Analyzer::GeoBinOper*>(operand_expr)) {
      llvm::Value* count_lv{nullptr};
      if (is_multi_geo) {
        size_t size_idx{0};
        uint32_t elem_bytes{0};
        switch (oper_ti.get_type()) {
          case kMULTIPOLYGON:
            size_idx = 7;  // poly_rings size
            elem_bytes = 4;
            break;
          case kMULTILINESTRING:
            size_idx = 3;  // linestring_sizes size
            elem_bytes = 4;
            break;
          case kMULTIPOINT:
            size_idx = 1;  // coords size
            elem_bytes = oper_ti.get_compression() == kENCODING_GEOINT ? 8 : 16;
            break;
          default:
            UNREACHABLE();
        }
        CHECK_LT(size_idx, arg_lvs.size());
        auto const size_lv = arg_lvs[size_idx];
        count_lv = cgen_state->ir_builder_.CreateZExtOrTrunc(
            cgen_state->ir_builder_.CreateUDiv(
                size_lv, llvm::ConstantInt::get(size_lv->getType(), elem_bytes)),
            get_int_type(32, cgen_state->context_));
      } else {
        count_lv = cgen_state->llInt(1);
      }
      // Null input materializes null coords; a computed null POINT carries
      // the coordinate sentinel pair instead.
      const auto ptr_ty =
          llvm::dyn_cast<llvm::PointerType>(arg_lvs.front()->getType());
      CHECK(ptr_ty);
      llvm::Value* coords_null_lv = cgen_state->ir_builder_.CreateICmpEQ(
          arg_lvs.front(), llvm::ConstantPointerNull::get(ptr_ty));
      if (oper_ti.get_type() == kPOINT) {
        coords_null_lv = cgen_state->ir_builder_.CreateOr(
            coords_null_lv,
            cgen_state->emitCall("point_double_is_null", {arg_lvs.front()}));
      }
      count_lv = cgen_state->ir_builder_.CreateSelect(
          coords_null_lv, cgen_state->inlineIntNull(getTypeInfo()), count_lv);
      return {{count_lv}, count_lv};
    }

    CHECK_EQ(arg_lvs.size(), size_t(1));

    // non-MULTI non-nullable geo, just return 1 (no function call)
    if (!isNullable() && !is_multi_geo) {
      auto* const one = cgen_state->llInt(1);
      return {{one}, one};
    }

    if (oper_ti.usesFlatBuffer()) {
      const auto fb_lv = arg_lvs.front();
      llvm::Value* total_num_geometries_lv{nullptr};
      if (is_multi_geo) {
        // counted component: slot 2 (poly_rings) for MULTIPOLYGON, slot 1
        // (linestring_sizes) for MULTILINESTRING, slot 0 (coords) for
        // MULTIPOINT
        int64_t slot{0};
        uint32_t elem_log_sz_value{0};
        switch (oper_ti.get_type()) {
          case kMULTIPOLYGON:
            slot = 2;
            elem_log_sz_value = 2;  // int32 counts
            break;
          case kMULTILINESTRING:
            slot = 1;
            elem_log_sz_value = 2;
            break;
          case kMULTIPOINT:
            slot = 0;
            // number of points (two coords): byte length >> 3 (compressed
            // int32 pairs) or >> 4 (double pairs)
            elem_log_sz_value =
                oper_ti.get_compression() == kENCODING_GEOINT ? 3 : 4;
            break;
          default:
            UNREACHABLE();
        }
        std::vector<llvm::Value*> fb_sz_args{fb_lv,
                                             pos_lvs.front(),
                                             cgen_state->llInt(slot),
                                             cgen_state->llInt(elem_log_sz_value)};
        std::string fn_name("flatbuffer_geo_size");
        if (isNullable()) {
          fn_name += "_nullable";
          fb_sz_args.push_back(cgen_state->inlineIntNull(getTypeInfo()));
        }
        total_num_geometries_lv = cgen_state->emitExternalCall(
            fn_name, get_int_type(32, cgen_state->context_), fb_sz_args);
      } else {
        // non-MULTI but nullable geo: 1 or NULL via the flatbuffer null check
        const auto is_null_lv = cgen_state->emitExternalCall(
            "flatbuffer_geo_is_null",
            llvm::Type::getInt1Ty(cgen_state->context_),
            {fb_lv, pos_lvs.front()});
        total_num_geometries_lv = cgen_state->ir_builder_.CreateSelect(
            is_null_lv, cgen_state->inlineIntNull(getTypeInfo()), cgen_state->llInt(1));
      }
      return {{total_num_geometries_lv}, total_num_geometries_lv};
    }

    // will be a function call, the first two arguments
    std::string fn_name("array_size");
    auto& argument_lv = arg_lvs.front();
    std::vector<llvm::Value*> array_size_args = {argument_lv, pos_lvs.front()};

    if (is_multi_geo) {
      // MULTI geo, fetch and append element log size argument
      const auto& elem_ti = getOperand(0)->get_type_info().get_elem_type();
      uint32_t elem_log_sz_value{};
      if (oper_ti.get_type() == kMULTIPOINT) {
        // we must have been passed the coords column
        CHECK(elem_ti.get_type() == kTINYINT);
        // we want to return the number of points (two coords),
        // so divide by either 8 (compressed) or 16 (uncompressed)
        if (oper_ti.get_compression() == kENCODING_GEOINT) {
          // number of INT pairs
          elem_log_sz_value = 3;
        } else {
          // number of DOUBLE pairs
          elem_log_sz_value = 4;
        }
      } else {
        // some other count (ring_sizes or poly_sizes)
        elem_log_sz_value = log2_bytes(elem_ti.get_logical_size());
      }
      array_size_args.push_back(cgen_state->llInt(elem_log_sz_value));
    } else {
      // non-MULTI but nullable geo, return 1 or NULL
      fn_name += "_1";
    }

    // nullable, add NULL value
    if (isNullable()) {
      fn_name += "_nullable";
      array_size_args.push_back(cgen_state->inlineIntNull(getTypeInfo()));
    }

    const auto total_num_geometries_lv = cgen_state->emitExternalCall(
        fn_name, get_int_type(32, cgen_state->context_), array_size_args);

    return {{total_num_geometries_lv}, total_num_geometries_lv};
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
