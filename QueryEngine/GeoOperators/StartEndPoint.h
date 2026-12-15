/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "QueryEngine/GeoOperators/Codegen.h"

namespace spatial_type {

class StartEndPoint : public Codegen {
 public:
  StartEndPoint(const Analyzer::GeoOperator* geo_operator) : Codegen(geo_operator) {
    CHECK_EQ(operator_->size(), size_t(1));
    // nulls not supported yet
    this->is_nullable_ = false;
  }

  size_t size() const final { return 1; }

  SQLTypeInfo getNullType() const final { return SQLTypeInfo(kNULLT); }

  // returns arguments lvs and null lv
  std::tuple<std::vector<llvm::Value*>, llvm::Value*> codegenLoads(
      const std::vector<llvm::Value*>& arg_lvs,
      const std::vector<llvm::Value*>& pos_lvs,
      CgenState* cgen_state) final {
    CHECK_EQ(pos_lvs.size(), size());
    // TODO: add null handling
    if (arg_lvs.size() == size_t(1)) {
      // col byte stream from column on disk, or flatbuffer operand blob
      auto operand = getOperand(0);
      CHECK(operand);
      const auto& geo_ti = operand->get_type_info();
      CHECK(geo_ti.get_type() == kLINESTRING);

      const bool uses_flatbuffer = geo_ti.usesFlatBuffer();
      std::vector<llvm::Value*> array_operand_lvs;
      std::vector<llvm::Value*> buff_args{arg_lvs.front(), pos_lvs.front()};
      if (uses_flatbuffer) {
        buff_args.push_back(cgen_state->llInt(int64_t(0)));
      }
      array_operand_lvs.push_back(cgen_state->emitExternalCall(
          uses_flatbuffer ? "flatbuffer_geo_buff" : "array_buff",
          llvm::Type::getInt8PtrTy(cgen_state->context_),
          buff_args));
      const bool is_nullable = !geo_ti.get_notnull();
      std::string size_fn_name = uses_flatbuffer ? "flatbuffer_geo_size" : "array_size";
      if (is_nullable) {
        size_fn_name += "_nullable";
      }
      uint32_t elem_sz = 1;  // TINYINT coords array
      std::vector<llvm::Value*> array_sz_args{arg_lvs.front(), pos_lvs.front()};
      if (uses_flatbuffer) {
        // (buf, pos, slot, elem_log_sz[, null_val])
        array_sz_args.push_back(cgen_state->llInt(int64_t(0)));
        array_sz_args.push_back(cgen_state->llInt(int32_t(0)));
      } else {
        array_sz_args.push_back(cgen_state->llInt(log2_bytes(elem_sz)));
      }
      if (is_nullable) {
        array_sz_args.push_back(
            cgen_state->llInt(static_cast<int32_t>(inline_int_null_value<int32_t>())));
      }
      array_operand_lvs.push_back(cgen_state->emitExternalCall(
          size_fn_name, get_int_type(32, cgen_state->context_), array_sz_args));
      return std::make_tuple(array_operand_lvs, nullptr);
    }
    CHECK_EQ(arg_lvs.size(), size_t(2));  // ptr, size
    return std::make_tuple(arg_lvs, nullptr);
  }

  std::vector<llvm::Value*> codegen(const std::vector<llvm::Value*>& args,
                                    CodeGenerator::NullCheckCodegen* nullcheck_codegen,
                                    CgenState* cgen_state,
                                    const CompilationOptions& co) final {
    CHECK_EQ(args.size(), size_t(2));  // ptr, size
    const auto& geo_ti = getOperand(0)->get_type_info();
    CHECK(geo_ti.is_geometry());

    auto& builder = cgen_state->ir_builder_;
    llvm::Value* array_buff_cast{nullptr};
    int32_t elem_size_bytes = 0;
    if (geo_ti.get_compression() == kENCODING_GEOINT) {
      array_buff_cast = builder.CreateBitCast(
          args.front(), llvm::Type::getInt32PtrTy(cgen_state->context_));
      elem_size_bytes = 4;  // 4-byte ints
    } else {
      array_buff_cast = builder.CreateBitCast(
          args.front(), llvm::Type::getDoublePtrTy(cgen_state->context_));
      elem_size_bytes = 8;  // doubles
    }
    CHECK_GT(elem_size_bytes, 0);
    const bool is_end_point = getName() == "ST_EndPoint";
    // args.back() is the coord byte size: i32 for on-disk/literal streams
    // but i64 for computed-geometry results — emit constants in its type or
    // the sdiv/sub operands mismatch and module verification aborts.
    const auto size_ty = args.back()->getType();
    const auto num_elements_lv = builder.CreateSDiv(
        args.back(), llvm::ConstantInt::get(size_ty, elem_size_bytes));
    const auto index_lv =
        is_end_point
            ? builder.CreateSub(num_elements_lv, llvm::ConstantInt::get(size_ty, 2))
            : llvm::ConstantInt::get(size_ty, 0);
    auto array_offset_lv = builder.CreateGEP(
        array_buff_cast->getType()->getScalarType()->getPointerElementType(),
        array_buff_cast,
        index_lv,
        operator_->getName() + "_Offset");
    return {array_offset_lv, args.back()};
  }
};

}  // namespace spatial_type
