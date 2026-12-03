/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "QueryEngine/GeoOperators/Codegen.h"

namespace spatial_type {

class PointN : public Codegen {
 public:
  PointN(const Analyzer::GeoOperator* geo_operator) : Codegen(geo_operator) {
    CHECK_EQ(operator_->size(), size_t(2));
    // set is nullable to true, because an index outside of the linestring will return
    // null
    // note we could probably just set this based on the operator type, as the operator
    // type needs to match
    this->is_nullable_ = true;
  }

  std::unique_ptr<CodeGenerator::NullCheckCodegen> getNullCheckCodegen(
      llvm::Value* null_lv,
      CgenState* cgen_state,
      Executor* executor) final {
    if (isNullable()) {
      CHECK(null_lv);
      return std::make_unique<CodeGenerator::NullCheckCodegen>(
          cgen_state, executor, null_lv, getNullType(), getName() + "_nullcheck");
    } else {
      return nullptr;
    }
  }

  size_t size() const final { return 2; }

  SQLTypeInfo getNullType() const final {
    // nullability is the expression `linestring is null OR size within bounds`
    return SQLTypeInfo(kBOOLEAN);
  }

  llvm::Value* codegenGeoSize(CgenState* cgen_state,
                              SQLTypeInfo const& geo_ti,
                              const std::vector<llvm::Value*>& arg_lvs,
                              const std::vector<llvm::Value*>& pos_lvs) {
    llvm::Value* geo_size_lv{nullptr};
    if (geo_ti.usesFlatBuffer() || arg_lvs.size() == 2) {
      const bool is_nullable = !geo_ti.get_notnull();
      if (geo_ti.usesFlatBuffer()) {
        // flatbuffer operand: single lv is the blob base — decode slot 0
        // (coords) byte size, matching array_size(shift=0) semantics
        std::vector<llvm::Value*> sz_args{arg_lvs.front(),
                                        pos_lvs.front(),
                                        cgen_state->llInt(int64_t(0)),
                                        cgen_state->llInt(int32_t(0))};
        if (is_nullable) {
          sz_args.push_back(cgen_state->llInt(
              static_cast<int32_t>(inline_int_null_value<int32_t>())));
        }
        geo_size_lv = cgen_state->emitExternalCall(
            is_nullable ? "flatbuffer_geo_size_nullable" : "flatbuffer_geo_size",
            get_int_type(32, cgen_state->context_),
            sz_args);
      } else {
        std::string size_fn_name = "array_size";
        if (is_nullable) {
          size_fn_name += "_nullable";
        }
        uint32_t elem_sz = 1;  // TINYINT coords array
        std::vector<llvm::Value*> array_sz_args{
            arg_lvs.front(), pos_lvs.front(), cgen_state->llInt(log2_bytes(elem_sz))};
        if (is_nullable) {
          array_sz_args.push_back(
              cgen_state->llInt(static_cast<int32_t>(inline_int_null_value<int32_t>())));
        }
        geo_size_lv = cgen_state->emitExternalCall(
            size_fn_name, get_int_type(32, cgen_state->context_), array_sz_args);
      }
    } else {
      // Computed-geometry operands carry an i64 byte size; array_size on
      // the column path returns i32. Normalize to i32 so the downstream
      // index math (all i32 constants) verifies — NULL_INT is preserved
      // under truncation (it is INT32_MIN in both widths).
      geo_size_lv = cgen_state->ir_builder_.CreateZExtOrTrunc(
          arg_lvs[1], get_int_type(32, cgen_state->context_));
    }
    CHECK(geo_size_lv);
    return geo_size_lv;
  }

  llvm::Value* codegenIndexOutOfBoundCheck(CgenState* cgen_state,
                                           llvm::Value* index_lv,
                                           llvm::Value* geosize_lv) {
    llvm::Value* is_null_lv = cgen_state->llBool(false);
    is_null_lv = cgen_state->ir_builder_.CreateOr(
        is_null_lv,
        cgen_state->ir_builder_.CreateICmp(llvm::ICmpInst::ICMP_SLT,
                                           index_lv,
                                           cgen_state->llInt(static_cast<int32_t>(0))));
    return cgen_state->ir_builder_.CreateOr(
        is_null_lv,
        cgen_state->ir_builder_.CreateICmp(
            llvm::ICmpInst::ICMP_SGE,
            cgen_state->ir_builder_.CreateMul(index_lv,
                                              cgen_state->llInt(static_cast<int32_t>(8))),
            geosize_lv));
  }

  // returns arguments lvs and null lv
  std::tuple<std::vector<llvm::Value*>, llvm::Value*> codegenLoads(
      const std::vector<llvm::Value*>& arg_lvs,
      const std::vector<llvm::Value*>& pos_lvs,
      CgenState* cgen_state) final {
    CHECK_EQ(pos_lvs.size(), size());
    CHECK_EQ(pos_lvs.front(), pos_lvs.back());
    auto operand = getOperand(0);
    CHECK(operand);
    const auto& geo_ti = operand->get_type_info();
    CHECK(geo_ti.get_type() == kLINESTRING);

    auto& builder = cgen_state->ir_builder_;

    std::vector<llvm::Value*> array_operand_lvs;
    CHECK(!arg_lvs.empty());
    llvm::Value* raw_index_lv = arg_lvs.back();
    llvm::Value* geo_size_lv = codegenGeoSize(cgen_state, geo_ti, arg_lvs, pos_lvs);
    llvm::Value* pt_size_lv = cgen_state->llInt(16);
    llvm::Value* num_pts_lv = builder.CreateUDiv(geo_size_lv, pt_size_lv);
    llvm::Value* is_negative_lv =
        builder.CreateICmpSLT(raw_index_lv, cgen_state->llInt(0));
    llvm::Value* negative_raw_index_lv = builder.CreateAdd(raw_index_lv, num_pts_lv);
    llvm::Value* positive_raw_index_lv =
        builder.CreateSub(raw_index_lv, cgen_state->llInt(1));
    raw_index_lv = builder.CreateSelect(
        is_negative_lv, negative_raw_index_lv, positive_raw_index_lv);
    raw_index_lv =
        builder.CreateMul(raw_index_lv, cgen_state->llInt(static_cast<int32_t>(2)));
    llvm::Value* is_null_lv =
        codegenIndexOutOfBoundCheck(cgen_state, raw_index_lv, geo_size_lv);
    if (geo_ti.usesFlatBuffer() || arg_lvs.size() == 2) {
      // col byte stream from column on disk, or flatbuffer operand blob
      const char* buff_fn = geo_ti.usesFlatBuffer() ? "flatbuffer_geo_buff" : "array_buff";
      std::vector<llvm::Value*> buff_args{arg_lvs.front(), pos_lvs.front()};
      if (geo_ti.usesFlatBuffer()) {
        buff_args.push_back(cgen_state->llInt(int64_t(0)));
      }
      array_operand_lvs.push_back(
          cgen_state->emitExternalCall(buff_fn,
                                       llvm::Type::getInt8PtrTy(cgen_state->context_),
                                       buff_args));
      array_operand_lvs.push_back(geo_size_lv);
      // NOTE: keep the index in coordinate-element units (doubles / int32s)
      // — codegen() GEPs the typed element pointer, so a byte index here
      // would overshoot the point address by sizeof(elem).
      const auto input_is_null_lv = builder.CreateICmp(
          llvm::ICmpInst::ICMP_EQ,
          geo_size_lv,
          cgen_state->llInt(static_cast<int32_t>(inline_int_null_value<int32_t>())));
      is_null_lv = builder.CreateOr(is_null_lv, input_is_null_lv);
    } else {
      CHECK_EQ(arg_lvs.size(), size_t(3));  // ptr, size, index
      array_operand_lvs.push_back(arg_lvs[0]);
      array_operand_lvs.push_back(arg_lvs[1]);
    }
    array_operand_lvs.push_back(raw_index_lv);
    return std::make_tuple(array_operand_lvs, is_null_lv);
  }

  std::vector<llvm::Value*> codegen(const std::vector<llvm::Value*>& args,
                                    CodeGenerator::NullCheckCodegen* nullcheck_codegen,
                                    CgenState* cgen_state,
                                    const CompilationOptions& co) final {
    CHECK_EQ(args.size(), size_t(3));  // ptr, size, index
    const auto& geo_ti = getOperand(0)->get_type_info();
    CHECK(geo_ti.is_geometry());

    llvm::Value* array_buff_cast{nullptr};

    auto& builder = cgen_state->ir_builder_;
    if (geo_ti.get_compression() == kENCODING_GEOINT) {
      array_buff_cast = builder.CreateBitCast(
          args.front(), llvm::Type::getInt32PtrTy(cgen_state->context_));
    } else {
      array_buff_cast = builder.CreateBitCast(
          args.front(), llvm::Type::getDoublePtrTy(cgen_state->context_));
    }

    const auto index_lv = args.back();
    auto array_offset_lv = builder.CreateGEP(
        array_buff_cast->getType()->getScalarType()->getPointerElementType(),
        array_buff_cast,
        index_lv,
        operator_->getName() + "_Offset");
    CHECK(nullcheck_codegen);
    auto ret_lv = nullcheck_codegen->finalize(
        llvm::ConstantPointerNull::get(
            geo_ti.get_compression() == kENCODING_GEOINT
                ? llvm::PointerType::get(llvm::Type::getInt32Ty(cgen_state->context_), 0)
                : llvm::PointerType::get(llvm::Type::getDoubleTy(cgen_state->context_),
                                         0)),
        array_offset_lv);
    const auto geo_size_lv = args[1];
    return {ret_lv, geo_size_lv};
  }
};

}  // namespace spatial_type
