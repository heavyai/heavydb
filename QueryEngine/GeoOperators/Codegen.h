/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "Analyzer/Analyzer.h"
#include "Catalog/Catalog.h"
#include "QueryEngine/CodeGenerator.h"
#include "Shared/sqltypes.h"

#pragma once

namespace spatial_type {

class Codegen {
 public:
  Codegen(const Analyzer::GeoOperator* geo_operator) : operator_(geo_operator) {}

  static std::unique_ptr<Codegen> init(const Analyzer::GeoOperator* geo_operator);

  auto isNullable() const { return is_nullable_; }

  auto getTypeInfo() const { return operator_->get_type_info(); }

  std::string getName() const { return operator_->getName(); }

  virtual std::unique_ptr<CodeGenerator::NullCheckCodegen>
  getNullCheckCodegen(llvm::Value* null_lv, CgenState* cgen_state, Executor* executor);

  // number of loads/arguments for the operator
  virtual size_t size() const = 0;

  virtual SQLTypeInfo getNullType() const = 0;

  // by default index into the operator, but allow overloading for special cases. In those
  // special cases, we typically create a synthethic operator and manipulate state, so
  // this method cannot be const
  virtual const Analyzer::Expr* getOperand(const size_t index);

  // returns arguments lvs and null lv
  virtual std::tuple<std::vector<llvm::Value*>, llvm::Value*> codegenLoads(
      const std::vector<llvm::Value*>& arg_lvs,
      const std::vector<llvm::Value*>& pos_lvs,
      CgenState* cgen_state) = 0;

  // codegen function operation post loads
  virtual std::vector<llvm::Value*> codegen(
      const std::vector<llvm::Value*>& args,
      CodeGenerator::NullCheckCodegen* nullcheck_codegen,
      CgenState* cgen_state,
      const CompilationOptions& co) = 0;

  virtual ~Codegen() {}

  static char const* pointIsNullFunctionName(SQLTypeInfo const&);

 protected:
  const Analyzer::GeoOperator* operator_;
  bool is_nullable_{true};
};

// Temp-table (intermediate) geo columns are materialized as a single
// FlatBuffer varlen column; codegen emits already row-resolved (ptr,size)
// part values for them, so the physical-column array load path does not
// apply.
inline bool is_intermediate_geo_column(const Analyzer::Expr* operand) {
  const auto col_var = dynamic_cast<const Analyzer::ColumnVar*>(operand);
  return col_var != nullptr && col_var->get_type_info().is_geometry() &&
         col_var->getColumnKey().table_id < 0;
}

std::string suffix(SQLTypes type);

}  // namespace spatial_type
