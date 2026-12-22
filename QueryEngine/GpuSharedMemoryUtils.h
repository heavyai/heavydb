/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <limits>
#include <string>
#include <vector>

#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Value.h>
#include <llvm/Linker/Linker.h>
#include <llvm/Transforms/Utils/BasicBlockUtils.h>

#include "Descriptors/QueryMemoryDescriptor.h"
#include "IRCodegenUtils.h"
#include "Logger/Logger.h"
#include "ResultSet.h"
#include "Shared/TargetInfo.h"

extern bool g_enable_smem_keyed_group_by;

namespace gpu_shared_memory {

inline bool can_claim_first_key(const int64_t max, const int64_t bucket, bool has_nulls) {
  // The first stored key is both the ownership word and the empty-bin marker.
  constexpr auto empty = std::numeric_limits<int64_t>::max();
  return bucket >= 0 && max < empty &&
         (!has_nulls || max < empty - (bucket ? bucket : 1));
}

void claim_group_key(llvm::IRBuilder<>& builder,
                     llvm::Value* dest,
                     llvm::ArrayRef<llvm::Value*> key);

inline bool supports_grouped_layout(const QueryMemoryDescriptor& desc,
                                    const bool allow_keyed,
                                    const size_t byte_budget) {
  return desc.getQueryDescriptionType() == QueryDescriptionType::GroupByPerfectHash &&
         !desc.didOutputColumnar() &&
         (desc.hasKeylessHash() || (allow_keyed && desc.getEffectiveKeyWidth() == 8)) &&
         desc.countDistinctDescriptorsLogicallyEmpty() && !desc.useStreamingTopN() &&
         desc.getEntryCount() && desc.getRowSize() <= byte_budget / desc.getEntryCount();
}

inline bool supports_non_grouped_sum(const TargetInfo& target_info) {
  return target_info.wide_decimal_layout == WideDecimalLayout::None &&
         target_info.agg_kind == kSUM &&
         (target_info.agg_arg_type.is_integer() || target_info.agg_arg_type.is_decimal());
}

inline bool supports_non_grouped_target(const TargetInfo& ti, const bool allow_sum) {
  return !ti.sql_type.is_varlen() && (ti.agg_kind == kCOUNT || ti.agg_kind == kCOUNT_IF ||
                                      (allow_sum && supports_non_grouped_sum(ti)));
}

inline bool supports_grouped_target(const TargetInfo& ti,
                                    const bool allow_non_count,
                                    const bool keyed) {
  if (ti.wide_decimal_layout != WideDecimalLayout::None) {
    // Occupancy comes from the key. The row reducer merges the complete
    // five-word subtotal (including presence or count) as one aggregate.
    return keyed && allow_non_count && ti.is_agg && !ti.is_distinct &&
           ti.agg_arg_type.is_decimal() &&
           ((ti.wide_decimal_layout == WideDecimalLayout::Sum256 && ti.agg_kind == kSUM &&
             ti.sql_type.is_decimal()) ||
            (ti.wide_decimal_layout == WideDecimalLayout::Avg256 && ti.agg_kind == kAVG &&
             ti.sql_type.get_type() == kDOUBLE));
  }
  return !ti.sql_type.is_varlen() &&
         (shared::is_any<kCOUNT, kCOUNT_IF>(ti.agg_kind) ||
          (allow_non_count &&
           shared::is_any<kMIN, kMAX, kSUM, kSUM_IF, kAVG>(ti.agg_kind)));
}

}  // namespace gpu_shared_memory

/**
 * This is a builder class for extra functions that are required to
 * support GPU shared memory usage for GroupByPerfectHash query types.
 *
 * This class does not own its own LLVM module and uses a pointer to the
 * global module provided to it as an argument during construction
 */
class GpuSharedMemCodeBuilder {
 public:
  GpuSharedMemCodeBuilder(llvm::Module* module,
                          llvm::LLVMContext& context,
                          const QueryMemoryDescriptor& qmd,
                          const std::vector<TargetInfo>& targets,
                          const std::vector<int64_t>& init_agg_values,
                          const size_t executor_id);
  /**
   * generates code for both the reduction and initialization steps required for shared
   * memory usage
   */
  void codegen();

  /**
   * Once the reduction and init functions are generated, this function takes the main
   * query function and replaces the previous placeholders, which were inserted in the
   * query template, with these new functions.
   */
  void injectFunctionsInto(llvm::Function* query_func);

  llvm::Function* getReductionFunction() const { return reduction_func_; }
  llvm::Function* getInitFunction() const { return init_func_; }
  std::string reductionCalleeCacheKey() const;
  std::string toString() const;

 protected:
  /**
   * Generates code for the reduction functionality (from shared memory into global
   * memory)
   */
  void codegenReduction();
  /**
   * Generates code for the shared memory buffer initialization
   */
  void codegenInitialization();
  /**
   * Create the reduction function in the LLVM module, with predefined arguments and
   * return type
   */
  llvm::Function* createReductionFunction() const;
  /**
   * Creates the initialization function in the LLVM module, with predefined arguments and
   * return type
   */
  llvm::Function* createInitFunction() const;
  /**
   * Search for a particular funciton name in the module, and returns it if found
   */
  llvm::Function* getFunction(const std::string& func_name) const;

  size_t executor_id_;
  llvm::Module* module_;
  llvm::LLVMContext& context_;
  llvm::Function* reduction_func_;
  llvm::Function* init_func_;
  const QueryMemoryDescriptor query_mem_desc_;
  const std::vector<TargetInfo> targets_;
  const std::vector<int64_t> init_agg_values_;
};
