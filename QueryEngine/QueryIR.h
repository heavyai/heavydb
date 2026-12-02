/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "QueryEngine/ExecutorDeviceType.h"
#include "QueryEngine/IRCodegenUtils.h"

inline std::string capture_query_ir(const ExecutorDeviceType device,
                                    const bool explain_or_verbose,
                                    const llvm::Function* multifrag,
                                    const llvm::Function* query,
                                    const llvm::Function* row,
                                    const llvm::Function* filter) {
  // A GPU launch diagnostic may print the CompilationResult after codegen is over.
  if (device == ExecutorDeviceType::CPU && !explain_or_verbose) {
    return {};
  }
  return serialize_llvm_object(multifrag) + serialize_llvm_object(query) +
         serialize_llvm_object(row) + (filter ? serialize_llvm_object(filter) : "");
}
