/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <array>

namespace llvm {
class Value;
}

namespace decimal_product_ir {
// i64 words, least significant first, signed two's complement; validity is i1.
// The marked Analyzer expression carries the common decimal scale.
struct Coefficient {
  llvm::Value* low;
  llvm::Value* high;
  llvm::Value* valid;
};
struct Term {
  std::array<llvm::Value*, 4> words;
  llvm::Value* valid;
};
}  // namespace decimal_product_ir
