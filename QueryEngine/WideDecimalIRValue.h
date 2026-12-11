/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace Analyzer {
class Expr;
}

namespace llvm {
class Value;
}

namespace decimal_product_ir {
// Maximum magnitude admitted by the runtime narrow branch, not a statement
// about every stored or computed value. Zero means no block path.
uint64_t block_term_bound(const Analyzer::Expr*, unsigned preferred_rows);

struct PrivateBlock {
  size_t first_slot;
  uint32_t cap;
  uint64_t bound;
  bool avg;
};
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
