/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>

// ABI stamp binding a heavydb binary to the QueryEngine/*.bc runtime modules
// it loads and JIT-links. Each runtime module source embeds this value in the
// exported global `heavydb_bc_abi_version`; Executor module load compares it
// against the same constant and rejects mismatched, foreign or stale bitcode.
// Bitcode from another build still parses as valid LLVM IR but no longer
// matches the binary's call surface, and would otherwise fail inside
// generated code. Bump the version whenever a change alters the binary <->
// bitcode call surface: runtime function signatures, argument encodings, or
// globals referenced from generated code.
namespace heavyai {
constexpr int64_t k_bc_abi_version = 1;
constexpr char k_bc_abi_version_symbol[] = "heavydb_bc_abi_version";
}  // namespace heavyai
