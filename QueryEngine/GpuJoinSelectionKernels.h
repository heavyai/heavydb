/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <cuda.h>
#include <cstddef>
#include <cstdint>

namespace gpu_join_selection {
struct Slice {
  const int64_t* keys;
  const int32_t* values;
  uint32_t rows;
};

void dictionaryMask(uint32_t*, const int64_t*, size_t, size_t, CUstream);
void distinctKeys(uint32_t*, int64_t, size_t, Slice, const uint32_t*, size_t, CUstream);
void pack(const uint32_t*, size_t, uint32_t*, size_t, CUstream);
void publish(uint32_t*, const uint32_t*, size_t, uint32_t*, CUstream);
void selectRows(const Slice*,
                uint32_t,
                const uint32_t*,
                uint64_t,
                uint64_t,
                int32_t,
                int32_t,
                uint32_t,
                uint32_t*,
                int64_t*,
                CUstream);
}  // namespace gpu_join_selection
