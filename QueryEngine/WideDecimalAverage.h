/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "Shared/WideDecimal.h"

namespace wide_decimal {

// Host finalization of a completed AVG. The caller returns SQL NULL for count == 0.
// source_scale is the coefficient scale (0..76), not a result rounding scale.
double average_to_double(const Int256& sum, uint64_t count, unsigned source_scale);

}  // namespace wide_decimal
