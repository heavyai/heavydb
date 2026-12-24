/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "GpuInitGroups.h"
#include "ResultSet.h"

// Read on the fragment's owning stream, restoring the caller's CUDA context.
bool compute_device_fragment_stats(
    const ResultSet::DeviceColumnarBufferFragment& fragment,
    const SQLTypeInfo& col_ti,
    DeviceColumnFragmentStats& stats);
