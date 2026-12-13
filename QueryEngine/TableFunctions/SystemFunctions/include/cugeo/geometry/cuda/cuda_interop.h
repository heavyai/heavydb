// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_GEOMETRY_CUDA_CUDA_INTEROP_H
#define CUGEO_GEOMETRY_CUDA_CUDA_INTEROP_H
/* Optional CUDA-handle interoperability ABI of the SDK.
 * Owns: the public entry point; consumers include this header, which includes
 * every part under cugeo/geometry/cuda/cuda_interop/ in declaration order.
 * Does not own: any declaration (each part does) or the core ABI
 * (cugeo/geometry/cuda/api.h). */
#include "cugeo/geometry/cuda/cuda_interop/common.h"
#include "cugeo/geometry/cuda/cuda_interop/point_regions.h"
#include "cugeo/geometry/cuda/cuda_interop/wkb.h"
#include "cugeo/geometry/cuda/cuda_interop/geometry_import.h"
#include "cugeo/geometry/cuda/cuda_interop/geometry_export.h"
#include "cugeo/geometry/cuda/cuda_interop/file_decode.h"
#include "cugeo/geometry/cuda/cuda_interop/geometry_operations.h"
#include "cugeo/geometry/cuda/cuda_interop/geometry_constructors.h"
#include "cugeo/geometry/cuda/cuda_interop/leases.h"
#endif
