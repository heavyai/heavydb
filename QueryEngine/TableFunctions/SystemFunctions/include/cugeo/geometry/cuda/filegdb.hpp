// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "cugeo/geometry/cuda/api.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
namespace cugeo::geometry::cuda {
inline geometry decode_filegdb(const context& c,const cugeo_geometry_cuda_cuda_filegdb_desc& input,cugeo_geometry_cuda_stats* stats=nullptr) {
    auto diagnostic=descriptor<cugeo_geometry_cuda_diagnostic>(); cugeo_geometry_cuda_geometry* out=nullptr;
    check(cugeo_geometry_cuda_geometry_decode_filegdb_device(c.get(),&input,&out,stats,&diagnostic),diagnostic);
    return geometry(out);
}
}
