// SPDX-FileCopyrightText: Copyright (c) 1999, Frank Warmerdam
// SPDX-FileCopyrightText: Copyright (c) 2008-2014, Even Rouault <even dot rouault at spatialys.com>
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND MIT
// The boundary and even-odd tests are adapted from GDAL's OGRLinearRing
// (ogrlinearring.cpp); see cugeo-geometry/backends/cuda/NOTICE.
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace cugeo::geometry::cuda::device {

enum class PointLocation : uint8_t { outside = 0, boundary = 1, interior = 2 };

/** Locate one probe using separately rounded binary64 boundary/crossing
 * arithmetic and even-odd parity. For count >= 4, vertex(uint64_t) returns
 * repeatable finite double x/y members of a closed planar XY ring; count
 * includes the closing vertex. All borrowed storage must be live and ordered
 * before the calling kernel. Probe and ring share CRS/units. Counts below four
 * and NaN probes return outside without vertex reads; infinite probes and
 * intermediate overflow retain IEEE comparisons. No NULL representation,
 * validity check or adaptive exactness. O(count) work, O(1) local storage
 * excluding accessor cost; no allocation, launch or synchronization.
 * See contracts/ring-classification.md in the installed SDK documentation.
 */
template <class VertexAccessor>
__device__ __forceinline__ PointLocation classify_ring_binary64(uint64_t count,
                                                                VertexAccessor vertex,
                                                                double px, double py) {
    if (count < 4 || isnan(px) || isnan(py)) return PointLocation::outside;
    double ax = __dsub_rn(px, vertex(0).x);
    double ay = __dsub_rn(py, vertex(0).y);
    for (uint64_t v = 1; v < count; ++v) {
        const double bx = __dsub_rn(px, vertex(v).x);
        const double by = __dsub_rn(py, vertex(v).y);
        if (__dsub_rn(__dmul_rn(bx, ay), __dmul_rn(ax, by)) == 0 &&
            !(bx == ax && by == ay)) {
            const double sx = __dsub_rn(vertex(v).x, vertex(v - 1).x);
            const double sy = __dsub_rn(vertex(v).y, vertex(v - 1).y);
            const double dot = __dadd_rn(__dmul_rn(ax, sx), __dmul_rn(ay, sy));
            const double length = __dadd_rn(__dmul_rn(sx, sx), __dmul_rn(sy, sy));
            if (dot >= 0 && dot <= length) return PointLocation::boundary;
        }
        ax = bx; ay = by;
    }
    bool odd = false;
    ax = __dsub_rn(vertex(0).x, px);
    ay = __dsub_rn(vertex(0).y, py);
    for (uint64_t v = 1; v < count; ++v) {
        const double bx = __dsub_rn(vertex(v).x, px);
        const double by = __dsub_rn(vertex(v).y, py);
        if ((by > 0 && ay <= 0) || (ay > 0 && by <= 0)) {
            const double numerator = __dsub_rn(__dmul_rn(bx, ay), __dmul_rn(ax, by));
            odd ^= __ddiv_rn(numerator, __dsub_rn(ay, by)) > 0;
        }
        ax = bx; ay = by;
    }
    return odd ? PointLocation::interior : PointLocation::outside;
}

}  // namespace cugeo::geometry::cuda::device
