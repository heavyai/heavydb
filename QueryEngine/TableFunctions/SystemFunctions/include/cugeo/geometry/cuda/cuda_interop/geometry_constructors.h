// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_GEOMETRY_CUDA_CUDA_INTEROP_GEOMETRY_CONSTRUCTORS_H
#define CUGEO_GEOMETRY_CUDA_CUDA_INTEROP_GEOMETRY_CONSTRUCTORS_H
#include "cugeo/geometry/cuda/cuda_interop/common.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef uint8_t cugeo_geometry_cuda_geometry_constructor;
enum { CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT=1, CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_ENVELOPE=2 };

/* A borrowed device Float64 column. Active descriptors have the exact current size.
 * length is the output row count or 1 (independent scalar broadcast); at zero
 * output rows it may be 0 or 1. values_bytes is length*8, values is 8-byte
 * aligned. ALL_VALID has no validity span or bit offset; U8 has length bytes
 * containing 0/1 and zero bit offset; ARROW_BITMAP has the minimal byte span
 * covering validity_bit_offset+length. Empty spans have null pointers. A slice
 * advances values and supplies its bitmap bit offset. NULL payloads are not read.
 * Reserved words are zero. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_column_validity_encoding validity_encoding;
    uint64_t length, values_bytes;
    const double* values;
    const uint8_t* validity;
    uint64_t validity_bytes, validity_bit_offset;
    uint64_t reserved[2];
} cugeo_geometry_cuda_cuda_float64_column_desc;

/* Blocking planar XY/SRID0 construction, one output per input occurrence.
 * POINT reads ordinates[0..2), ENVELOPE ordinates[0..4); inactive descriptors
 * are all zero. All device spans are mapped non-managed memory of cuda_context
 * on device_ordinal. The explicit nondefault producer_stream follows common.h;
 * input spans remain immutable/live through return. selected, when present,
 * has rows bytes of 0/1; zero emits NULL without reading coordinates. A NULL
 * ordinate emits NULL before any coordinate is read.
 *
 * POINT copies both binary64 bit patterns, including nonfinite values. A Point
 * of NaN XY is NONEMPTY, distinct from typed EMPTY. ENVELOPE writes a Polygon
 * ring (x1 y1,x1 y2,x2 y2,x2 y1,x1 y1) without sorting or removing degeneracy.
 * identity.srid must be zero; its assurance is caller-owned, never upgraded.
 * Output is immutable owned CUGEO_GEOMETRY_CUDA_WKB with Int64 offsets and sparse NONEMPTY
 * NaN-Point facts, independent of inputs after return. See geometry-constructors
 * and makevalid contracts for ordinary WKB publication and consumer demand.
 *
 * The call clears *output on entry and publishes only on success. Descriptor,
 * mask and span defects give BAD_DESCRIPTOR, SRID gives CRS_MISMATCH, foreign
 * device/context gives WRONG_OWNER, unsupported operation/provider gives its
 * existing unsupported status. Device/count exhaustion gives CAPACITY; host
 * exhaustion HOST_ALLOCATION_FAILED; CUDA faults DEVICE_ERROR. Work retires
 * before unpublished storage is released. Flags/reserved fields are zero. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_geometry_constructor operation;
    uint8_t reserved0[3];
    uint64_t rows;
    cugeo_geometry_cuda_cuda_float64_column_desc ordinates[4];
    const uint8_t* selected;
    uint64_t selected_bytes;
    cugeo_geometry_cuda_geometry_identity identity;
    CUcontext cuda_context;
    CUstream producer_stream;
    int32_t device_ordinal;
    uint32_t flags;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_geometry_construct_desc;

CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_construct_device(cugeo_geometry_cuda_context*,
    const cugeo_geometry_cuda_cuda_geometry_construct_desc*, cugeo_geometry_cuda_geometry** output,
    cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
/* Blocking planar XY Point/Point MakeLine. Output occurrence i reads left_rows[i]
 * and right_rows[i], or i when a map is absent. UINT64_MAX denotes NULL.
 * Maps are aligned device Uint64 spans of count*8 bytes, immutable through return;
 * absent maps have zero bytes. NULL is strict, before family/axes/SRID checks.
 * Present pairs require Point family and XY, including EMPTY. Nonempty endpoints
 * copy their binary64 XY in left/right order, retaining duplicate vertices and
 * nonfinite bits. EMPTY endpoints contribute no vertex: one EMPTY gives a
 * one-vertex LineString; two give LINESTRING EMPTY. No coordinate arithmetic.
 * Each present pair's SRIDs (row_srid labels in PER_VALUE mode) must be equal
 * and, for a UNIFORM output, equal identity.srid. A PER_VALUE output row
 * carries its pair's SRID. Assurance is caller-owned.
 * Output is independent immutable owned CUGEO_GEOMETRY_CUDA_WKB with Int64 offsets, one row
 * per occurrence. Ordinary input decode may reject singleton/nonfinite lines.
 * Common producer-stream/context rules apply. Flags/reserved are zero.
 * Invalid spans/rows give BAD_DESCRIPTOR, non-Point/non-XY UNSUPPORTED, mixed
 * SRID CRS_MISMATCH; allocation/ownership/CUDA failures use existing statuses.
 * Clears *output on entry; publishes only on success, retiring work on failure. */
typedef struct {
    uint32_t struct_size;
    uint32_t flags;
    uint64_t count;
    const uint64_t* left_rows;
    const uint64_t* right_rows;
    uint64_t left_rows_bytes, right_rows_bytes;
    cugeo_geometry_cuda_geometry_identity identity;
    CUcontext cuda_context;
    CUstream producer_stream;
    int32_t device_ordinal;
    uint32_t reserved0;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_geometry_make_line_desc;

CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_make_line_device(cugeo_geometry_cuda_context*,
    cugeo_geometry_cuda_geometry* left, cugeo_geometry_cuda_geometry* right,
    const cugeo_geometry_cuda_cuda_geometry_make_line_desc*, cugeo_geometry_cuda_geometry** output,
    cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
#ifdef __cplusplus
}
#endif
#endif
