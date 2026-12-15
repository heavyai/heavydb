// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_GEOMETRY_CUDA_CUDA_INTEROP_POINT_REGIONS_H
#define CUGEO_GEOMETRY_CUDA_CUDA_INTEROP_POINT_REGIONS_H
/* Part of the CUDA interoperability ABI; include cugeo/geometry/cuda/cuda_interop.h.
 * Owns: the fused prepared Point-to-Region reduction and classification calls
 * and their descriptors.
 * Does not own: their result leases (cuda_interop/leases.h) or the prepared index
 * itself (cugeo/geometry/cuda/api.h). */
#include "cugeo/geometry/cuda/cuda_interop/common.h"
#ifdef __cplusplus
extern "C" {
#endif
/* One device-resident row payload aligned with the complete immutable Point
 * geometry. COUNT_VALID ignores values and counts validity. SUM_VALID_I64
 * requires signed Int64 values. Validity is all-valid, byte-per-row, or an
 * Arrow LSB-first bitmap with an explicit bit offset. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_point_region_accumulator_kind kind;
    cugeo_geometry_cuda_column_validity_encoding validity_encoding;
    const int64_t* values;
    const uint8_t* validity;
    uint64_t values_bytes, validity_bytes, validity_bit_offset;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_point_region_accumulator_desc;

/* Fuses exact prepared Point-to-Region classification with a deliberately
 * fixed reduction vocabulary. spatial must describe POINT_REGION execution
 * with consumer COUNT_ROWS; output is nevertheless one state per physical
 * prepared region row, so equal/NULL index keys never collapse occurrences.
 * Topology requires an inactive radius. Successful evaluated DWithin requires
 * planar XY inputs and a scalar finite nonnegative radius. Negative-radius and
 * mixed-SRID precedence is resolved before nonfinite-profile decline and before
 * any reduction state is mutated.
 * The host accumulator descriptor array is copied by submit. Its device spans
 * and producer stream remain immutable/live through blocking completion or job
 * terminal completion. */
typedef struct {
    uint32_t struct_size;
    uint32_t flags, reserved0;
    cugeo_geometry_cuda_prepared_request spatial;
    cugeo_geometry_cuda_geometry_identity expected_point_identity;
    const cugeo_geometry_cuda_cuda_point_region_accumulator_desc* accumulators;
    uint64_t accumulator_count, accumulators_bytes;
    CUcontext cuda_context;
    CUstream producer_stream;
    int32_t device_ordinal;
    uint32_t reserved1;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_point_region_reduction_desc;

CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_reduce_prepared_point_regions_device(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_index*,
    const cugeo_geometry_cuda_cuda_point_region_reduction_desc*, cugeo_geometry_cuda_result**,
    cugeo_geometry_cuda_point_region_reduction_telemetry*, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_reduce_prepared_point_regions_device_submit(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_index*,
    const cugeo_geometry_cuda_cuda_point_region_reduction_desc*, cugeo_geometry_cuda_job**,
    cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_job_get_point_region_reduction_telemetry(
    cugeo_geometry_cuda_job*, cugeo_geometry_cuda_point_region_reduction_telemetry*, cugeo_geometry_cuda_diagnostic*);

/* Exact per-Point classification against one prepared region index: for every
 * Point row of the declared SQL-left domain, the number of prepared region
 * rows whose predicate is TRUE, and every such region row. spatial must
 * describe topology POINT_REGION execution with consumer COUNT_ROWS and an
 * inactive radius; DWithin is not supported by this entry point. NULL/EMPTY
 * Points and NULL/EMPTY regions never match. Each physical prepared region row
 * is a distinct occurrence, so duplicate and overlapping regions are all
 * reported (bag semantics). The result is CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_
 * CLASSIFICATIONS and is read through a device lease. */
typedef struct {
    uint32_t struct_size;
    uint32_t flags, reserved0;
    cugeo_geometry_cuda_prepared_request spatial;
    cugeo_geometry_cuda_geometry_identity expected_point_identity;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_point_region_classification_desc;

/* Telemetry reuses the reduction layout: accumulator_count is zero,
 * aggregate_updates counts published matches of the whole-domain pass,
 * point_tiles counts classification passes, and admitted_point_tile_rows is
 * the persistent-lane count of the first pass. Every further match of a Point
 * after its first is held in workspace until its list is assembled; a pass
 * whose workspace guess was too small is rerun once with the exact size, and
 * when even that does not fit the device budget only the multi-match Points
 * are reclassified, in pages whose workspace fits (one pass per page). */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_classify_prepared_point_regions_device(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_index*,
    const cugeo_geometry_cuda_cuda_point_region_classification_desc*, cugeo_geometry_cuda_result**,
    cugeo_geometry_cuda_point_region_reduction_telemetry*, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
#ifdef __cplusplus
}
#endif
#endif
