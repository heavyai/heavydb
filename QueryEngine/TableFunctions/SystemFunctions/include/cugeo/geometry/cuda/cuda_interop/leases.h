// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_GEOMETRY_CUDA_CUDA_INTEROP_LEASES_H
#define CUGEO_GEOMETRY_CUDA_CUDA_INTEROP_LEASES_H
/* Part of the CUDA interoperability ABI; include cugeo/geometry/cuda/cuda_interop.h.
 * Owns: device geometry storage views and fills, the typed device leases of
 * every result kind, and lease release.
 * Does not own: the operations that produce those results (the other cuda_interop/ parts). */
#include "cugeo/geometry/cuda/cuda_interop/common.h"
#ifdef __cplusplus
extern "C" {
#endif
/* A geometry's device storage: kind, extents, exact byte spans with device
 * pointers and identity (the embedded descriptor has its exact current size), its
 * published family and axes evidence (cugeo_geometry_cuda_geometry_info's family_mask and
 * axes_mask), on cuda_context/device_ordinal, ordered on producer_stream.
 * The storage view (cugeo_geometry_cuda_geometry_borrow_storage_device) publishes it; the
 * fill (cugeo_geometry_cuda_geometry_fill_device) takes it as the shape of a new geometry. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_geometry_desc geometry; /* exact-size embedded descriptor; device pointers */
    CUcontext cuda_context;
    CUstream producer_stream;
    int32_t device_ordinal;
    uint32_t flags;
    cugeo_geometry_cuda_family_mask family_mask;
    cugeo_geometry_cuda_axes_mask axes_mask;
    uint64_t reserved[3];
} cugeo_geometry_cuda_cuda_geometry_desc;

/* Read-only geometry row-state bytes (NULL=0, EMPTY=1, NONEMPTY=2) on an
 * explicit same-context consumer stream. The lease retains the geometry and
 * its context. The view is valid until a
 * successful blocking lease release; failed release is retryable. Failures do
 * not publish a view or lease. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_geometry_kind kind;
    cugeo_geometry_cuda_provider provider;
    cugeo_geometry_cuda_row_state_encoding encoding;
    uint32_t reserved0;
    uint64_t length, bytes;
    const cugeo_geometry_cuda_row_state* states;
    CUcontext cuda_context;
    int32_t device_ordinal;
    uint32_t reserved1;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_geometry_row_state_view;
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_borrow_row_states_device(cugeo_geometry_cuda_geometry*, CUstream consumer_stream, cugeo_geometry_cuda_cuda_geometry_row_state_view*, cugeo_geometry_cuda_device_lease**, cugeo_geometry_cuda_diagnostic*);

/* Read-only device storage of a geometry (uploaded, decoded, imported,
 * gathered or filled) as a cugeo_geometry_cuda_cuda_geometry_desc: kind, extents, exact byte
 * spans with device pointers, identity, and the family_mask and axes_mask
 * cugeo_geometry_cuda_geometry_get_info reports, on an explicit same-context consumer
 * stream. Filling a geometry of this shape with a copy of every span
 * (cugeo_geometry_cuda_geometry_fill_device) reproduces the geometry, its evidence
 * included. producer_stream is null and outer flags zero; geometry.flags
 * retains the WKB SRID policy. A span of zero bytes has a null pointer. The lease retains the geometry and its context; the view is
 * valid until a successful blocking lease release. Failures publish neither a
 * view nor a lease. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_borrow_storage_device(cugeo_geometry_cuda_geometry*, CUstream consumer_stream, cugeo_geometry_cuda_cuda_geometry_desc*, cugeo_geometry_cuda_device_lease**, cugeo_geometry_cuda_diagnostic*);

/* A provider-owned geometry whose storage the caller writes. `shape` is a
 * cugeo_geometry_cuda_cuda_geometry_desc with every span pointer null: kind, extents, exact
 * span byte lengths, identity (any assurance tag), the family and axes
 * evidence the new geometry reports, and the caller's cuda_context, explicit
 * producer_stream and device_ordinal. family_mask is exactly
 * CUGEO_GEOMETRY_CUDA_FAMILY_POINT for CUGEO_GEOMETRY_CUDA_POINT and a set of the six family bits for
 * CUGEO_GEOMETRY_CUDA_REGION; axes_mask is a set of CUGEO_GEOMETRY_CUDA_AXES_MASK_* bits
 * (CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR otherwise). The provider
 * allocates the spans (counted toward owned_device_limit; CUGEO_GEOMETRY_CUDA_CAPACITY when
 * refused), orders producer_stream after the allocation, and calls
 * fill(fill_state, storage) once, with storage equal to
 * shape but its spans pointing into the new allocation. fill enqueues or
 * performs the writes ordered on producer_stream and returns 0, or nonzero to
 * abandon the geometry (CUGEO_GEOMETRY_CUDA_CANCELLED; writes it already enqueued complete
 * before the storage is released). The provider then waits for
 * producer_stream, validates the contents on the GPU (offsets, row states and
 * dimensions, each row's parts, sequences and vertex counts as
 * cugeo_geometry_cuda_geometry_desc lays them out for families 1 to 6, ring closure and
 * finite region-layout XY, and that every row's family and dimension, NULL rows included,
 * lies within family_mask and axes_mask; CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR otherwise) and
 * publishes the geometry as if uploaded, with the shape's family_mask and
 * axes_mask as its evidence: it owns its storage, so the caller keeps nothing
 * alive. CUGEO_GEOMETRY_CUDA_WKB instead supplies the named WKB spans and root facts of
 * cugeo_geometry_cuda_geometry_desc; normalized spans/stride are inactive. Its family/axes
 * masks and parts/rings/vertices must equal the validated summary, including
 * family_mask 0 for NULL-only or zero-row storage. The sparse Point claims
 * are caller facts: validation checks their bounds, order, NaN XY and internal
 * consistency, but cannot detect an omitted ambiguous logical claim.
 * No normalized finite-XY restriction is imposed on WKB transport.
 * fill runs under the context's lock and must not call
 * into this context. Failures publish nothing. */
typedef int (*cugeo_geometry_cuda_geometry_fill_fn)(void* fill_state, const cugeo_geometry_cuda_cuda_geometry_desc* storage);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_fill_device(cugeo_geometry_cuda_context*, const cugeo_geometry_cuda_cuda_geometry_desc* shape, cugeo_geometry_cuda_geometry_fill_fn fill, void* fill_state, cugeo_geometry_cuda_geometry**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);

typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_result_kind kind;
    cugeo_geometry_cuda_provider provider;
    uint64_t capacity, length;
    const void* values; /* uint8 booleans, int64 group keys, or packed nine-cell relations */
    const uint8_t* validity;
    const int64_t* counts; /* null for booleans and relations */
    const uint8_t* validity_bitmap; /* packed bits for relations; null otherwise */
    CUcontext cuda_context;
    int32_t device_ordinal;
    uint32_t reserved0;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_result_view;

/* The view accepts Boolean, grouped-count and nine-cell relation results.
 * Establishes readiness on an explicit consumer stream and retains the result.
 * Read only [0,length); capacity beyond length is uninitialized. View pointers
 * remain immutable and valid until successful lease release. The consumer must
 * enqueue all reads before release and keep its stream alive through release.
 * Release BLOCKS until that stream finishes. On failure the lease remains live
 * and may be retried; destroying an externally owned stream early violates the
 * lease contract. Releasing the original result/context before the lease is safe.
 * Each simultaneous consumer requires its own lease. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_result_borrow_device(cugeo_geometry_cuda_result*, CUstream consumer_stream, cugeo_geometry_cuda_cuda_result_view*, cugeo_geometry_cuda_device_lease**, cugeo_geometry_cuda_diagnostic*);
/* Blocking Arrow FixedSizeBinary(9) export of CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS. Waits
 * for consumer_stream; the array retains the result independently of schema.
 * Failed outputs have null release callbacks. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_result_export_relate_arrow_device(
    cugeo_geometry_cuda_result*, CUstream consumer_stream, struct ArrowSchema*,
    struct ArrowDeviceArray*, cugeo_geometry_cuda_diagnostic*);
/* Typed unsigned row-ID lease for SELECTION and PAIRS only. SELECTION exposes
 * sorted unique left_rows and a null right_rows pointer. PAIRS exposes original
 * SQL-left/right IDs in request operand order, retaining duplicate matches;
 * pair ordering is unspecified. Neither representation has nullable IDs.
 * The readiness, immutability, lifetime and stream-release rules above apply. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_result_kind kind;
    cugeo_geometry_cuda_provider provider;
    uint64_t capacity, length;
    const uint64_t* left_rows;
    const uint64_t* right_rows;
    CUcontext cuda_context;
    int32_t device_ordinal;
    uint32_t reserved0;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_row_result_view;
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_result_borrow_rows_device(cugeo_geometry_cuda_result*, CUstream consumer_stream, cugeo_geometry_cuda_cuda_row_result_view*, cugeo_geometry_cuda_device_lease**, cugeo_geometry_cuda_diagnostic*);
/* Typed device lease for CUGEO_GEOMETRY_CUDA_RESULT_POINT_METRICS. Source rows are original
 * uint64 IDs and distances are exact nonnullable binary64 ST_Distance values.
 * Readiness, immutability, consumer-stream and release rules match the other
 * result leases. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_result_kind kind;
    cugeo_geometry_cuda_provider provider;
    uint64_t capacity, length;
    const uint64_t* source_rows;
    const double* distances;
    CUcontext cuda_context;
    int32_t device_ordinal;
    uint32_t reserved0;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_point_metric_result_view;
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_result_borrow_point_metrics_device(cugeo_geometry_cuda_result*, CUstream consumer_stream, cugeo_geometry_cuda_cuda_point_metric_result_view*, cugeo_geometry_cuda_device_lease**, cugeo_geometry_cuda_diagnostic*);
/* Typed device lease for nullable, aligned CUGEO_GEOMETRY_CUDA_RESULT_POINT_PAIR_METRICS.
 * The three arrays have identical length and source_rows preserve exact input
 * order. validity is byte-per-row. Invalid distance payloads are deterministic
 * +0 but must not be interpreted as SQL values. The ordinary readiness,
 * context ownership, immutability and blocking release rules apply. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_result_kind kind;
    cugeo_geometry_cuda_provider provider;
    uint64_t capacity, length;
    const uint64_t* source_rows;
    const double* distances;
    const uint8_t* validity;
    CUcontext cuda_context;
    int32_t device_ordinal;
    uint32_t reserved0;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_point_pair_metric_result_view;
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_result_borrow_point_pair_metrics_device(cugeo_geometry_cuda_result*, CUstream consumer_stream, cugeo_geometry_cuda_cuda_point_pair_metric_result_view*, cugeo_geometry_cuda_device_lease**, cugeo_geometry_cuda_diagnostic*);
/* Typed device lease for fixed-k Point-to-Region nearest pairs.  All arrays
 * have identical nonnullable length and are ordered by original query row,
 * exact distance, then original target row identity. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_result_kind kind;
    cugeo_geometry_cuda_provider provider;
    uint64_t capacity, length;
    const uint64_t* query_rows;
    const uint64_t* target_rows;
    const double* distances;
    CUcontext cuda_context;
    int32_t device_ordinal;
    uint32_t reserved0;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_point_region_nearest_result_view;
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_result_borrow_point_region_nearest_pairs_device(
    cugeo_geometry_cuda_result*, CUstream consumer_stream,
    cugeo_geometry_cuda_cuda_point_region_nearest_result_view*, cugeo_geometry_cuda_device_lease**,
    cugeo_geometry_cuda_diagnostic*);
/* Typed lease for nonnullable per-query KNN bound certificates. +INFINITY
 * (UPPER) and -INFINITY (LOWER) are the fail-closed exact-fallback values and
 * are never pruneable. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_result_kind kind;
    cugeo_geometry_cuda_provider provider;
    uint64_t capacity, length;
    const uint64_t* query_rows;
    const double* bounds;
    CUcontext cuda_context;
    int32_t device_ordinal;
    uint32_t reserved0;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_point_region_knn_bound_result_view;
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status
cugeo_geometry_cuda_result_borrow_point_region_knn_bound_device(
    cugeo_geometry_cuda_result*, CUstream consumer_stream,
    cugeo_geometry_cuda_cuda_point_region_knn_bound_result_view*,
    cugeo_geometry_cuda_device_lease**, cugeo_geometry_cuda_diagnostic*);
/* Typed lease for CUGEO_GEOMETRY_CUDA_RESULT_REGION_PAIR_AREAS. All arrays have identical
 * length. Row IDs are nonnullable. Each metric owns its byte-per-row validity.
 * The ordinary readiness, lifetime and blocking release rules apply. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_result_kind kind;
    cugeo_geometry_cuda_provider provider;
    uint64_t capacity, length;
    const uint64_t* left_rows;
    const uint64_t* right_rows;
    const double* area1;
    const double* area2;
    const double* overlap;
    const uint8_t* area1_validity;
    const uint8_t* area2_validity;
    const uint8_t* overlap_validity;
    CUcontext cuda_context;
    int32_t device_ordinal;
    uint32_t reserved0;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_region_pair_area_result_view;
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_result_borrow_region_pair_areas_device(
    cugeo_geometry_cuda_result*, CUstream consumer_stream,
    cugeo_geometry_cuda_cuda_region_pair_area_result_view*, cugeo_geometry_cuda_device_lease**,
    cugeo_geometry_cuda_diagnostic*);
/* Typed device lease for nullable grouped Point hull areas.  Result row i is
 * input group i.  validity is byte-per-group. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_result_kind kind;
    cugeo_geometry_cuda_provider provider;
    uint64_t capacity, length;
    const double* areas;
    const uint8_t* validity;
    CUcontext cuda_context;
    int32_t device_ordinal;
    uint32_t reserved0;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_grouped_point_hull_area_result_view;
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_result_borrow_grouped_point_hull_areas_device(
    cugeo_geometry_cuda_result*, CUstream consumer_stream,
    cugeo_geometry_cuda_cuda_grouped_point_hull_area_result_view*, cugeo_geometry_cuda_device_lease**,
    cugeo_geometry_cuda_diagnostic*);
/* Typed device lease for nullable CUGEO_GEOMETRY_CUDA_RESULT_POINT_COORDINATES. x, y, and
 * validity have identical length and selection order. validity is byte-per-row
 * (one for nonempty source Points, zero for NULL or typed empty). */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_result_kind kind;
    cugeo_geometry_cuda_provider provider;
    uint64_t capacity, length;
    const double* x;
    const double* y;
    const uint8_t* validity;
    CUcontext cuda_context;
    int32_t device_ordinal;
    uint32_t reserved0;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_point_coordinate_result_view;
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_result_borrow_point_coordinates_device(cugeo_geometry_cuda_result*, CUstream consumer_stream, cugeo_geometry_cuda_cuda_point_coordinate_result_view*, cugeo_geometry_cuda_device_lease**, cugeo_geometry_cuda_diagnostic*);
/* Typed lease for physical-region-aligned prepared reduction states. Arrays
 * values/valid_counts/validity are accumulator-major with
 * accumulator_count*length entries. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_result_kind kind;
    cugeo_geometry_cuda_provider provider;
    uint64_t capacity, length, accumulator_count;
    const uint64_t* region_rows;
    const int64_t* values;
    const uint64_t* valid_counts;
    const uint8_t* validity;
    CUcontext cuda_context;
    int32_t device_ordinal;
    uint32_t reserved0;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_point_region_reduction_result_view;
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_result_borrow_point_region_reductions_device(
    cugeo_geometry_cuda_result*, CUstream consumer_stream,
    cugeo_geometry_cuda_cuda_point_region_reduction_result_view*, cugeo_geometry_cuda_device_lease**,
    cugeo_geometry_cuda_diagnostic*);
/* Typed lease for per-Point classifications. match_counts and first_regions
 * have point_count entries aligned with Points first_point.. of the request
 * domain. first_regions holds the source region row (selected-index lineage
 * applied) of one TRUE region when match_counts is nonzero and UINT64_MAX
 * otherwise; when match_counts is one it is the only match. Every Point with
 * more than one match appears once in multi_points (ascending offsets relative
 * to first_point); its source region rows are multi_regions[multi_offsets[j],
 * multi_offsets[j+1]), in no specified order. multi_offsets has
 * multi_point_count+1 entries when multi_point_count is nonzero. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_result_kind kind;
    cugeo_geometry_cuda_provider provider;
    uint64_t first_point, point_count, region_count;
    const uint32_t* match_counts;
    const uint64_t* first_regions;
    uint64_t multi_point_count, multi_match_count;
    const uint64_t* multi_points;
    const uint64_t* multi_offsets;
    const uint64_t* multi_regions;
    CUcontext cuda_context;
    int32_t device_ordinal;
    uint32_t reserved0;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_point_region_classification_result_view;
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_result_borrow_point_region_classifications_device(
    cugeo_geometry_cuda_result*, CUstream consumer_stream,
    cugeo_geometry_cuda_cuda_point_region_classification_result_view*, cugeo_geometry_cuda_device_lease**,
    cugeo_geometry_cuda_diagnostic*);
/* NULL is a successful no-op. Otherwise waits for all reads already queued
 * on the lease's consumer stream. Keep that stream live through this call.
 * Success consumes the lease and invalidates its views; failure leaves both
 * live for retry. Enqueue every read before release. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_device_lease_release(cugeo_geometry_cuda_device_lease*, cugeo_geometry_cuda_diagnostic*);
#ifdef __cplusplus
}
#endif
#endif
