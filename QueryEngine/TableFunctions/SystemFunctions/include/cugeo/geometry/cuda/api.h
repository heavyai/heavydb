// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_GEOMETRY_CUDA_API_H
#define CUGEO_GEOMETRY_CUDA_API_H
#include <stdint.h>
#include "cugeo/geometry/cuda/contract_digest.h"

#if defined(_WIN32)
# define CUGEO_GEOMETRY_CUDA_API __declspec(dllimport)
#else
# define CUGEO_GEOMETRY_CUDA_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif

#ifdef __cplusplus
#define CUGEO_GEOMETRY_CUDA_STRUCT_INIT(type) [] { type cugeo_geometry_cuda_struct_init_value_{}; cugeo_geometry_cuda_struct_init_value_.struct_size=sizeof(type); return cugeo_geometry_cuda_struct_init_value_; }()
#else
#define CUGEO_GEOMETRY_CUDA_STRUCT_INIT(type) { .struct_size = sizeof(type) }
#endif
/* Status classes. A caller classifies by status, never by diagnostic text.
 * CUGEO_GEOMETRY_CUDA_CAPACITY is a resource limit: a configured bound, a refused request to
 * the host's device allocator (cugeo_geometry_cuda_device_allocator), or device memory the
 * CUDA runtime or driver cannot supply (cudaErrorMemoryAllocation,
 * CUDA_ERROR_OUT_OF_MEMORY); a smaller unit of work may fit.
 * CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED is host memory exhaustion (std::bad_alloc, or
 * cudaErrorMemoryAllocation from cudaHostAlloc) and a refused request to the
 * host's pinned allocator (cugeo_geometry_cuda_pinned_allocator).
 * CUGEO_GEOMETRY_CUDA_DEVICE_ERROR is every other CUDA or runtime failure
 * and any violated provider invariant; it never reports exhaustion. */
typedef int32_t cugeo_geometry_cuda_status;
enum {
    CUGEO_GEOMETRY_CUDA_SUCCESS=0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR=1, CUGEO_GEOMETRY_CUDA_CAPACITY=2,
    CUGEO_GEOMETRY_CUDA_DEVICE_ERROR=3,
    CUGEO_GEOMETRY_CUDA_UNSUPPORTED=5, CUGEO_GEOMETRY_CUDA_STALE_RESOURCE=6, CUGEO_GEOMETRY_CUDA_CANCELLED=7,
    CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION=8, CUGEO_GEOMETRY_CUDA_WRONG_OWNER=9,
    CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED=10, CUGEO_GEOMETRY_CUDA_NOT_READY=11,
    /* Evaluated mixed-SRID operands; SQLSTATE XX000. */
    CUGEO_GEOMETRY_CUDA_CRS_MISMATCH=12, CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS=13,
    /* A non-finite ST_Buffer distance on an evaluated row that is neither
     * NULL nor EMPTY: SQLSTATE XX000. */
    CUGEO_GEOMETRY_CUDA_NON_FINITE_DISTANCE=14,
    /* ST_Distance/DWithin reaches a ring membership check whose endpoints
     * differ under IEEE XY equality (including NaN): SQLSTATE XX000. */
    CUGEO_GEOMETRY_CUDA_DISTANCE_EVALUATION_FAILED=15,
    /* A demanded geometry row failed evaluation (SQLSTATE XX000); the
     * diagnostic names the original row. Unevaluated rows raise nothing. */
    CUGEO_GEOMETRY_CUDA_GEOMETRY_EVALUATION_FAILED=16
};
typedef uint32_t cugeo_geometry_cuda_provider;
enum { CUGEO_GEOMETRY_CUDA_PROVIDER_DEFAULT=0, CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP=1, CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_OXIDE=2 };
/* Semantic profiles. CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS: planar XY geometry, with
 * the reference versions backends/cuda/contracts/profile.json pins. */
typedef uint32_t cugeo_geometry_cuda_profile;
enum { CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS=1 };
/* Geometry kinds. CUGEO_GEOMETRY_CUDA_ANY is a decode request kind only
 * (cugeo_geometry_cuda_cuda_wkb_column_desc.kind, cugeo_geometry_cuda_cuda_wkt_column_desc.kind,
 * cugeo_geometry_cuda_cuda_geoarrow_desc.kind): the decoder discovers the families in
 * the same structural scan and lays the column out as CUGEO_GEOMETRY_CUDA_POINT or
 * CUGEO_GEOMETRY_CUDA_REGION, or, for a WKB column holding a GeometryCollection row, keeps
 * it as CUGEO_GEOMETRY_CUDA_WKB storage. A decoded geometry never reports CUGEO_GEOMETRY_CUDA_ANY.
 * CUGEO_GEOMETRY_CUDA_WKB handles retain WKB storage. Operations choose a stable Point or
 * Region operand layout from the whole handle's root families; a handle with
 * no present root satisfies either operand kind. Family capability checks
 * apply only to demanded rows after the operation's NULL/selection guards.
 * Demanded collection algorithms return CUGEO_GEOMETRY_CUDA_UNSUPPORTED. */
typedef uint32_t cugeo_geometry_cuda_geometry_kind;
enum { CUGEO_GEOMETRY_CUDA_POINT = 1, CUGEO_GEOMETRY_CUDA_REGION = 2, CUGEO_GEOMETRY_CUDA_ANY = 3, CUGEO_GEOMETRY_CUDA_WKB = 4 };
typedef uint8_t cugeo_geometry_cuda_row_state;
enum { CUGEO_GEOMETRY_CUDA_NULL=0, CUGEO_GEOMETRY_CUDA_EMPTY=1, CUGEO_GEOMETRY_CUDA_NONEMPTY=2 };
typedef uint8_t cugeo_geometry_cuda_dimension;
enum { CUGEO_GEOMETRY_CUDA_XY=0, CUGEO_GEOMETRY_CUDA_XYZ=1, CUGEO_GEOMETRY_CUDA_XYM=2, CUGEO_GEOMETRY_CUDA_XYZM=3 };
/* Family bit F-1 for WKB family F: normalized storage holds families 1..6,
 * WKB storage 1..7. MultiPoint and MultiLineString execute in per-row measures
 * and derivations, exact pair distances and fixed-k nearest queries. Other
 * operations refuse those meanings with CUGEO_GEOMETRY_CUDA_UNSUPPORTED. A storage kind
 * supplies transport, not an implementation of a collection algorithm. */
typedef uint32_t cugeo_geometry_cuda_family_mask;
enum {
    CUGEO_GEOMETRY_CUDA_FAMILY_POINT = 1u << 0,
    CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING = 1u << 1,
    CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON = 1u << 2,
    CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT = 1u << 3,
    CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING = 1u << 4,
    CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON = 1u << 5,
    CUGEO_GEOMETRY_CUDA_FAMILY_GEOMETRYCOLLECTION = 1u << 6
};
typedef uint32_t cugeo_geometry_cuda_axes_mask;
enum { CUGEO_GEOMETRY_CUDA_AXES_MASK_XY=1u << CUGEO_GEOMETRY_CUDA_XY,
       CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ=1u << CUGEO_GEOMETRY_CUDA_XYZ,
       CUGEO_GEOMETRY_CUDA_AXES_MASK_XYM=1u << CUGEO_GEOMETRY_CUDA_XYM,
       CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZM=1u << CUGEO_GEOMETRY_CUDA_XYZM };
typedef uint32_t cugeo_geometry_cuda_geometry_allocation;
enum { CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_PHYSICAL_PIN=1,
       CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_HOST_ALLOCATOR=2 };
typedef uint32_t cugeo_geometry_cuda_assurance;
enum { CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING=0, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID=1, CUGEO_GEOMETRY_CUDA_ASSURANCE_INVALID=2 };
/* The topology predicates are CUGEO_GEOMETRY_CUDA_INTERSECTS through CUGEO_GEOMETRY_CUDA_COVERED_BY and
 * CUGEO_GEOMETRY_CUDA_TOUCHES. Every Point/Region entry point that takes a topology
 * predicate takes CUGEO_GEOMETRY_CUDA_TOUCHES: a Point touches a Polygon/MultiPolygon row
 * exactly on its boundary and never touches a Point (a Point has no
 * boundary). CUGEO_GEOMETRY_CUDA_TOUCHES is not in the advertised cugeo_geometry_cuda_capabilities
 * tuple set. */
typedef uint32_t cugeo_geometry_cuda_operation;
enum { CUGEO_GEOMETRY_CUDA_INTERSECTS=1, CUGEO_GEOMETRY_CUDA_CONTAINS=2, CUGEO_GEOMETRY_CUDA_WITHIN=3, CUGEO_GEOMETRY_CUDA_COVERS=4, CUGEO_GEOMETRY_CUDA_COVERED_BY=5, CUGEO_GEOMETRY_CUDA_DWITHIN=6,
       CUGEO_GEOMETRY_CUDA_TOUCHES=7, CUGEO_GEOMETRY_CUDA_RELATE=8 };
typedef uint32_t cugeo_geometry_cuda_operand_order;
enum { CUGEO_GEOMETRY_CUDA_POINT_REGION=0, CUGEO_GEOMETRY_CUDA_REGION_POINT=1 };
typedef uint32_t cugeo_geometry_cuda_result_kind;
enum { CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS=1, CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_COUNTS=2, CUGEO_GEOMETRY_CUDA_RESULT_SELECTION=3, CUGEO_GEOMETRY_CUDA_RESULT_PAIRS=4,
       CUGEO_GEOMETRY_CUDA_RESULT_POINT_METRICS=5, CUGEO_GEOMETRY_CUDA_RESULT_POINT_COORDINATES=6,
       CUGEO_GEOMETRY_CUDA_RESULT_POINT_PAIR_METRICS=7, CUGEO_GEOMETRY_CUDA_RESULT_REGION_PAIR_AREAS=8,
       CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_POINT_HULL_AREAS=9,
       CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_NEAREST_PAIRS=10,
       CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_KNN_BOUND=11,
       CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_REDUCTIONS=12,
       CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_CLASSIFICATIONS=13, CUGEO_GEOMETRY_CUDA_RESULT_RELATIONS=14 };

/* Selected relation output. requirements uses bits F=1, 0=2, 1=4, 2=8.
 * Matrix mode requires zero requirements; Boolean mode permits any low-four-bit
 * set, including zero. Reserved bytes are zero. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_result_kind result_kind;
    uint8_t requirements[9];
    uint8_t reserved0[7];
    uint64_t reserved[4];
} cugeo_geometry_cuda_relate_request;
typedef uint32_t cugeo_geometry_cuda_qualification;
enum { CUGEO_GEOMETRY_CUDA_IMPLEMENTED_UNQUALIFIED=1, CUGEO_GEOMETRY_CUDA_QUALIFIED=2 };

/* Pointer conventions unless a declaration states an exception: handles and
 * descriptor/output-record pointers are required and borrowed for the call;
 * NULL returns CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR. Caller storage is aligned and readable
 * for inputs, writable for outputs, and stays live through the call.
 * Diagnostics and per-operation statistics and telemetry outputs are optional
 * (NULL); query output records are required. Device spans, callbacks and
 * allocator state follow their descriptor's longer lifetime rules.
 * Successful handle outputs transfer one reference to the caller; release
 * it once, or retain it for each additional owner. Retain/release accept NULL
 * as a no-op. No other use is valid after the final release. */
typedef struct cugeo_geometry_cuda_context cugeo_geometry_cuda_context;
typedef struct cugeo_geometry_cuda_geometry cugeo_geometry_cuda_geometry;
typedef struct cugeo_geometry_cuda_index cugeo_geometry_cuda_index;
typedef struct cugeo_geometry_cuda_result cugeo_geometry_cuda_result;
typedef struct cugeo_geometry_cuda_pair_cursor cugeo_geometry_cuda_pair_cursor;
typedef struct cugeo_geometry_cuda_point_metric_cursor cugeo_geometry_cuda_point_metric_cursor;
typedef struct cugeo_geometry_cuda_point_pair_metric_cursor cugeo_geometry_cuda_point_pair_metric_cursor;
typedef struct cugeo_geometry_cuda_region_pair_cursor cugeo_geometry_cuda_region_pair_cursor;
typedef struct cugeo_geometry_cuda_point_region_nearest_cursor cugeo_geometry_cuda_point_region_nearest_cursor;
typedef struct cugeo_geometry_cuda_point_region_knn_bound_cursor cugeo_geometry_cuda_point_region_knn_bound_cursor;
typedef struct cugeo_geometry_cuda_job cugeo_geometry_cuda_job;

/* Every descriptor begins with struct_size; initialize with CUGEO_GEOMETRY_CUDA_STRUCT_INIT
 * and zero every unassigned field. Larger structures with a zero extension are
 * accepted except for explicitly fixed-size embedded records and arrays.
 * Match CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST at the owning load/context handshake before
 * descriptor use. All reserved fields and flags must be zero. Diagnostics are per call;
 * they are optional, and must also be initialized before use. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_status status;
    cugeo_geometry_cuda_provider provider;
    char message[256];
    uint64_t reserved[2];
} cugeo_geometry_cuda_diagnostic;

typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_provider provider;
    cugeo_geometry_cuda_profile profile;
    cugeo_geometry_cuda_qualification qualification;
    uint32_t reserved0;
    const char* implementation;
    const char* build_contract_json;
    uint64_t reserved[4];
} cugeo_geometry_cuda_build_info_t;

typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_provider provider;
    cugeo_geometry_cuda_profile profile;
    cugeo_geometry_cuda_operation operation;
    cugeo_geometry_cuda_geometry_kind left_geometry;
    cugeo_geometry_cuda_geometry_kind right_geometry;
    cugeo_geometry_cuda_result_kind result_kind;
    cugeo_geometry_cuda_qualification qualification;
    uint32_t reserved0;
    uint64_t reserved[4];
} cugeo_geometry_cuda_capability;

/* A host's device allocator (cugeo_geometry_cuda_context_options.device_allocator). The
 * context copies this struct at creation; user_data and the callbacks must
 * stay valid until release is called. All callbacks may run on any thread
 * using/releasing the context's objects and must not reenter the context. With one,
 * every device byte the
 * context allocates (geometry, indexes, results, cursor pages and execution
 * scratch, including the transient scratch of preparation) comes from
 * allocate, and the provider maps, reserves and trims nothing itself.
 *
 * allocate returns CUGEO_GEOMETRY_CUDA_SUCCESS with *out set to `bytes` of device memory on
 * the context's device, aligned to `alignment` (256), usable in stream order
 * on `stream`. CUGEO_GEOMETRY_CUDA_CAPACITY, or CUGEO_GEOMETRY_CUDA_SUCCESS with a null *out, refuses
 * the allocation: the operation fails, or declines an optional path, exactly
 * as when it passes owned_device_bytes. A refusal may leave
 * cudaErrorMemoryAllocation as the CUDA runtime's last error on the calling
 * thread, as a pool out of device memory does; the provider consumes that
 * error and leaves any other pending error, which fails the operation that
 * meets it. On an integrated device, after a refusal the provider may
 * free the context's kept control-mirror blocks (cugeo_geometry_cuda_pinned_allocator) and
 * call allocate once more for the same request. Any other status is an
 * allocator failure and fails the operation with CUGEO_GEOMETRY_CUDA_DEVICE_ERROR; an
 * allocator reports exhaustion as CUGEO_GEOMETRY_CUDA_CAPACITY. deallocate frees
 * in stream order on the stream of the matching allocate. The provider calls
 * it once its own work on the memory is enqueued on that stream, without
 * waiting for that work, so the allocator must not hand the memory to
 * another stream before that work completes, as a stream-ordered pool does not.
 * release (optional; null means user_data needs no release) is called once,
 * after the context and every child are released and the last allocation
 * made through the allocator is freed; it is not called when
 * cugeo_geometry_cuda_context_create fails.
 *
 * owns (optional) returns nonzero when [pointer, pointer + bytes) lies inside
 * one live allocation made through the host's allocator, by this context or
 * by the host itself. The provider then admits that span as a device span
 * whatever CUDA context or memory pool the driver reports for it; it still
 * refuses managed memory. Without owns, or when it returns 0, a span is
 * admitted by its CUDA context or device_memory_pool as without an
 * allocator.
 *
 * available (optional) returns the bytes allocate can still lend from device
 * memory the allocator holds and has not lent (a pool's free reserve). The
 * provider counts them as free device memory when sizing work, as it counts
 * device_memory_pool's reserve. A known-size Buffer allocation checks the owned
 * budget and allocation plan before asking allocate, which decides physical
 * capacity. Optional accelerator admission may use these reports to decline
 * before allocation. Without available, work sizing counts memory held unlent as
 * used, so a pool holding most of the device leaves the context little room.
 * A report above what allocate then supplies is safe: the refusal is
 * CUGEO_GEOMETRY_CUDA_CAPACITY.
 *
 * Accounting: the context's owned bytes are then the bytes it holds through
 * the allocator, each allocation rounded up to 256 bytes, not physical pages;
 * provider-owned geometry reports CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_HOST_ALLOCATOR. A
 * pool behind the allocator may keep freed blocks; the provider never trims
 * it. owned_device_bytes and owned_device_limit still bound what the
 * provider asks for; the allocator's own refusals are the host's bound. */
struct CUstream_st;
typedef cugeo_geometry_cuda_status (*cugeo_geometry_cuda_device_allocate_fn)(
    void *user_data, uint64_t bytes, uint64_t alignment,
    struct CUstream_st *stream, void **out);
typedef void (*cugeo_geometry_cuda_device_deallocate_fn)(
    void *user_data, void *pointer, uint64_t bytes, uint64_t alignment,
    struct CUstream_st *stream);
typedef void (*cugeo_geometry_cuda_device_allocator_release_fn)(void *user_data);
typedef int32_t (*cugeo_geometry_cuda_device_allocator_owns_fn)(
    void *user_data, const void *pointer, uint64_t bytes);
typedef uint64_t (*cugeo_geometry_cuda_device_allocator_available_fn)(void *user_data);
typedef struct {
    uint32_t struct_size;
    void *user_data;
    cugeo_geometry_cuda_device_allocate_fn allocate;
    cugeo_geometry_cuda_device_deallocate_fn deallocate;
    cugeo_geometry_cuda_device_allocator_release_fn release;
    cugeo_geometry_cuda_device_allocator_owns_fn owns;
    cugeo_geometry_cuda_device_allocator_available_fn available;
    uint64_t reserved[4];
} cugeo_geometry_cuda_device_allocator;

/* A caller's allocator of page-locked host memory for the provider's host
 * staging: the control words its cursors copy back from the device each
 * batch. Without one (cugeo_geometry_cuda_context_options.pinned_allocator null) the
 * provider pins its own with cudaHostAlloc. The context keeps each block that
 * a released cursor or a finished cugeo_geometry_cuda_evaluate_region_pairs_device call
 * hands back, for a later mirror of the same size. A kept block counts in
 * cugeo_geometry_cuda_memory_info.host_reserved_bytes and against host_output_bytes until
 * the context frees it: when an admission needs its bytes, when
 * cudaHostAlloc reports cudaErrorMemoryAllocation, when a mirror of another
 * size needs a new block, or when the context is destroyed. A context's kept
 * blocks never cause a host-budget refusal in that context, and a control
 * mirror's pin fails with CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED only after the context
 * freed its own kept blocks. Only the context's own operations reach them, so
 * one context's kept blocks can make a page-locked allocation fail in another
 * context or in another allocator in the process, such as cudf or RMM. Each
 * context's kept bytes stay within its host_output_bytes. On an integrated
 * device (CU_DEVICE_ATTRIBUTE_INTEGRATED), whose page-locked host memory and
 * device memory are one pool, kept blocks also hold device memory, and they
 * never fail the context's own device work: the context counts them as room
 * when it sizes work, frees them before it sizes work it allocates outside
 * its own buffers when free memory, not the owned budget, bounds the room,
 * and frees them and retries once before a device
 * allocation, through a caller's cugeo_geometry_cuda_device_allocator too, is refused for
 * lack of memory. Another context's allocation does not free them.
 * cugeo_geometry_cuda_memory_info.host_kept_bytes reports a context's kept bytes.
 *
 * allocate returns CUGEO_GEOMETRY_CUDA_SUCCESS with *out set to `bytes` of page-locked host
 * memory with a device address in the context's CUDA context (the device's
 * primary context), aligned to `alignment` (256): memory from cudaHostAlloc
 * or cuMemHostAlloc, or registered with cudaHostRegister, that the context
 * can address (allocated or registered in it, or portable). Any other status,
 * or CUGEO_GEOMETRY_CUDA_SUCCESS with a null *out, refuses the allocation, and the
 * operation fails with CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED; the provider never
 * stages through other memory instead. The first block the context receives
 * is checked (cuPointerGetAttributes, cuMemHostGetDevicePointer); a block
 * that is not page-locked or has no device address is returned through
 * deallocate and the operation fails with CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED.
 * Blocks are not stream-ordered: the provider copies into a block
 * asynchronously on the context's stream, and it calls deallocate once per
 * block, after that stream has
 * completed all of that work, so the allocator may reuse or free the block
 * at once. When the provider cannot
 * synchronize that stream it never returns the block: the block stays the
 * allocator's, lent for the life of the process, and release is not called.
 * Both may be called from any thread that uses or releases the context's
 * objects and must not call back into the context. release (optional; null
 * means user_data needs no release) is called once, after the context and
 * every child are released and the last block is freed; it is not called
 * when cugeo_geometry_cuda_context_create fails. A block counts toward host_output_bytes as
 * a block the provider pins itself does. */
typedef cugeo_geometry_cuda_status (*cugeo_geometry_cuda_pinned_allocate_fn)(
    void *user_data, uint64_t bytes, uint64_t alignment, void **out);
typedef void (*cugeo_geometry_cuda_pinned_deallocate_fn)(
    void *user_data, void *pointer, uint64_t bytes, uint64_t alignment);
typedef void (*cugeo_geometry_cuda_pinned_allocator_release_fn)(void *user_data);
typedef struct {
    uint32_t struct_size;
    void *user_data;
    cugeo_geometry_cuda_pinned_allocate_fn allocate;
    cugeo_geometry_cuda_pinned_deallocate_fn deallocate;
    cugeo_geometry_cuda_pinned_allocator_release_fn release;
    uint64_t reserved[4];
} cugeo_geometry_cuda_pinned_allocator;

typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_provider provider;
    cugeo_geometry_cuda_profile profile;
    int32_t device_ordinal;
    uint32_t flags;
    /* Required nonzero limits. owned_device_bytes bounds this context's own
     * device allocations: geometry, retained indices, outputs and execution
     * scratch; UINT64_MAX leaves them bounded only by free device memory.
     * host_output_bytes bounds retained result exports, copied asynchronous
     * request spans and provider-owned host bookkeeping; output_rows bounds each
     * result capacity. point_tile is also the guaranteed baseline of dense
     * reductions and nearest cursors; within the same bounded
     * transition/cancellation budget a provider may widen only private
     * reduction state and a nearest cursor's query tile, which takes the
     * query lanes its search holds resident on the device within a quarter
     * of the admitted capacity, and reports the admitted value in operation
     * telemetry. Calls in one context serialize their reservations. */
    uint64_t owned_device_bytes, host_output_bytes, output_rows;
    uint64_t point_tile, work_per_launch;
    /* Optional device limit this context shares with its caller; null when
     * owned_device_bytes is the only bound. Called whenever the provider
     * sizes or admits owned device memory, with the bytes the context owns at
     * that moment; returns the most bytes the context may own in total right
     * at the call (the caller's limit less the caller's other allocations). The room
     * the provider sizes work from is then min(owned_device_bytes, that
     * result) less the owned bytes, and never more than the device's free
     * memory. Also called, its result unused, after every change to the
     * owned bytes, so the caller always knows them. It may be called from any
     * thread that uses or releases the context's objects and must not call
     * back into this context. Children retain the context, so it can be
     * called after the caller's last context release: state must stay valid
     * until owned_device_limit_release is called with it (when set), or else
     * until the context and every child are released. */
    uint64_t (*owned_device_limit)(void *state, uint64_t owned_bytes);
    void *owned_device_limit_state;
    /* Optional. Called once with owned_device_limit_state when the context is
     * destroyed (after its last child), the last use of the state. Not called
     * when cugeo_geometry_cuda_context_create fails: the state is still the caller's. */
    void (*owned_device_limit_release)(void *state);
    /* Optional CUmemoryPool on device_ordinal from which the caller
     * allocates device spans it passes to this context. The driver reports
     * no CUDA context for pool memory, so such spans are admitted by their
     * pool instead; spans of any other pool are refused. The pool's free
     * reserve counts as free device memory for admission and sizing.
     * Without device_allocator the provider trims the pool (cuMemPoolTrimTo)
     * when one of its own allocations needs that memory; with one it never
     * does. The pool must stay valid as long as owned_device_limit_state. */
    void *device_memory_pool;
    /* Optional (null: the provider maps its own device memory). See
     * cugeo_geometry_cuda_device_allocator. */
    const cugeo_geometry_cuda_device_allocator *device_allocator;
    /* Optional (null: the provider pins its own host staging). See
     * cugeo_geometry_cuda_pinned_allocator. */
    const cugeo_geometry_cuda_pinned_allocator *pinned_allocator;
    uint64_t reserved[4];
} cugeo_geometry_cuda_context_options;

typedef uint8_t cugeo_geometry_cuda_srid_mode;
enum { CUGEO_GEOMETRY_CUDA_SRID_UNIFORM = 0, CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE = 1 };

/* A geometry version (hi, lo), its SRID and the caller's validity evidence.
 * UNIFORM binds every present row to srid. PER_VALUE requires srid=0 and
 * one normalized numeric label in each present row's row_srid entry; zero
 * then supplies no uniform-label guarantee. EMPTY rows retain their labels.
 * assurance is CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING (no evidence: unchecked data),
 * CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID (every row is OGC-valid, by a validity check or a
 * declaration the caller owns; it holds for version (assurance_hi,
 * assurance_lo), which must equal (hi, lo)) or CUGEO_GEOMETRY_CUDA_ASSURANCE_INVALID (the
 * caller knows a row is invalid). Decoding and layout checks never establish
 * VALID. No operation requires VALID: every operation accepts each tag and
 * answers invalid polygons as contracts/validity.md states. Any other tag,
 * or VALID bound to another version, is CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR. */
typedef struct {
    uint64_t hi, lo, assurance_hi, assurance_lo;
    cugeo_geometry_cuda_assurance assurance;
    int32_t srid;
    cugeo_geometry_cuda_srid_mode srid_mode;
} cugeo_geometry_cuda_geometry_identity;

typedef uint32_t cugeo_geometry_cuda_geometry_flags;
enum {
    /* WKB root SRIDs are storage bytes; identity.srid or row_srid binds. */
    CUGEO_GEOMETRY_CUDA_GEOMETRY_STORAGE_EXPLICIT_SRID = 1u << 0
};

/* Immutable four-binary64-slot XY/Z/M records; unused slots are preserved.
 * Point: vertices=rows, parts=rings=0; offset/family pointers must be null.
 * Region: row_parts[rows+1], part_rings[parts+1], ring_coordinates[rings+1],
 * families[rows] (1 Point, 2 LineString, 3 Polygon, 4 MultiPoint,
 * 5 MultiLineString, 6 MultiPolygon). A row holds one part per member: a
 * Point, LineString or Polygon row one part when NONEMPTY and none when EMPTY;
 * a MultiPoint, MultiLineString or MultiPolygon row one part per member, its
 * EMPTY members included. A Point or MultiPoint member's part holds one
 * single-vertex sequence, a LineString or MultiLineString member's part one
 * open sequence of at least two vertices, a Polygon or MultiPolygon member's
 * part one or more closed rings of at least four. An EMPTY member of a Multi
 * row is a ringless part (part_rings[p] == part_rings[p + 1]); no sequence is
 * empty and no NaN stands for a member. NULL rows hold no part. A row is
 * NONEMPTY exactly when it holds a vertex, so an EMPTY Multi row keeps its
 * ringless parts (MULTIPOINT(EMPTY, EMPTY) has two parts, MULTIPOINT EMPTY
 * none). A Point row of a column mixing Points with other families is family
 * 1. states/dimensions have rows entries. Upload accepts families 1, 2, 3 and
 * 6; the WKB decoder and a fill (cuda_interop.h) also emit or accept 4 and 5,
 * with operation admission as cugeo_geometry_cuda_family_mask specifies. Coordinates have
 * vertices*4 entries. All spans remain valid through upload;
 * the caller may free/mutate them after successful return. The library copies
 * them to owned device storage. identity's assurance is the caller's
 * (cugeo_geometry_cuda_geometry_identity); finite and layout validation never infer it. */
/* CUGEO_GEOMETRY_CUDA_WKB stores complete WKB/EWKB records, including nested collections.
 * wkb_offsets has rows+1 Int64 entries, starts at zero and ends exactly at
 * wkb_payload_bytes. states/dimensions/families have rows entries describing
 * roots; NULL is family 0 and XY. Present roots use families 1..7. Every member
 * has its parent's axes. Sorted unique wkb_nan_points UInt64 offsets name
 * payload-relative Point headers with NONEMPTY NaN XY, including nested Points.
 * Missing ambiguous claims cannot be inferred from bytes. parts/empty_parts
 * (info) count leaf/EMPTY leaf parts, rings counts Polygon rings, vertices
 * counts logical vertices (EMPTY Points contribute none, claimed Points one).
 * Normalized coordinate/offset spans and stride are zero/null for WKB; WKB
 * spans are zero/null for normalized kinds. A zero-byte span has a null pointer.
 * WKB is constructed with fill_device, not host upload or ordinary WKB decode.
 * Coordinate units are unchanged. The caller retains/reapplies CRS, edges and
 * unit declarations through its Arrow schema owner. In PER_VALUE mode row_srid
 * has rows entries and row_srid_bytes=rows*4: each present row, EMPTY included,
 * has a normalized label in 0..999999. NULL labels are unread. UNIFORM mode
 * has no label span. Identity and labels own no arbitrary schema metadata.
 * With CUGEO_GEOMETRY_CUDA_GEOMETRY_STORAGE_EXPLICIT_SRID, the binding (identity.srid, or
 * row_srid in PER_VALUE mode) overrides embedded root SRIDs. This flag is
 * valid only for WKB storage; unknown bits are CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_geometry_kind kind;
    cugeo_geometry_cuda_geometry_flags flags;
    uint64_t rows, parts, rings, vertices;
    uint64_t coordinate_stride_bytes; /* exactly 32 for this provider */
    uint64_t coordinates_bytes, states_bytes, dimensions_bytes, families_bytes;
    uint64_t row_parts_bytes, part_rings_bytes, ring_coordinates_bytes;
    const double* coordinates;
    const cugeo_geometry_cuda_row_state* states;
    const cugeo_geometry_cuda_dimension* dimensions;
    const uint8_t* families;
    const uint64_t* row_parts;
    const uint64_t* part_rings;
    const uint64_t* ring_coordinates;
    uint64_t wkb_offsets_bytes, wkb_payload_bytes, wkb_nan_points_bytes;
    const int64_t *wkb_offsets;
    const uint8_t *wkb_payload;
    const uint64_t *wkb_nan_points;
    cugeo_geometry_cuda_geometry_identity identity;
    const int32_t* row_srid;
    uint64_t row_srid_bytes;
    uint64_t reserved[4];
} cugeo_geometry_cuda_geometry_desc;

typedef uint32_t cugeo_geometry_cuda_geometry_storage_facts;
enum { CUGEO_GEOMETRY_CUDA_GEOMETRY_COLLECTION_ROOTS_EMPTY = 1 };

/* Immutable geometry authority captured only after provider validation succeeds.
 * family_mask is POINT for point resources; region resources report the union of
 * the families of their rows (Point, LineString, Polygon, MultiPolygon) and
 * report zero when empty. axes_mask is the union of dimensions observed in rows
 * and is zero when empty. A filled geometry (cugeo_geometry_cuda_geometry_fill_device)
 * reports its shape's family_mask and axes_mask instead. These masks can
 * count NULL rows, which a reader lays out in a family and XY.
 * present_family_mask and present_axes_mask are the union of the families and
 * of the dimensions of the rows that are not NULL (EMPTY rows included), zero
 * when no row is: a NULL row never sets them. A gather of no row
 * (cugeo_geometry_cuda_cuda_geometry_gather_device) reports the union of its sources'
 * present masks, so the rows a selection drops still decide them, however
 * the rows were split between geometries. A GeoArrow import whose row
 * validity leaves its null count unknown (-1) reports its type as present
 * when it has rows. empty_parts is the
 * number of ringless parts (EMPTY Multi members, cugeo_geometry_cuda_geometry_desc) among
 * the geometry's parts, whichever call published it, and zero for point
 * resources. Every geometry retains its device storage, which source bindings
 * may share by reference. WKB reports its exact root masks and logical leaf inventory;
 * NULL contributes XY and no family, so an all-NULL column has family_mask 0.
 * storage_facts carries CUGEO_GEOMETRY_CUDA_GEOMETRY_COLLECTION_ROOTS_EMPTY only after
 * verification that every GeometryCollection root is EMPTY (including
 * collections of EMPTY members). Unverified stream-ordered WKB has no facts.
 * The SDK WKB validator certifies this from actual structure and row state;
 * normalized storage has no collection roots. No caller-supplied claim grants
 * this fact. Gather/selection and relabel report the resulting storage's facts.
 * wkb_payload_bytes is the exact stored byte extent, zero for normalized kinds.
 * Export may change header sizes when converting ISO/EWKB. Its owned bytes are a physical pin footprint
 * (PHYSICAL_PIN evidence) and can overlap another resource sharing the same page; with a device allocator
 * (HOST_ALLOCATOR evidence) they are the bytes held through it, never shared. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_provider provider;
    cugeo_geometry_cuda_profile profile;
    cugeo_geometry_cuda_geometry_kind kind;
    cugeo_geometry_cuda_family_mask family_mask;
    cugeo_geometry_cuda_axes_mask axes_mask;
    cugeo_geometry_cuda_family_mask present_family_mask;
    cugeo_geometry_cuda_axes_mask present_axes_mask;
    cugeo_geometry_cuda_geometry_allocation allocation_evidence;
    cugeo_geometry_cuda_geometry_storage_facts storage_facts;
    uint64_t rows, parts, rings, vertices, empty_parts;
    cugeo_geometry_cuda_geometry_identity identity;
    uint64_t owned_device_bytes;
    uint64_t wkb_payload_bytes;
    uint64_t reserved[4];
} cugeo_geometry_cuda_geometry_info;

typedef uint32_t cugeo_geometry_cuda_group_keys_form;
enum { CUGEO_GEOMETRY_CUDA_GROUP_KEYS_VALUES=0, CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS=1 };
/* With form CUGEO_GEOMETRY_CUDA_GROUP_KEYS_VALUES, keys are independent of geometry: index
 * preparation copies these host spans, and changing keys requires preparing a
 * new index, while geometry can be reused.
 * form CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS gives row i key i, every row valid:
 * values and validity are null, rows equals the geometry's rows, and the
 * index's key version (cugeo_geometry_cuda_index_info key_version_hi/lo) is the geometry's
 * identity; version_hi/lo must be zero. form CUGEO_GEOMETRY_CUDA_GROUP_KEYS_VALUES reads
 * values, validity and version as given. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_group_keys_form form;
    uint32_t reserved0;
    const int64_t* values;
    const uint8_t* validity;
    uint64_t rows, version_hi, version_lo;
    uint64_t reserved[4];
} cugeo_geometry_cuda_group_keys;

/* cugeo_geometry_cuda_evaluate_pairs: CUGEO_GEOMETRY_CUDA_INTERSECTS between a Point geometry and a
 * region-layout geometry of Polygon/MultiPolygon rows only (other families,
 * a Point regions operand included, are CUGEO_GEOMETRY_CUDA_UNSUPPORTED). */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_operation operation;
    uint32_t flags;
    /* One original region row per point; UINT64_MAX denotes a missing operand.
     * Order and duplicates are preserved. Targets are copied before return. */
    const uint64_t* targets;
    uint64_t target_count;
    uint64_t reserved[4];
} cugeo_geometry_cuda_pairs_request;

/* The handles always identify points then regions; operand_order defines SQL
 * left/right orientation. regions is a region-layout geometry of Polygons,
 * MultiPolygons and Point rows of a mixed column, or a Point geometry (its
 * rows pair as single-vertex rows: two Points intersect, contain, lie within,
 * cover and are covered by each other exactly when their coordinates are
 * equal, -0 equal to 0, and never touch; a NONEMPTY row with NaN or infinite
 * X or Y makes the call CUGEO_GEOMETRY_CUDA_UNSUPPORTED); other region families are
 * CUGEO_GEOMETRY_CUDA_UNSUPPORTED. One output per point; targets preserve order and
 * duplicates. Missing targets (UINT64_MAX) and NULL operands yield NULL.
 * All five operations are strict before CRS checks. Covers checks typed empty
 * before CRS; the other four check CRS before typed empty. Matching-CRS typed
 * empties yield false. Any CRS error rejects the entire result. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_operation operation;
    cugeo_geometry_cuda_operand_order operand_order;
    const uint64_t* targets;
    uint64_t target_count;
    uint64_t reserved[4];
} cugeo_geometry_cuda_point_region_request;

/* Bounded scalar-region filter used by native query composition. The literal
 * handle contains one or more regions, but literal_row must select one
 * nonempty XY Polygon. rows may contain XY Polygon or MultiPolygon values.
 * The output is an all-valid CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS mask aligned with
 * [first_row, first_row+row_count): true means ST_Intersects is true, as the
 * region-pair cursor decides it (cugeo_geometry_cuda_region_pair_request); false includes
 * SQL NULL and typed empty rows and is therefore directly usable as a WHERE
 * filter. Present rows retain strict SRID compatibility checks.
 * An orientation outside the exact numeric envelope (as for CUGEO_GEOMETRY_CUDA_INTERSECTS
 * of the region-pair cursor) fails the call with CUGEO_GEOMETRY_CUDA_UNSUPPORTED naming
 * the source row. This is not a general region/region pairing API. */
typedef struct {
    uint32_t struct_size;
    uint32_t flags, reserved0;
    uint64_t literal_row, first_row, row_count;
    uint64_t reserved[4];
} cugeo_geometry_cuda_literal_region_intersects_request;

/* Fused scalar-region Point count: one exact Point/Region topology predicate
 * (Intersects/Contains/Within/Covers/CoveredBy/Touches) or ST_DWithin between every
 * Point row in [first_point, first_point+point_count) and the single region
 * row region_row, reduced to the global count of TRUE results. operand_order is the SQL
 * orientation exactly as in
 * cugeo_geometry_cuda_evaluate_point_region, and semantics match it pair by pair: strict
 * NULL yields no row (a NULL region row therefore counts zero), typed empties
 * are false, and any present pair crossing SRIDs rejects the whole call with
 * CUGEO_GEOMETRY_CUDA_CRS_MISMATCH. regions is a region-layout geometry whose rows are
 * Polygons, MultiPolygons or the Point rows of a mixed column (family 1: a
 * Point row relates to the Point by coordinate equality, and its distance is
 * the Point/Point distance); other families are CUGEO_GEOMETRY_CUDA_UNSUPPORTED. For
 * topology operations flags and reserved words must be zero.
 *
 * CUGEO_GEOMETRY_CUDA_DWITHIN takes exactly one radius flag. CUGEO_GEOMETRY_CUDA_SCALAR_REGION_RADIUS:
 * reserved[0] holds the IEEE-754 binary64 bits of the scalar radius (any
 * payload: -0, NaN and infinities are evaluated as the pairs classifier
 * does). CUGEO_GEOMETRY_CUDA_SCALAR_REGION_NULL_RADIUS: a SQL NULL radius (every row NULL,
 * nothing evaluated); reserved[0] must be zero. The value equals
 * cugeo_geometry_cuda_evaluate_dwithin_pairs with the region row broadcast, pair by pair:
 * NULL Point/region/radius -> NULL; else a negative radius fails the whole
 * call with CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS (before CRS); else CRS; typed empties FALSE.
 * The CRS message names the operands in operand_order. Other flag bits and
 * reserved0/reserved[1..3] must be zero.
 *
 * The call is blocking; a non-null count is zeroed on entry and receives the
 * TRUE count only on success. A requested Boolean mask retains its full output. */
typedef uint32_t cugeo_geometry_cuda_scalar_region_flags;
enum { CUGEO_GEOMETRY_CUDA_SCALAR_REGION_RADIUS=1u, CUGEO_GEOMETRY_CUDA_SCALAR_REGION_NULL_RADIUS=2u };
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_operation operation;
    cugeo_geometry_cuda_operand_order operand_order;
    uint64_t region_row, first_point, point_count;
    cugeo_geometry_cuda_scalar_region_flags flags;
    uint32_t reserved0;
    uint64_t reserved[4];
} cugeo_geometry_cuda_scalar_region_point_count_request;

/* Fused Point-column / singleton-Point metric filter for bounded query
 * composition. literal_row selects one materialized Point. The source domain is
 * [first_row, first_row+row_count). The admitted radius profile is exact finite
 * binary64 0 <= radius < FLT_MAX. DWithin selection equals nonNULL ST_Distance <=
 * radius in this profile;
 * negative zero is admitted.
 *
 * Strict NULL suppresses radius and CRS checks. With at least one present pair,
 * negative radius precedes fused-profile admission, then CRS, then typed-empty
 * handling; therefore negative infinity reports CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS, while
 * NaN and positive infinity report CUGEO_GEOMETRY_CUDA_UNSUPPORTED. A typed empty or
 * unchanged FLT_MAX distance sentinel emits no row.
 *
 * flags may carry CUGEO_GEOMETRY_CUDA_POINT_METRIC_UNBOUNDED, which removes the radius: radius
 * must then be zero, no radius check applies, and every present nonempty pair
 * whose Point/Point accumulator (contracts/distance-pairs.md) is below the
 * FLT_MAX sentinel is emitted. Those are exactly the rows whose ST_Distance is
 * non-NULL (NULL operands, typed empties and the sentinel make ST_Distance
 * NULL), so the NULL-distance row count of the window is row_count minus the
 * emitted total. The CRS check is unchanged: with at least one present pair a
 * differing SRID fails with CUGEO_GEOMETRY_CUDA_CRS_MISMATCH.
 * Output pages contain original source row IDs and exact binary64 distances.
 */
typedef uint32_t cugeo_geometry_cuda_point_metric_flags;
enum { CUGEO_GEOMETRY_CUDA_POINT_METRIC_UNBOUNDED = 1u << 0 };
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_point_metric_flags flags;
    uint32_t reserved0;
    uint64_t literal_row, first_row, row_count;
    double radius;
    uint64_t reserved[4];
} cugeo_geometry_cuda_point_metric_filter_request;

/* Row-aligned Point x Point 2D metric. Both decoded Point columns must have
 * the same complete row domain. The cursor emits exactly one occurrence for
 * every row in [first_row, first_row + row_count), preserving row order and
 * original uint64 identity. It never filters, drops, broadcasts, or accepts a
 * radius. NULL on either side produces an invalid result. If neither side is
 * NULL and either Point is EMPTY, the result is valid +0. Otherwise the value
 * is the length of the segment between the Points, the exact binary64
 * sqrt(dx*dx + dy*dy) sequence over X/Y; with CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_DISTANCE
 * in flags it is ST_Distance's Point/Point accumulator
 * (contracts/distance-pairs.md): +0 for IEEE-equal finite Points, the same
 * sequence on the differences scaled by 2^600 and scaled back where the sum
 * is below DBL_MIN, and the FLT_MAX sentinel for a NaN or infinite
 * coordinate or a value not below it. With CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_SPHERE it
 * is the great-circle central angle in radians between the Points read as
 * longitude/latitude degrees on the unit sphere (PostGIS's sphere_distance,
 * contracts/point-pair-metric.md); the two flags together are a descriptor
 * error. CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_GEOGRAPHY, only beside SPHERE, first casts
 * each Point to geography as PostGIS does, reducing out-of-range ordinates
 * in degrees and reading SRID 0 as 4326 in the SRID check. Z/M are ignored. A differing SRID fails creation when any
 * declared row has two present operands, including typed empties. With
 * GEOGRAPHY, such a row either of whose SRIDs is not 4326 (0 read as 4326)
 * fails creation with CUGEO_GEOMETRY_CUDA_UNSUPPORTED instead; labels are read per row, so
 * per-value labels may mix 0 and 4326. Strict NULL pairs suppress both. */
typedef uint32_t cugeo_geometry_cuda_point_pair_metric_flags;
enum {
    CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_DISTANCE = 1u << 0,
    CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_SPHERE = 1u << 1,
    CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_GEOGRAPHY = 1u << 2
};
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_point_pair_metric_flags flags;
    uint32_t reserved0;
    uint64_t first_row, row_count;
    uint64_t reserved[4];
} cugeo_geometry_cuda_point_pair_metric_request;

/* Prepared Region pair cursor: every row pair (l, r) of a left row l in the
 * index-local domain [left_offset,left_offset+left_count) of the `left`
 * prepared index and a row r of the complete `right` prepared index whose
 * geometries satisfy `operation`. Rows are any executable region-layout
 * family (Point rows of a mixed column, LineString, Polygon, MultiPolygon;
 * no index holds a MultiPoint or MultiLineString geometry); NULL and EMPTY
 * rows never pair. Each qualifying ordered
 * pair is emitted exactly once (a self-join with both handles naming one
 * index emits (a, b) and (b, a) as two pairs under KEY_NONE). Emitted IDs
 * are original source-row IDs of each side's geometry; selected/compacted
 * indices therefore preserve lineage rather than exposing compact row order.
 * Pairs are emitted in left-row order, and within one left row in a
 * deterministic order of the right index's traversal.
 *
 * key_relation:
 *  - KEY_NONE: no key comparison; `left` and `right` may be different
 *    indexes (a two-input join) or the same one.
 *  - KEY_STRICT_ASCENDING: a self-join over one index (`left` and `right`
 *    must be the same handle) with its copied signed-Int64 keys: SQL key
 *    semantics before exact geometry refinement, so NULL keys and equal keys
 *    do not qualify, while arbitrary key order and duplicate key values are
 *    supported. expected_key_version_* must match the index's key version.
 *    Under KEY_NONE they must be zero.
 *
 * XY predicate rules and reference divergences are defined in
 * contracts/region-pair-predicates.md, "XY topology".
 * Candidate boxes are outward fp32 boxes over all vertices. Containment screening
 * requires the container's box to hold the other row's predicate box; Touches and
 * Intersects require candidate boxes that meet. Predicate boxes cover areal shells
 * and all vertices of other families, rounded outward to fp32. Refinement requires
 * the container's predicate box to hold the other's for containment, or the two
 * predicate boxes to meet for Touches and Intersects.
 * Any assurance tag is taken; an invalid polygon is the point set of its shells
 * less their holes, each ring even-odd, with every ring's edges as boundary,
 * and its containment and Touches answers are those of this construction
 * (contracts/validity.md). An incompatible evaluated pair fails creation with
 * CUGEO_GEOMETRY_CUDA_CRS_MISMATCH. NULL pairs do not evaluate; Covers also returns FALSE
 * for an EMPTY pair before checking labels. The diagnostic names the family
 * and SRID in SQL argument order. Uniform inputs name each side's first
 * non-NULL row (first nonempty under Covers); per-value inputs name an
 * incompatible pair without a witness ordering guarantee. A coordinate
 * outside the exact numeric envelope fails the page with
 * CUGEO_GEOMETRY_CUDA_UNSUPPORTED, naming the source pair: under ST_Intersects when an
 * orientation it needs leaves the envelope; under any other topology
 * operation whenever a candidate pair holds a coordinate that is non-finite or whose
 * magnitude is outside [2^-380, 2^400] (zero excepted). An orientation leaves
 * the envelope only when a coordinate is non-finite, a coordinate difference
 * or a product of two overflows, or the determinant is at most about
 * 3.3e-16 times the sum of its two products' magnitudes plus 2^-1073 while a
 * product of coordinate differences or of their rounding errors has a
 * binary exponent outside [-895, 895]; rows whose coordinates are all zero
 * or of magnitude in [2^-380, 2^400] never leave it.
 *
 * CUGEO_GEOMETRY_CUDA_DWITHIN pairs the rows whose planar distance accumulator
 * (contracts/distance-pairs.md) is at most `radius`: candidates are the rows
 * whose boxes lie within `radius` of each other (a directed-down box gap
 * less a magnitude guard; every pair once radius >= FLT_MAX), refined by
 * the exact accumulator, which has no numeric envelope. A NaN radius pairs
 * nothing. The accumulator is measured in SQL argument order,
 * ST_DWithin(left, right), unless CUGEO_GEOMETRY_CUDA_REGION_PAIR_RIGHT_FIRST names
 * ST_DWithin(right, left). Creation fails with CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS
 * ("Tolerance cannot be less than zero\n") for a radius below zero (-0 is
 * zero), before the SRID check, when the left domain and the right index
 * both hold a non-NULL row; the SRID diagnostic carries the reference's
 * mixed-SRID message prefix for ST_DWithin. `radius` and the flag must be
 * zero under every other operation.
 *
 * CUGEO_GEOMETRY_CUDA_REGION_PAIR_FIRST_MATCH (CUGEO_GEOMETRY_CUDA_INTERSECTS under KEY_NONE only;
 * CUGEO_GEOMETRY_CUDA_UNSUPPORTED otherwise) emits, for each left row with a qualifying
 * pair, exactly one of its pairs: the left rows emitted are those of the
 * complete pair bag, and the right row of each is unspecified. Creation
 * counts no candidates, and the cursor walks the BVH (BINARY_BVH, decline
 * NONE); each left row stops its traversal and refinement at its first
 * exact match. A pair outside the numeric envelope never fails the page:
 * a left row with no match and such a candidate is refused, and
 * refused_left_rows (cugeo_geometry_cuda_region_pair_cursor_telemetry) counts it. When
 * refused_left_ids and refused_right_ids are set (device arrays of the
 * cursor's CUDA context with refused_capacity entries each, at least one;
 * refused_ids_stream is an explicit stream of that context; all four or none,
 * under FIRST_MATCH only; CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR otherwise), each next first
 * waits in stream order for the work refused_ids_stream holds when it is
 * called, then writes the source rows of one refused pair of each left row it
 * refuses at [0, k) of the arrays, k being that next's refused_left_rows,
 * at most refused_capacity: a next ends before a batch whose rows could
 * exceed it. It has written them when it returns. The caller keeps the
 * arrays valid until the cursor is released.
 *
 * expected_left_identity / expected_right_identity
 * fail closed (CUGEO_GEOMETRY_CUDA_STALE_RESOURCE) if a semantic plan is paired with a
 * different immutable geometry version. */
typedef uint32_t cugeo_geometry_cuda_region_pair_key_relation;
enum { CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING = 1, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE = 2 };
typedef uint32_t cugeo_geometry_cuda_region_pair_flags;
enum { CUGEO_GEOMETRY_CUDA_REGION_PAIR_RIGHT_FIRST = 1, CUGEO_GEOMETRY_CUDA_REGION_PAIR_FIRST_MATCH = 2 };
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_operation operation;
    cugeo_geometry_cuda_region_pair_key_relation key_relation;
    cugeo_geometry_cuda_region_pair_flags flags;
    uint32_t reserved0;
    uint64_t left_offset, left_count;
    double radius;
    cugeo_geometry_cuda_geometry_identity expected_left_identity;
    cugeo_geometry_cuda_geometry_identity expected_right_identity;
    uint64_t expected_key_version_hi, expected_key_version_lo;
    uint64_t* refused_left_ids;
    uint64_t* refused_right_ids;
    struct CUstream_st* refused_ids_stream;
    uint64_t refused_capacity;
    uint64_t reserved[1];
} cugeo_geometry_cuda_region_pair_request;

/* Exact nearest-neighbor pair selection. ALL_MINIMUM admits planar XY Point
 * and Polygon/MultiPolygon pairs, with k=0. It emits every occurrence at the
 * exact native binary64 minimum below FLT_MAX; HAS_CUTOFF applies the inclusive
 * finite nonnegative max_distance. NULL/EMPTY never matches. A nonempty query
 * with no bounded minimum refuses with CUGEO_GEOMETRY_CUDA_UNSUPPORTED unless a cutoff
 * strictly below FLT_MAX decides exclusion. Queries retain source order;
 * partners within a query are unordered. The reference distance band qualifies
 * comparisons only and never widens native equality or cutoff.
 * FIXED_K uses flags=0 and max_distance=0 and retains the following contract.  The query domain is
 * [first_query,first_query+query_count) of the query geometry, of any family
 * in either layout; the target domain is the complete immutable prepared
 * index (any indexable family, a Point-layout column's included).  Each
 * distance is the exact planar ST_Distance(query, target).
 * PLANAR is the only admitted distance mode in this profile.  SPHEROID is an
 * explicit fail-closed spelling of ST_KNN's fourth argument and is not a tie
 * mode.  Every non-NULL/nonempty query emits min(k, eligible targets) rows.
 * NULL/empty targets, nonfinite exact distances and pairs whose ST_Distance
 * is NULL are ineligible; duplicate target rows remain distinct.  Output
 * order is query row, exact distance, then original target row identity,
 * and the same order selects: of several targets at the k-th distance, the
 * ones with the smallest original target rows are emitted.  SQL's ORDER BY
 * distance LIMIT k leaves that choice to the engine (a query projecting a
 * target column observes it); this contract fixes it.  Both expected identities
 * bind this request to immutable source versions; row extents alone never
 * authorize reuse. */
typedef uint32_t cugeo_geometry_cuda_knn_distance_mode;
enum { CUGEO_GEOMETRY_CUDA_KNN_PLANAR=1, CUGEO_GEOMETRY_CUDA_KNN_SPHEROID=2 };
typedef uint32_t cugeo_geometry_cuda_nearest_selection;
enum { CUGEO_GEOMETRY_CUDA_NEAREST_FIXED_K=0, CUGEO_GEOMETRY_CUDA_NEAREST_ALL_MINIMUM=1 };
typedef uint32_t cugeo_geometry_cuda_nearest_flags;
enum { CUGEO_GEOMETRY_CUDA_NEAREST_HAS_CUTOFF=1 };
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_knn_distance_mode distance_mode;
    cugeo_geometry_cuda_nearest_flags flags;
    cugeo_geometry_cuda_nearest_selection selection;
    uint64_t first_query, query_count, k;
    cugeo_geometry_cuda_geometry_identity expected_query_identity;
    cugeo_geometry_cuda_geometry_identity expected_region_identity;
    double max_distance;
    uint64_t reserved[3];
} cugeo_geometry_cuda_point_region_nearest_request;

/* Per-query certificate bounding one aggregate of the k nearest outputs of the
 * exact nearest request with the same fields: the PostgreSQL float8 AVG or SUM
 * of their exact distances, consumed in the exact cursor's ascending-distance
 * order, or their MIN or MAX. Target eligibility, identity and duplicate-row
 * semantics match the exact nearest request, and 1 <= k <= INT32_MAX.
 * An UPPER certificate is never below the successful exact value and a LOWER
 * one never above it; AVG and SUM certificates also prove that the float8
 * transition cannot overflow. Every certificate assumes the query has exactly
 * k eligible outputs, and a query that cannot be proved to have them is
 * unproved. Unproved rows carry +INFINITY (UPPER) or -INFINITY (LOWER) and must
 * be exact-evaluated, never ranked or pruned. Only UPPER < finite_threshold or
 * LOWER > finite_threshold may reject; equality and a NaN threshold remain
 * candidates. A certificate is a per-query scalar, not an aggregate result: it
 * may suppress exact work only for a group proved to contain exactly one query
 * row. Every query row is emitted once. */
typedef uint32_t cugeo_geometry_cuda_knn_bound_aggregate;
enum { CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG=1, CUGEO_GEOMETRY_CUDA_KNN_BOUND_SUM=2,
       CUGEO_GEOMETRY_CUDA_KNN_BOUND_MIN=3, CUGEO_GEOMETRY_CUDA_KNN_BOUND_MAX=4 };
typedef uint32_t cugeo_geometry_cuda_knn_bound_direction;
enum { CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER=1, CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER=2 };
/* flags is a subset of CUGEO_GEOMETRY_CUDA_KNN_BOUND_TIGHT | CUGEO_GEOMETRY_CUDA_KNN_BOUND_VERTICES.
 * TIGHT asks for tighter UPPER certificates (witnesses keyed over every
 * target) at a higher per-row cost; VERTICES implies TIGHT and also refines
 * loose witnesses by polygon vertices, at a higher cost still. They suit a
 * selected domain whose ordinary certificates were too loose, never change
 * the certificate contract and have no effect on LOWER. */
typedef uint32_t cugeo_geometry_cuda_knn_bound_flags;
enum { CUGEO_GEOMETRY_CUDA_KNN_BOUND_TIGHT=1, CUGEO_GEOMETRY_CUDA_KNN_BOUND_VERTICES=2 };
/* lower_range (LOWER only; UPPER requires 0): a positive finite value lets
 * each query stop ranking targets beyond it. Targets whose proved lower
 * distance exceeds lower_range count as lower_range, so the result is still
 * a LOWER certificate, equal to the unlimited one whenever the query's k
 * smallest proved lower distances are at most lower_range. A consumer that
 * prunes rows whose LOWER exceeds a threshold T prunes the same rows with a
 * range above T for MIN and MAX, and for SUM and AVG with one above T and
 * k*T respectively by a relative margin exceeding (k+1)*2^-53, which covers
 * the fold's downward rounding. Any range keeps the result a valid LOWER, so
 * a smaller one only prunes less. 0 or +INFINITY ranks every target. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_knn_distance_mode distance_mode;
    cugeo_geometry_cuda_knn_bound_flags flags;
    cugeo_geometry_cuda_knn_bound_aggregate aggregate;
    cugeo_geometry_cuda_knn_bound_direction direction;
    uint64_t first_query, query_count, k;
    cugeo_geometry_cuda_geometry_identity expected_query_identity;
    cugeo_geometry_cuda_geometry_identity expected_region_identity;
    double lower_range;
    uint64_t reserved[4];
} cugeo_geometry_cuda_point_region_knn_bound_request;

typedef uint32_t cugeo_geometry_cuda_pair_mode;
enum { CUGEO_GEOMETRY_CUDA_PAIR_ALIGNED=1, CUGEO_GEOMETRY_CUDA_PAIR_INDEXED=2, CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_POINT=3, CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_REGION=4 };
/* Aligned requires equal input row counts. Broadcast requires the named side
 * to contain exactly one row, even when the other side is empty. pair_count is
 * the aligned count or nonsingleton count. Neither mode accepts index maps.
 * Indexed accepts two host maps of pair_count uint64 entries; UINT64_MAX marks
 * a missing operand on either side. Both maps and duplicates retain input order.
 * Empty indexed requests may omit maps. All unused pointers/lengths are zero.
 * The operations, operand orders and regions operands (a Point geometry
 * included) are cugeo_geometry_cuda_point_region_request's. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_operation operation;
    cugeo_geometry_cuda_operand_order operand_order;
    cugeo_geometry_cuda_pair_mode mode;
    uint32_t flags;
    uint64_t pair_count;
    const uint64_t* point_indices;
    const uint64_t* region_indices;
    uint64_t point_indices_bytes, region_indices_bytes;
    uint64_t reserved[4];
} cugeo_geometry_cuda_pairing_request;

typedef uint32_t cugeo_geometry_cuda_consumer;
enum { CUGEO_GEOMETRY_CUDA_COUNT_ROWS=1, CUGEO_GEOMETRY_CUDA_EXISTS=2, CUGEO_GEOMETRY_CUDA_NOT_EXISTS=3, CUGEO_GEOMETRY_CUDA_EMIT_PAIRS=4 };
/* Prepared point/region path selection is independent of SQL/query identity.
 * EDGE_RANGES uses the retained BVH plus conservative 32-edge Y ranges.
 * PART_Y_DIRECTORY uses the same BVH and exact classifier with a capacity-
 * admitted per-part Y-bin directory that only rejects irrelevant edges.
 * UNPRUNED retains the exact classifier when that optional range directory is
 * unavailable. DWithin selects its own prepared/BVH path per point; the
 * optional Morton range is candidate enumeration only and always feeds the
 * same exact distance/topology evaluator. DWITHIN_POINT_GROUPS walks the BVH
 * once per spatially ordered group of up to 32 points over the retained
 * proximity flags, with the same candidate tests and exact evaluator. */
typedef uint32_t cugeo_geometry_cuda_point_region_branch;
enum {
    CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_NONE=0,
    CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_PREPARED_BVH_EDGE_RANGES=1,
    CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_PREPARED_BVH_UNPRUNED=2,
    CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_DYNAMIC=3,
    CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_PREPARED_BVH_PART_Y_DIRECTORY=4,
    CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_MORTON_RANGE=5,
    CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_POINT_GROUPS=6
};
typedef uint32_t cugeo_geometry_cuda_point_region_fallback;
enum {
    CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_NONE=0,
    CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_EDGE_RANGES_UNAVAILABLE=1,
    CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_PART_Y_DIRECTORY_DECLINED=2,
    CUGEO_GEOMETRY_CUDA_POINT_REGION_FALLBACK_DWITHIN_MORTON_RANGE_DECLINED=3
};
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_provider provider;
    uint32_t reserved0;
    /* empty_parts is the number of ringless parts (cugeo_geometry_cuda_geometry_desc) of the
     * regions the index holds: the region geometry's
     * cugeo_geometry_cuda_geometry_info.empty_parts, or that of the selected rows for
     * cugeo_geometry_cuda_index_prepare_selected; zero for a Point geometry. */
    uint64_t rows, groups, empty_parts;
    cugeo_geometry_cuda_geometry_identity region_identity;
    uint64_t key_version_hi, key_version_lo;
    /* retained_host_bytes is the host descriptor storage the context charges
     * to cugeo_geometry_cuda_memory_info.host_reserved_bytes for the device pages the index
     * shares with other buffers; dedicated storage carries no such charge.
     * preparation_count is one for every published immutable index. reuse_count
     * counts successful prepared consumers/cursors, including empty domains. */
    uint64_t retained_device_bytes, retained_host_bytes, preparation_count, reuse_count;
    struct { cugeo_geometry_cuda_point_region_branch branch; cugeo_geometry_cuda_point_region_fallback fallback_reason; } point_region_path;
} cugeo_geometry_cuda_index_info;

/* Telemetry for compacting a full region relation through an all-valid Boolean
 * mask and preparing the resulting immutable index. Work is linear in the
 * input selection plus selected topology; no region-pair product is built. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_provider provider;
    uint32_t reserved0;
    uint64_t input_rows, selected_rows;
    uint64_t selected_parts, selected_rings, selected_vertices;
    uint64_t selection_items, topology_items, copied_vertices;
    uint64_t primitive_calls, kernel_launches, scalar_reads;
    uint64_t retained_index_bytes, index_preparation_count;
    uint64_t reserved[4];
} cugeo_geometry_cuda_selected_index_telemetry;

typedef uint32_t cugeo_geometry_cuda_point_region_reduction_decline;
enum {
    CUGEO_GEOMETRY_CUDA_POINT_REGION_REDUCTION_DECLINE_NONE=0,
    CUGEO_GEOMETRY_CUDA_POINT_REGION_REDUCTION_DECLINE_SIGNED_COUNT_OVERFLOW=1,
    CUGEO_GEOMETRY_CUDA_POINT_REGION_REDUCTION_DECLINE_SIGNED_SUM_OVERFLOW=2
};
/* Additive telemetry for one complete prepared Point-to-Region reduction.
 * point_tiles counts evaluated persistent-lane passes: one over a nonempty
 * native Point domain, one per WKB window, or zero without traversal.
 * admitted_point_tile_rows is the maximum Points in flight in a pass. The checkpoint launch ramp carries across all windows;
 * maximum_continuation_rounds is the largest progress-read count of any pass.
 * point_order_pages and point_order_declines sum over passes. One ordering
 * page covers the whole domain only for a single-pass domain. WKB windows
 * can each contribute a page without a memory decline; within a window the
 * ordering can also page or decline when its storage does not fit. Unordered
 * passes remain exact. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_provider provider;
    cugeo_geometry_cuda_point_region_reduction_decline decline_reason;
    cugeo_geometry_cuda_point_region_branch branch;
    cugeo_geometry_cuda_point_region_fallback fallback_reason;
    uint64_t first_point, point_count, region_count, accumulator_count;
    uint64_t admitted_point_tile_rows, point_tiles, completed_point_rows;
    uint64_t candidate_pairs, refinement_pairs, exact_match_pairs;
    uint64_t edge_visits, edge_skips, aggregate_updates;
    uint64_t overflow_reduction_passes, kernel_launches, scalar_reads;
    uint64_t logical_workspace_peak_bytes, physical_workspace_peak_bytes;
    uint64_t continuation_launches, progress_scalar_reads;
    uint64_t maximum_continuation_rounds, adaptive_state_logical_bytes;
    uint64_t point_order_pages, point_order_declines;
} cugeo_geometry_cuda_point_region_reduction_telemetry;
/* DWithin uses logical left/right pairing roles. Numeric mode values preserve
 * the earlier physical point/region pairing modes in their original APIs. */
typedef uint32_t cugeo_geometry_cuda_dwithin_pair_mode;
enum { CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_LEFT=3, CUGEO_GEOMETRY_CUDA_PAIR_BROADCAST_RIGHT=4 };
typedef uint32_t cugeo_geometry_cuda_radius_mode;
enum { CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR=1, CUGEO_GEOMETRY_CUDA_RADIUS_PER_PAIR=2 };
/* Initial threshold arrays are HOST memory only. A future device-column API
 * requires a separate context/producer-stream descriptor; CUDA addresses must
 * never be passed as these host pointers. Every validity value is explicit.
 * SCALAR: count==1, scalar_validity is 0/1, inactive arrays/byte lengths are zero.
 * PER_PAIR: count==declared pair_count, scalar fields are zero, exact contiguous
 * binary64 value and uint8 validity spans. Even a zero domain validates shape.
 * NaN, infinities, signed zero and negative values are valid payload encodings.
 * Payload is evaluated only after both selected operands and radius are nonNULL.
 * Radius < 0 then raises NEGATIVE_RADIUS (13, SQLSTATE XX000), before CRS (12)
 * or typed-empty handling. NULL payload bytes are never mathematically evaluated.
 */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_radius_mode mode;
    uint32_t scalar_validity;
    double scalar_value;
    uint64_t count;
    const double* host_values;
    const uint8_t* host_validity;
    uint64_t host_values_bytes, host_validity_bytes;
    uint64_t reserved[4];
} cugeo_geometry_cuda_radius_desc;
/* The selected left domain is [left_offset,left_offset+left_count) relative to
 * SQL operand_order; the other side's domain is its complete input row range.
 * Validate the range before an empty-domain shortcut. expected_region_identity
 * refers only to the immutable prepared REGION; key versions are independent.
 * CountRows groups matching pairs by original region keys in either orientation.
 * EXISTS/NOT_EXISTS select unique original SQL-left rows, in increasing order.
 * NOT_EXISTS includes NULL/empty left rows without a TRUE partner; it is neither
 * nullable NOT(predicate) nor SQL NOT IN.
 *
 * Topology operations require a completely zero/inactive radius descriptor.
 * DWithin requires an exact SCALAR radius descriptor and rejects PER_PAIR.
 * Topology uses this descriptor for blocking execution, submission, or the
 * canonical pair cursor. DWithin supports the canonical CUGEO_GEOMETRY_CUDA_EMIT_PAIRS
 * cursor and the CUDA point-region reduction descriptor's COUNT_ROWS metadata;
 * other prepared DWithin consumers remain unsupported. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_operation operation;
    cugeo_geometry_cuda_operand_order operand_order;
    cugeo_geometry_cuda_consumer consumer;
    uint32_t flags;
    uint64_t left_offset, left_count;
    cugeo_geometry_cuda_geometry_identity expected_region_identity;
    uint64_t expected_key_version_hi, expected_key_version_lo;
    cugeo_geometry_cuda_radius_desc radius;
    uint64_t reserved[4];
} cugeo_geometry_cuda_prepared_request;
/* Scalar or per-pair radii use original declared occurrence order, including
 * missing/repeated index maps. Left/right refer to SQL operands, whether either
 * handle contains Point or Region. Supported families are Point/Point and both
 * Point/Region orientations. Singleton shape rules also apply to zero domains.
 * All applicable metadata/span/validity checks precede evaluation. If several
 * occurrences error, report the earliest declared occurrence. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_dwithin_pair_mode mode;
    uint32_t flags;
    uint64_t pair_count;
    const uint64_t* left_indices;
    const uint64_t* right_indices;
    uint64_t left_indices_bytes, right_indices_bytes;
    cugeo_geometry_cuda_radius_desc radius;
    uint64_t reserved[4];
} cugeo_geometry_cuda_dwithin_pairs_request;
/* Keyless Point x Point ST_DWithin join (contracts/point-dwithin-join.md).
 * cugeo_geometry_cuda_point_grid_prepare indexes the Points of one geometry window
 * [first_row, first_row+row_count) for one scalar radius; the grid is
 * immutable and reusable by any number of join cursors, each over one probe
 * Point window of any Point geometry of the same context. A cursor emits
 * CUGEO_GEOMETRY_CUDA_RESULT_PAIRS pages of original (SQL-left, SQL-right) row IDs, every
 * pair with ST_DWithin(left, right, radius) TRUE exactly once, in an
 * unspecified order. grid_side names the SQL side the grid's Points are on.
 *
 * Semantics equal cugeo_geometry_cuda_evaluate_dwithin_pairs over the Cartesian product of
 * the two windows, pair by pair: a NULL Point or a NULL radius
 * (scalar_validity 0) matches nothing and raises nothing. If both windows
 * hold a non-NULL Point (EMPTY included), a radius below zero fails cursor
 * creation with CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS, else differing SRIDs fail it with
 * CUGEO_GEOMETRY_CUDA_CRS_MISMATCH. EMPTY Points never match. A pair matches when the
 * radius is >= its Point/Point accumulator (contracts/distance-pairs.md): the
 * Point/Point metric of that contract, +0 for equal Points, or the FLT_MAX sentinel for
 * a nonfinite
 * coordinate or a value not below it. Hence a NaN radius matches nothing, a radius >=
 * FLT_MAX (including +infinity) matches every pair of nonempty Points, and
 * below it a Point with a nonfinite coordinate matches nothing. */
typedef uint32_t cugeo_geometry_cuda_point_grid_side;
enum { CUGEO_GEOMETRY_CUDA_POINT_GRID_LEFT=0, CUGEO_GEOMETRY_CUDA_POINT_GRID_RIGHT=1 };
typedef struct cugeo_geometry_cuda_point_grid cugeo_geometry_cuda_point_grid;
typedef struct cugeo_geometry_cuda_point_dwithin_join_cursor cugeo_geometry_cuda_point_dwithin_join_cursor;
typedef struct {
    uint32_t struct_size;
    uint32_t flags, reserved0;
    uint64_t first_row, row_count;
    cugeo_geometry_cuda_radius_desc radius; /* SCALAR only; embedded, exact size */
    uint64_t reserved[4];
} cugeo_geometry_cuda_point_grid_request;
/* mode: 0 no Point can match (NULL/NaN/negative radius or no candidate
 * Point), 1 cell grid, 2 every nonempty Point is a candidate (radius >=
 * FLT_MAX). nonnull_rows counts non-NULL Points of the window (EMPTY
 * included); active_rows the Points the grid holds. */
typedef struct {
    uint32_t struct_size;
    uint32_t mode, reserved0;
    uint64_t first_row, row_count, nonnull_rows, active_rows;
    double cell_size;
    uint64_t retained_device_bytes;
    uint64_t reserved[4];
} cugeo_geometry_cuda_point_grid_info;
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_point_grid_side grid_side;
    uint32_t flags;
    uint64_t first_row, row_count; /* probe window */
    uint64_t reserved[4];
} cugeo_geometry_cuda_point_dwithin_join_request;
typedef uint32_t cugeo_geometry_cuda_cursor_state;
enum { CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE=0, CUGEO_GEOMETRY_CUDA_CURSOR_DONE=1, CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED=2, CUGEO_GEOMETRY_CUDA_CURSOR_FAILED=3 };
/* Cursor lifecycle as cugeo_geometry_cuda_point_metric_cursor: next(capacity>0) publishes
 * at most capacity pairs; an ACTIVE page may be short or empty; DONE next
 * returns an empty result. A pre-work allocation CAPACITY is retryable at the
 * same continuation; a failure after work starts is terminal. Pages may
 * outlive the cursor, grid, geometry and context handles. candidate_pairs
 * counts exact evaluations, including re-evaluations across pages. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_cursor_state state;
    cugeo_geometry_cuda_status terminal_status;
    uint64_t batches, completed_probe_rows, emitted_rows, candidate_pairs;
    uint64_t submitted_launches;
    uint64_t reserved[4];
} cugeo_geometry_cuda_point_dwithin_join_cursor_info;
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_result_kind kind;
    cugeo_geometry_cuda_provider provider;
    uint64_t capacity, length;
    /* Physical memory pinned by this result and its logical export reservation.
     * Pin footprints may overlap other resources; dropping one result need not
     * free its whole footprint. Context memory_info counts physical memory once. */
    uint64_t owned_device_bytes, host_output_bytes;
    uint64_t reserved[4];
} cugeo_geometry_cuda_result_info;

typedef struct {
    uint32_t struct_size;
    /* Retained and temporary physical pin footprints can overlap each other
     * and existing inputs. They are not additive context commitments.
     * planned_peak follows reservations; observed_peak is sampled residency. */
    uint64_t runtime_baseline, retained_bytes, scratch_bytes, planned_peak, observed_peak;
    /* Per-call activity reported by the operation. h2d_bytes and d2h_bytes
     * count payload bytes of host-to-device and device-to-host copies the
     * operation reports, which may include control, validation and diagnostic
     * readbacks. d2d_bytes counts
     * reported device-to-device copies and explicitly accounted device movement,
     * such as ST_Buffer chunk append kernels. Preparation and conversion within
     * the call contribute their reported activity; later export calls are separate.
     * Logical output sizes and memory reservations alone add no transfer bytes.
     * scalar_reads counts operation-specific host scalar/control read units:
     * a packet can count once or by its scalars (geometry fill reports two
     * units for one validation-packet download). It is not a CUDA copy-call or
     * synchronization count. Uninstrumented internal transfers and kernel/CCCL
     * memory traffic beyond explicitly accounted movement are not measured.
     * Accounting can precede stream completion; counters do not establish
     * completion or complete accounting on failure. */
    uint64_t h2d_bytes, d2h_bytes, d2d_bytes, scalar_reads, kernel_launches;
    /* kernel_launches counts direct custom launches. CUB may launch multiple
     * kernels per primitive call; actual total launch counts require profiling. */
    uint64_t primitive_calls, primitive_scratch_bytes;
    uint64_t candidate_pairs, matched_pairs, output_count, reused_index;
    uint64_t context_owned_device_bytes;
    /* A candidate reaches a prepared region leaf; a refinement survives the
     * operation-specific coarse guard and enters exact classification. Edge
     * counters are available for EMIT_PAIRS cursors and are zero/unavailable
     * for other consumers, including the grouped-count fast path. */
    uint64_t refinement_pairs, edge_visits, edge_skips;
    struct { cugeo_geometry_cuda_point_region_branch branch; cugeo_geometry_cuda_point_region_fallback fallback_reason; } point_region_path;
} cugeo_geometry_cuda_stats;

typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_provider provider;
    int32_t device_ordinal;
    uint64_t owned_device_bytes, owned_device_peak_bytes, owned_device_limit;
    uint64_t host_reserved_bytes, host_reserved_peak_bytes, host_limit;
    /* The bytes of the control-mirror blocks the context keeps for reuse
     * (see cugeo_geometry_cuda_pinned_allocator), at most host_reserved_bytes, which counts
     * them. Zero with a pinned allocator. host_reserved_bytes less this is
     * what the context's work holds. */
    uint64_t host_kept_bytes;
    /* Device-wide telemetry: the device's driver total less free bytes at
     * the process's latest reading of its free memory
     * (cugeo_geometry_cuda_device_free_memory_get, or work sizing in any context of the
     * device), or 0 before the first. The call reads no device memory. */
    uint64_t global_residency_bytes;
    uint64_t reserved[4];
} cugeo_geometry_cuda_memory_info;

CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_build_info(cugeo_geometry_cuda_provider provider, cugeo_geometry_cuda_build_info_t*, cugeo_geometry_cuda_diagnostic*);
/* count is always set to the required count on a valid provider query. A null
 * array with capacity=0 queries its size; initialize every supplied entry.
 * This bulk entry point requires exact sizeof(cugeo_geometry_cuda_capability) records and
 * rejects larger records because its array stride is the current record size. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_capabilities(cugeo_geometry_cuda_provider provider, cugeo_geometry_cuda_capability*, uint64_t capacity, uint64_t* count, cugeo_geometry_cuda_diagnostic*);
/* Immutable library-lifetime public-header identity. Compare with
 * CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST before descriptor-based discovery or other calls. */
CUGEO_GEOMETRY_CUDA_API const char* cugeo_geometry_cuda_contract_digest(void);
/* expected_contract_digest is a caller-owned NUL-terminated string. A null or
 * different digest returns CUGEO_GEOMETRY_CUDA_UNSUPPORTED before reading options or the
 * diagnostic; a supplied output is cleared and the diagnostic is untouched.
 * Matching identity admits current-layout size, extension and meaning checks. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_context_create(const char* expected_contract_digest, const cugeo_geometry_cuda_context_options*, cugeo_geometry_cuda_context**, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_context_retain(cugeo_geometry_cuda_context*);
/* Blocking operations finish before return. Children retain the context, so
 * releasing the caller's context reference before its children is supported.
 * Do not use a handle after its last release or race a final release with use. */
CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_context_release(cugeo_geometry_cuda_context*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_context_get_memory_info(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_memory_info*, cugeo_geometry_cuda_diagnostic*);
/* Blocking host upload: descriptor spans are read and copied before return;
 * the caller retains its buffers. NULL spans are valid only where the
 * descriptor permits them. The returned geometry owns its device snapshot. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_upload(cugeo_geometry_cuda_context*, const cugeo_geometry_cuda_geometry_desc*, cugeo_geometry_cuda_geometry**, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_get_info(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*, cugeo_geometry_cuda_geometry_info*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_geometry_retain(cugeo_geometry_cuda_geometry*);
CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_geometry_release(cugeo_geometry_cuda_geometry*);
/* Prepares a region index over a region geometry, or over a Point geometry
 * as region rows of family 1 (one single-vertex ring per nonempty row, as a
 * mixed column lays out its Points): every operation that takes the Point
 * rows of a mixed index (region-pair cursors, nearest, point-region
 * predicates and DWithin) also takes a Point column's index. A NONEMPTY
 * Point with NaN or infinite X or Y has no region row: preparing such a
 * column is CUGEO_GEOMETRY_CUDA_UNSUPPORTED, and the diagnostic names the first such row.
 * A region row with a NaN or infinite X or Y is likewise CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
 * with no index published. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_index_prepare(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*, const cugeo_geometry_cuda_group_keys*, cugeo_geometry_cuda_index**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
/* selection must be a full-extent, all-valid CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS mask owned
 * by context. Selected regions retain their original source-row IDs in every
 * pair emitted by the returned index. Group keys are aligned with the full
 * source relation and preserve nullable validity through compaction. Empty
 * selections produce a reusable zero-row index. A selected NONEMPTY Point with
 * NaN or infinite X or Y is CUGEO_GEOMETRY_CUDA_UNSUPPORTED, as in cugeo_geometry_cuda_index_prepare;
 * an unselected one is not. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_index_prepare_selected(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* regions, cugeo_geometry_cuda_result* selection, const cugeo_geometry_cuda_group_keys*, cugeo_geometry_cuda_index**, cugeo_geometry_cuda_selected_index_telemetry*, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_index_retain(cugeo_geometry_cuda_index*);
CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_index_release(cugeo_geometry_cuda_index*);
/* On an integrated device (CU_DEVICE_ATTRIBUTE_INTEGRATED) the call sizes
 * its work from free device memory; when free memory, not the owned budget,
 * bounds that room, it first frees the context's kept control-mirror blocks
 * (cugeo_geometry_cuda_pinned_allocator), so the context's next control mirror pins a new
 * block with cudaHostAlloc. cugeo_geometry_cuda_evaluate_pairs_submit does the same. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_evaluate_pairs(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_geometry* regions, const cugeo_geometry_cuda_pairs_request*, cugeo_geometry_cuda_result**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_evaluate_point_region(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_geometry* regions, const cugeo_geometry_cuda_point_region_request*, cugeo_geometry_cuda_result**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_filter_literal_region_intersects(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* literal, cugeo_geometry_cuda_geometry* rows, const cugeo_geometry_cuda_literal_region_intersects_request*, cugeo_geometry_cuda_result**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_count_scalar_region_points(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_geometry* regions, const cugeo_geometry_cuda_scalar_region_point_count_request*, uint64_t* count, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
/* The same scalar-region evaluation as cugeo_geometry_cuda_count_scalar_region_points (same
 * request, validation and errors), returning the per-Point result instead of
 * its count: a CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS result aligned with
 * [first_point, first_point+point_count). For topology operations a row is
 * invalid (SQL NULL) when the Point or the region row is NULL; otherwise it is
 * the predicate, pair by pair equal to cugeo_geometry_cuda_evaluate_pairing with the region
 * row broadcast (typed empties are FALSE). For CUGEO_GEOMETRY_CUDA_DWITHIN a row is also
 * NULL when the radius is NULL (CUGEO_GEOMETRY_CUDA_SCALAR_REGION_NULL_RADIUS: every row is
 * NULL), and values, validity, statuses and messages equal
 * cugeo_geometry_cuda_evaluate_dwithin_pairs with the region row broadcast, pair by pair.
 * No index maps and no prepared index are involved, so a multi-row region
 * geometry needs no per-pair host map. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_evaluate_scalar_region_points(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_geometry* regions, const cugeo_geometry_cuda_scalar_region_point_count_request*, cugeo_geometry_cuda_result** out, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_evaluate_pairing(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_geometry* regions, const cugeo_geometry_cuda_pairing_request*, cugeo_geometry_cuda_result**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_index_get_info(cugeo_geometry_cuda_index*, cugeo_geometry_cuda_index_info*, cugeo_geometry_cuda_diagnostic*);
/* A CUGEO_GEOMETRY_CUDA_COUNT_ROWS Intersects request over every Point row and every
 * row of a nonempty index, with matching SRIDs, runs as the index's grouped
 * counts, sized from free device memory. On an integrated device
 * (CU_DEVICE_ATTRIBUTE_INTEGRATED), when free memory, not the owned budget,
 * bounds that room, the call first frees the context's kept control-mirror
 * blocks (cugeo_geometry_cuda_pinned_allocator), so the context's next control mirror pins
 * a new block with cudaHostAlloc. cugeo_geometry_cuda_execute_prepared_submit does the
 * same. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_execute_prepared(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_index*, const cugeo_geometry_cuda_prepared_request*, cugeo_geometry_cuda_result**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
/* Cursor creation preflights the complete declared pair domain for semantic
 * errors. It requires CUGEO_GEOMETRY_CUDA_EMIT_PAIRS. A batch contains immutable matching
 * original row IDs in operand order; ordering between pairs is unspecified.
 * The complete bag is valid only after DONE. Cancellation or failure leaves
 * earlier batches valid but incomplete.
 * next(capacity>0) admits all output storage before advancing. An allocation
 * CAPACITY rejection is retryable at the same continuation. Failure after work
 * begins is terminal FAILED (and may also report CAPACITY). Every rejected next
 * leaves its result output null; consult info to distinguish retryability.
 * next may return an empty ACTIVE batch; empty does not mean EOF. The CUDA
 * provider returns only when the page is full or the pair domain is complete,
 * however many traversal launches that takes; a concurrent cancel interrupts
 * it. DONE next returns a successful empty immutable result.
 * Calls to next serialize. cancel and info do not wait for next/device work;
 * info is a coherent committed-batch snapshot plus atomic submitted progress.
 * Cancel after DONE is a no-op; an accepted active cancellation prevents the
 * next batch from publication and drains submitted work before next returns.
 * Batches and device leases may outlive the cursor, index, and context handles. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_cursor_state state;
    cugeo_geometry_cuda_status terminal_status;
    uint64_t batches, emitted_rows;
    uint64_t submitted_launches; /* submission checkpoints, not internal kernel count */
    uint64_t reserved[4];
} cugeo_geometry_cuda_pair_cursor_info;
/* Cumulative committed telemetry for one prepared point/region cursor. Index
 * facts are read from the retained index when this snapshot is requested.
 * Pair capacities are the largest successful requested and allocated page
 * capacities; a call made after DONE has effective capacity zero and does not
 * alter them. Metrics never include a rejected retry. cursor_launches counts
 * provider custom kernels, not the submitted checkpoint count above.
 * point_order_pages counts the source row pages already spatially ordered
 * by a DWithin cursor (0 when no ordering was built). Decoded inputs may
 * order the whole domain or use pages when only a page's sort storage fits;
 * WKB inputs order bounded normalization windows as they are loaded.
 * point_order_declines is 1 if any attempted ordering could not fit even
 * with paged sort storage. Neither changes the pair bag. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_point_region_branch branch;
    cugeo_geometry_cuda_point_region_fallback fallback_reason;
    uint64_t index_preparation_count, retained_index_bytes, index_reuse_count;
    uint64_t requested_pair_capacity, effective_pair_capacity;
    uint64_t maximum_emitted_page_rows;
    uint64_t candidate_pairs, refinement_pairs, exact_match_pairs, emitted_pairs;
    uint64_t cursor_launches, edge_visits, edge_skips;
    uint64_t point_order_pages, point_order_declines;
    uint64_t reserved[4];
} cugeo_geometry_cuda_pair_cursor_telemetry;

/* The point-metric cursor owns retained references to both geometry inputs and
 * their context. next(capacity>0) scans a bounded source prefix no larger than
 * the admitted page capacity. Allocation CAPACITY before scanning is retryable
 * at the same continuation. An ACTIVE page may be empty. DONE returns a
 * successful empty immutable result. Pair order within a page is unspecified;
 * source row IDs retain identity. Accepted cancellation prevents publication
 * and drains submitted work. Result pages and device leases may outlive the
 * cursor and input handles. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_cursor_state state;
    cugeo_geometry_cuda_status terminal_status;
    uint64_t batches, scanned_rows, emitted_rows, submitted_launches;
    uint64_t reserved[4];
} cugeo_geometry_cuda_point_metric_cursor_info;
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_provider provider;
    uint32_t reserved0;
    uint64_t first_row, row_count;
    uint64_t requested_page_capacity, effective_page_capacity;
    uint64_t maximum_emitted_page_rows;
    uint64_t scanned_rows, null_rows, empty_rows, evaluated_rows;
    uint64_t sentinel_rows, matched_rows, emitted_rows, kernel_launches;
    uint64_t reserved[4];
} cugeo_geometry_cuda_point_metric_cursor_telemetry;
/* The aligned Point-pair metric cursor follows the same serialized/cancellable
 * page lifecycle as the filtered metric cursor, but every scanned row is
 * emitted. A pre-allocation CAPACITY result is retryable without continuation
 * advance; failure after work starts is terminal. Pages and their device
 * leases may outlive the cursor, both geometry inputs, and caller context
 * handles. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_cursor_state state;
    cugeo_geometry_cuda_status terminal_status;
    uint64_t batches, scanned_rows, emitted_rows, submitted_launches;
    uint64_t reserved[4];
} cugeo_geometry_cuda_point_pair_metric_cursor_info;
/* Row categories are mutually exclusive: null_rows has a NULL operand;
 * empty_rows has no NULL operand and at least one EMPTY; evaluated_rows has
 * two nonempty Points. valid_rows=empty_rows+evaluated_rows,
 * invalid_rows=null_rows, and emitted_rows=scanned_rows for committed pages. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_provider provider;
    uint32_t reserved0;
    uint64_t first_row, row_count;
    uint64_t requested_page_capacity, effective_page_capacity;
    uint64_t maximum_emitted_page_rows;
    uint64_t scanned_rows, null_rows, empty_rows, evaluated_rows;
    uint64_t valid_rows, invalid_rows, emitted_rows, kernel_launches;
    uint64_t reserved[4];
} cugeo_geometry_cuda_point_pair_metric_cursor_telemetry;
/* The Region self-join cursor follows the pair-cursor publication contract:
 * positive-capacity next calls admit all result storage before continuation
 * advances, ACTIVE pages may be empty, and DONE next returns an empty immutable
 * PAIRS result. Accepted cancellation prevents page publication and drains
 * submitted work. Pages and their device leases may outlive the cursor/index/
 * caller context handles. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_cursor_state state;
    cugeo_geometry_cuda_status terminal_status;
    uint64_t batches, completed_left_rows, emitted_rows, submitted_launches;
    uint64_t reserved[4];
} cugeo_geometry_cuda_region_pair_cursor_info;
/* The candidate strategy a region-pair cursor ran, fixed at creation:
 * BINARY_BVH traverses the prepared tree of the right index; PACKED_STR
 * pages the right index's packed-STR overlay and QUADTREE, for a right index
 * whose rows are all Points, its point-quadtree overlay. The index retains
 * each overlay (and counts it in its retained bytes) from its first such
 * cursor until release. All feed the same candidate test and exact
 * refinement and emit the same pairs; tree_node_visits counts BVH nodes
 * only. NONE: no candidate pass ran (an empty left domain or right index).
 * Each cursor's creation takes the rule table of
 * contracts/candidate-index-selection.md: PACKED_STR when the right index
 * already holds that overlay, or under ST_DWithin when the cursor's left rows
 * times 32 reach the right index's rows and the overlay's build is admitted
 * against the context's room; BINARY_BVH otherwise. QUADTREE runs only when
 * a test forces it. The fixed-k nearest cursor reports BINARY_BVH for its BVH
 * searches and MORTON_LEAVES for filter-then-refine over its index's Morton
 * leaf overlay (contracts/point-region-nearest.md); NONE when no query and
 * target pair was searched. */
typedef uint32_t cugeo_geometry_cuda_candidate_strategy;
enum {
    CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_NONE=0,
    CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH=1,
    CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_PACKED_STR=2,
    CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_QUADTREE=3,
    CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_MORTON_LEAVES=4
};
/* Why the strategy that ran is not the one the rule table names. NONE: it
 * is, or no candidate pass ran. Under ST_DWithin, or over a right index that
 * holds packed STR, before packed STR runs: EMPTY: no right row is present.
 * NONFINITE: under ST_DWithin a present right box reaches the binary32 clamp
 * or the radius is not below FLT_MAX. DEGENERATE_EXTENT: the right rows'
 * bounds have no width or no height. Then CAPACITY: packed STR's footprint is
 * not admitted against the room, or its build, workspace or refinement batch
 * does not fit when allocated. CONSTRUCTION_FAILED: its build refused (a
 * kernel launch it reports failed, a request, span or context a primitive
 * refuses, a build plan it refuses or a build error it detects) and the
 * context then synchronized without error. A failed CUDA call or device
 * query of the build or its size query, a primitive's included, an allocator
 * failure, any other device error or cancellation fails creation instead,
 * except the build's query of the device's cursor window: a recoverable
 * failure there gives a window of one CTA and the build goes on. A forced
 * strategy that cannot run reports CAPACITY when its storage does not fit,
 * CONSTRUCTION_FAILED when its build refused and NONFINITE under ST_DWithin
 * over a clamped right box. Every decline but NONE runs BINARY_BVH. Values
 * 1 and 7 are unassigned. The fixed-k nearest cursor reports CAPACITY when
 * filter-then-refine's overlay or workspace does not fit, or a query tile
 * exhausts its range pool; the cursor then runs BINARY_BVH. */
typedef uint32_t cugeo_geometry_cuda_candidate_decline;
enum {
    CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONE=0,
    CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONFINITE=2,
    CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_CAPACITY=3,
    CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_EMPTY=4,
    CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_DEGENERATE_EXTENT=5,
    CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_CONSTRUCTION_FAILED=6
};
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_provider provider;
    cugeo_geometry_cuda_region_pair_key_relation key_relation;
    uint64_t left_offset, left_count;
    uint64_t index_preparation_count, retained_index_bytes, index_reuse_count;
    uint64_t requested_pair_capacity, effective_pair_capacity;
    uint64_t maximum_emitted_page_rows;
    uint64_t completed_left_rows;
    uint64_t tree_node_visits, bbox_candidate_pairs;
    uint64_t null_key_rejections, key_order_rejections;
    uint64_t refinement_pairs, exact_match_pairs, emitted_pairs;
    uint64_t skipped_inactive_left_rows, cursor_launches;
    cugeo_geometry_cuda_candidate_strategy candidate_strategy;
    cugeo_geometry_cuda_candidate_decline candidate_decline;
    uint64_t refused_left_rows;  // CUGEO_GEOMETRY_CUDA_REGION_PAIR_FIRST_MATCH only
    uint64_t reserved[2];
} cugeo_geometry_cuda_region_pair_cursor_telemetry;
/* The fixed-k cursor retains one capacity-admitted query tile and its sorted
 * state of min(k, eligible targets) slots per query.  Positive-capacity next
 * calls follow the ordinary cursor publication/cancellation contract; one
 * next completes the pending query tile before it publishes, so an ACTIVE
 * page is empty only when the tile emitted no pairs.  DONE next returns an
 * empty immutable nearest-pair result.  Telemetry's candidate_strategy and
 * candidate_decline report the search that ran (cugeo_geometry_cuda_candidate_strategy):
 * set at creation, and changed by a decline while the cursor runs. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_cursor_state state;
    cugeo_geometry_cuda_status terminal_status;
    uint64_t batches, completed_query_rows, emitted_rows, submitted_launches;
    uint64_t reserved[4];
} cugeo_geometry_cuda_point_region_nearest_cursor_info;
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_provider provider;
    cugeo_geometry_cuda_knn_distance_mode distance_mode;
    uint64_t first_query, query_count, k;
    uint64_t index_preparation_count, retained_index_bytes, index_reuse_count;
    uint64_t requested_pair_capacity, effective_pair_capacity;
    uint64_t maximum_emitted_page_rows;
    uint64_t admitted_query_tile_rows, query_tiles, completed_query_rows;
    uint64_t radius_rounds, exhaustive_rounds;
    uint64_t tree_node_visits, bbox_candidate_pairs, refinement_pairs;
    uint64_t finite_distance_pairs, emitted_pairs;
    uint64_t null_query_rows, empty_query_rows, inactive_target_rows;
    uint64_t cursor_launches;
    uint64_t logical_workspace_peak_bytes, physical_workspace_peak_bytes;
    cugeo_geometry_cuda_candidate_strategy candidate_strategy;
    cugeo_geometry_cuda_candidate_decline candidate_decline;
    uint64_t reserved[4];
} cugeo_geometry_cuda_point_region_nearest_cursor_telemetry;
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_cursor_state state;
    cugeo_geometry_cuda_status terminal_status;
    uint64_t batches, completed_query_rows, emitted_rows, submitted_launches;
    uint64_t reserved[4];
} cugeo_geometry_cuda_point_region_knn_bound_cursor_info;
/* Seeded telemetry (grid cells, seed rows and passes) is nonzero only for
 * UPPER requests that retain grid-cell seeds: k <= 32, where the ordinary
 * register-resident path folds them and a TIGHT tree walk starts from them,
 * and 32 < k <= 4096 without TIGHT, which folds the k smallest witnesses
 * among the query's cell seeds and a tree subtree near it. Every other
 * certificate walks the prepared tree in passes of at most 32 ranks without
 * seeds. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_provider provider;
    cugeo_geometry_cuda_knn_distance_mode distance_mode;
    cugeo_geometry_cuda_knn_bound_aggregate aggregate;
    cugeo_geometry_cuda_knn_bound_direction direction;
    uint64_t first_query, query_count, k;
    uint64_t index_preparation_count, retained_index_bytes, index_reuse_count;
    uint64_t grid_cells, retained_seed_rows, admitted_page_rows;
    uint64_t requested_page_capacity, effective_page_capacity;
    uint64_t maximum_emitted_page_rows;
    uint64_t completed_query_rows, finite_certificates, fallback_certificates;
    uint64_t seed_score_passes, topk_selections;
    uint64_t certificate_pages, reduction_passes;
    uint64_t logical_workspace_peak_bytes, physical_workspace_peak_bytes;
    uint64_t reserved[4];
} cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry;
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_pair_cursor_create(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_index*, const cugeo_geometry_cuda_prepared_request*, cugeo_geometry_cuda_pair_cursor**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_pair_cursor_retain(cugeo_geometry_cuda_pair_cursor*);
CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_pair_cursor_release(cugeo_geometry_cuda_pair_cursor*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_pair_cursor_next(cugeo_geometry_cuda_pair_cursor*, uint64_t capacity, cugeo_geometry_cuda_result**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_pair_cursor_cancel(cugeo_geometry_cuda_pair_cursor*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_pair_cursor_get_info(cugeo_geometry_cuda_pair_cursor*, cugeo_geometry_cuda_pair_cursor_info*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_pair_cursor_get_telemetry(cugeo_geometry_cuda_pair_cursor*, cugeo_geometry_cuda_pair_cursor_telemetry*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_point_metric_cursor_create(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_geometry* literal, const cugeo_geometry_cuda_point_metric_filter_request*, cugeo_geometry_cuda_point_metric_cursor**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_point_metric_cursor_retain(cugeo_geometry_cuda_point_metric_cursor*);
CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_point_metric_cursor_release(cugeo_geometry_cuda_point_metric_cursor*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_point_metric_cursor_next(cugeo_geometry_cuda_point_metric_cursor*, uint64_t capacity, cugeo_geometry_cuda_result**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_point_metric_cursor_cancel(cugeo_geometry_cuda_point_metric_cursor*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_point_metric_cursor_get_info(cugeo_geometry_cuda_point_metric_cursor*, cugeo_geometry_cuda_point_metric_cursor_info*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_point_metric_cursor_get_telemetry(cugeo_geometry_cuda_point_metric_cursor*, cugeo_geometry_cuda_point_metric_cursor_telemetry*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_point_pair_metric_cursor_create(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* left, cugeo_geometry_cuda_geometry* right, const cugeo_geometry_cuda_point_pair_metric_request*, cugeo_geometry_cuda_point_pair_metric_cursor**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_point_pair_metric_cursor_retain(cugeo_geometry_cuda_point_pair_metric_cursor*);
CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_point_pair_metric_cursor_release(cugeo_geometry_cuda_point_pair_metric_cursor*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_point_pair_metric_cursor_next(cugeo_geometry_cuda_point_pair_metric_cursor*, uint64_t capacity, cugeo_geometry_cuda_result**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_point_pair_metric_cursor_cancel(cugeo_geometry_cuda_point_pair_metric_cursor*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_point_pair_metric_cursor_get_info(cugeo_geometry_cuda_point_pair_metric_cursor*, cugeo_geometry_cuda_point_pair_metric_cursor_info*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_point_pair_metric_cursor_get_telemetry(cugeo_geometry_cuda_point_pair_metric_cursor*, cugeo_geometry_cuda_point_pair_metric_cursor_telemetry*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_region_pair_cursor_create(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_index* left, cugeo_geometry_cuda_index* right, const cugeo_geometry_cuda_region_pair_request*, cugeo_geometry_cuda_region_pair_cursor**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_region_pair_cursor_retain(cugeo_geometry_cuda_region_pair_cursor*);
CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_region_pair_cursor_release(cugeo_geometry_cuda_region_pair_cursor*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_region_pair_cursor_next(cugeo_geometry_cuda_region_pair_cursor*, uint64_t capacity, cugeo_geometry_cuda_result**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_region_pair_cursor_cancel(cugeo_geometry_cuda_region_pair_cursor*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_region_pair_cursor_get_info(cugeo_geometry_cuda_region_pair_cursor*, cugeo_geometry_cuda_region_pair_cursor_info*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_region_pair_cursor_get_telemetry(cugeo_geometry_cuda_region_pair_cursor*, cugeo_geometry_cuda_region_pair_cursor_telemetry*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_point_region_nearest_cursor_create(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* query_points, cugeo_geometry_cuda_index*,
    const cugeo_geometry_cuda_point_region_nearest_request*,
    cugeo_geometry_cuda_point_region_nearest_cursor**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_point_region_nearest_cursor_retain(cugeo_geometry_cuda_point_region_nearest_cursor*);
CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_point_region_nearest_cursor_release(cugeo_geometry_cuda_point_region_nearest_cursor*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_point_region_nearest_cursor_next(
    cugeo_geometry_cuda_point_region_nearest_cursor*, uint64_t capacity, cugeo_geometry_cuda_result**,
    cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_point_region_nearest_cursor_cancel(
    cugeo_geometry_cuda_point_region_nearest_cursor*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_point_region_nearest_cursor_get_info(
    cugeo_geometry_cuda_point_region_nearest_cursor*,
    cugeo_geometry_cuda_point_region_nearest_cursor_info*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(
    cugeo_geometry_cuda_point_region_nearest_cursor*,
    cugeo_geometry_cuda_point_region_nearest_cursor_telemetry*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_point_region_knn_bound_cursor_create(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* query_points, cugeo_geometry_cuda_index*,
    const cugeo_geometry_cuda_point_region_knn_bound_request*,
    cugeo_geometry_cuda_point_region_knn_bound_cursor**, cugeo_geometry_cuda_stats*,
    cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_point_region_knn_bound_cursor_retain(
    cugeo_geometry_cuda_point_region_knn_bound_cursor*);
CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_point_region_knn_bound_cursor_release(
    cugeo_geometry_cuda_point_region_knn_bound_cursor*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_point_region_knn_bound_cursor_next(
    cugeo_geometry_cuda_point_region_knn_bound_cursor*, uint64_t capacity,
    cugeo_geometry_cuda_result**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_point_region_knn_bound_cursor_cancel(
    cugeo_geometry_cuda_point_region_knn_bound_cursor*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_point_region_knn_bound_cursor_get_info(
    cugeo_geometry_cuda_point_region_knn_bound_cursor*,
    cugeo_geometry_cuda_point_region_knn_bound_cursor_info*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_point_region_knn_bound_cursor_get_telemetry(
    cugeo_geometry_cuda_point_region_knn_bound_cursor*,
    cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_evaluate_dwithin_pairs(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* left, cugeo_geometry_cuda_geometry* right, const cugeo_geometry_cuda_dwithin_pairs_request*, cugeo_geometry_cuda_result**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_point_grid_prepare(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* points, const cugeo_geometry_cuda_point_grid_request*, cugeo_geometry_cuda_point_grid**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_point_grid_retain(cugeo_geometry_cuda_point_grid*);
CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_point_grid_release(cugeo_geometry_cuda_point_grid*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_point_grid_get_info(cugeo_geometry_cuda_point_grid*, cugeo_geometry_cuda_point_grid_info*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_point_dwithin_join_cursor_create(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_point_grid*, cugeo_geometry_cuda_geometry* probe, const cugeo_geometry_cuda_point_dwithin_join_request*, cugeo_geometry_cuda_point_dwithin_join_cursor**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_point_dwithin_join_cursor_retain(cugeo_geometry_cuda_point_dwithin_join_cursor*);
CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_point_dwithin_join_cursor_release(cugeo_geometry_cuda_point_dwithin_join_cursor*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_point_dwithin_join_cursor_next(cugeo_geometry_cuda_point_dwithin_join_cursor*, uint64_t capacity, cugeo_geometry_cuda_result**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_point_dwithin_join_cursor_cancel(cugeo_geometry_cuda_point_dwithin_join_cursor*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_point_dwithin_join_cursor_get_info(cugeo_geometry_cuda_point_dwithin_join_cursor*, cugeo_geometry_cuda_point_dwithin_join_cursor_info*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_result_retain(cugeo_geometry_cuda_result*);
CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_result_release(cugeo_geometry_cuda_result*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_result_get_info(cugeo_geometry_cuda_result*, cugeo_geometry_cuda_result_info*, cugeo_geometry_cuda_diagnostic*);
/* Host copy outputs below are caller-owned arrays, writable for the result's
 * logical length. capacity is in rows and must cover that length; pointers
 * may be NULL when length is zero. Copies block until host data is ready and
 * retain none of these pointers. Rejected capacity/kind publishes no partial
 * output. Wrong result kind is CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
 * insufficient capacity is CUGEO_GEOMETRY_CUDA_CAPACITY; a missing nonempty output span is
 * CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR. */
/* Copies one packed nine-cell record and one validity byte per row. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_result_copy_relations_host(cugeo_geometry_cuda_result*, uint8_t* cells, uint8_t* validity, uint64_t capacity, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_result_copy_booleans_host(cugeo_geometry_cuda_result*, uint8_t* values, uint8_t* validity, uint64_t capacity, cugeo_geometry_cuda_diagnostic*);
/* Selection IDs are sorted, unique original SQL-left rows. Existence selects
 * rows with a TRUE partner; nonexistence includes NULL/empty rows with no TRUE
 * partner. Neither consumer applies nullable Boolean negation. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_result_copy_selection_host(cugeo_geometry_cuda_result*, uint64_t* rows, uint64_t capacity, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_result_copy_pairs_host(cugeo_geometry_cuda_result*, uint64_t* left_rows, uint64_t* right_rows, uint64_t capacity, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_result_copy_point_metrics_host(cugeo_geometry_cuda_result*, uint64_t* source_rows, double* distances, uint64_t capacity, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_result_copy_point_pair_metrics_host(cugeo_geometry_cuda_result*, uint64_t* source_rows, double* distances, uint8_t* validity, uint64_t capacity, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_result_copy_point_region_nearest_pairs_host(
    cugeo_geometry_cuda_result*, uint64_t* query_rows, uint64_t* target_rows,
    double* distances, uint64_t capacity, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_result_copy_point_region_knn_bound_host(
    cugeo_geometry_cuda_result*, uint64_t* query_rows, double* bounds,
    uint64_t capacity, cugeo_geometry_cuda_diagnostic*);
/* Region-pair area exports preserve the submitted pair order and row IDs.
 * area1/area2 validity follows each strict ST_Area operand independently;
 * overlap validity is their conjunction. Invalid payloads are deterministic
 * +0. Only successfully proved exact intersection-area rows are published. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_result_copy_region_pair_areas_host(
    cugeo_geometry_cuda_result*, uint64_t* left_rows, uint64_t* right_rows,
    double* area1, double* area2, double* overlap,
    uint8_t* area1_validity, uint8_t* area2_validity,
    uint8_t* overlap_validity, uint64_t capacity, cugeo_geometry_cuda_diagnostic*);
/* Grouped Point hull-area results are aligned with input group ordinals.
 * Areas are ST_Area's sequential binary64 sums over the hull ring
 * (contracts/grouped-point-hull-area.md).  An invalid value has
 * deterministic +0 payload and denotes a group with no non-NULL member. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_result_copy_grouped_point_hull_areas_host(
    cugeo_geometry_cuda_result*, double* areas, uint8_t* validity, uint64_t capacity,
    cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_result_copy_point_coordinates_host(cugeo_geometry_cuda_result*, double* x, double* y, uint8_t* validity, uint64_t capacity, cugeo_geometry_cuda_diagnostic*);
/* Group order is unspecified; zero-count groups are omitted. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_result_copy_counts_host(cugeo_geometry_cuda_result*, int64_t* keys, uint8_t* validity, int64_t* counts, uint64_t capacity, cugeo_geometry_cuda_diagnostic*);
/* Prepared Point-to-Region reduction results are aligned with physical prepared
 * region rows, not group-key codes. region_rows preserve selected-index source
 * lineage. values/counts/validity are accumulator-major arrays of
 * accumulator_count*region_capacity entries. COUNT_VALID publishes its count
 * as value and count and is always valid; SUM_VALID_I64 validity is count!=0. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_result_copy_point_region_reductions_host(
    cugeo_geometry_cuda_result*, uint64_t* region_rows, int64_t* values,
    uint64_t* valid_counts, uint8_t* validity,
    uint64_t accumulator_count, uint64_t region_capacity,
    cugeo_geometry_cuda_diagnostic*);

typedef uint32_t cugeo_geometry_cuda_job_state;
enum { CUGEO_GEOMETRY_CUDA_JOB_QUEUED=0, CUGEO_GEOMETRY_CUDA_JOB_RUNNING=1, CUGEO_GEOMETRY_CUDA_JOB_SUCCEEDED=2, CUGEO_GEOMETRY_CUDA_JOB_FAILED=3, CUGEO_GEOMETRY_CUDA_JOB_CANCELLED=4 };
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_job_state state;
    cugeo_geometry_cuda_provider provider;
    cugeo_geometry_cuda_status execution_status;
    uint32_t reserved0;
    /* Monotone native submission checkpoints, not a profiler kernel count. */
    uint64_t submission_progress, host_staging_bytes;
    uint64_t reserved[4];
} cugeo_geometry_cuda_job_info;

/* Submission copies request/target spans and retains all resource handles.
 * Jobs in one context serialize mutable execution scratch. Device descriptors
 * are never copied to host. Every geometry owns its storage, so a caller may
 * release its geometry and index references once submission returns.
 * A cancel that reaches a job before terminal completion is accepted: it
 * stops future submissions, drains already launched work and ends the job
 * CANCELLED with no result, even when the work itself finished or failed; the
 * operation's status and diagnostic are replaced by CUGEO_GEOMETRY_CUDA_CANCELLED. A cancel
 * that arrives after terminal completion is a successful no-op: the job keeps
 * its terminal state, status, diagnostic and result. A caller racing cancel
 * against completion reads which one happened from the job's final state.
 * Cancellation does not impose a deadline on an indivisible native/CUB
 * dispatch. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_evaluate_pairs_submit(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_geometry* regions, const cugeo_geometry_cuda_pairs_request*, cugeo_geometry_cuda_job**, cugeo_geometry_cuda_diagnostic*);
/* Submission owns copies of both maps and all per-pair radius values/validity
 * under the context host budget before returning. Input handles remain retained
 * through completion/drain; caller host slices may be released immediately. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_evaluate_dwithin_pairs_submit(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* left, cugeo_geometry_cuda_geometry* right, const cugeo_geometry_cuda_dwithin_pairs_request*, cugeo_geometry_cuda_job**, cugeo_geometry_cuda_diagnostic*);
/* Copies the prepared request and retains point/index inputs through completion.
 * Geometry/key version and semantic-domain errors are reported by job wait.
 * Supports COUNT_ROWS, EXISTS and NOT_EXISTS; pair cursors have their own cancel.
 * Accepted cancellation drains work and prevents result publication. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_execute_prepared_submit(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_index*, const cugeo_geometry_cuda_prepared_request*, cugeo_geometry_cuda_job**, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_job_retain(cugeo_geometry_cuda_job*);
/* Last release blocks to join the worker and drain its native work. */
CUGEO_GEOMETRY_CUDA_API void cugeo_geometry_cuda_job_release(cugeo_geometry_cuda_job*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_job_query(cugeo_geometry_cuda_job*, cugeo_geometry_cuda_job_info*, cugeo_geometry_cuda_diagnostic*);
/* UINT64_MAX waits indefinitely; zero polls. A timeout returns NOT_READY.
 * Once complete, returns the operation's status and per-job diagnostic. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_job_wait(cugeo_geometry_cuda_job*, uint64_t timeout_ms, cugeo_geometry_cuda_diagnostic*);
/* Before terminal completion the request is accepted and the job ends
 * CANCELLED with no result, whatever its operation returned; after it, a
 * successful no-op that leaves the state, status, diagnostic and result
 * unchanged. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_job_cancel(cugeo_geometry_cuda_job*, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_job_get_result(cugeo_geometry_cuda_job*, cugeo_geometry_cuda_result**, cugeo_geometry_cuda_diagnostic*);
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_job_get_stats(cugeo_geometry_cuda_job*, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);

#ifdef __cplusplus
}
#endif
#endif
