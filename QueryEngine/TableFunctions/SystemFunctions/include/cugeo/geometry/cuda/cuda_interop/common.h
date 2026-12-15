// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_GEOMETRY_CUDA_CUDA_INTEROP_COMMON_H
#define CUGEO_GEOMETRY_CUDA_CUDA_INTEROP_COMMON_H
/* Part of the CUDA interoperability ABI; include cugeo/geometry/cuda/cuda_interop.h.
 * Owns: the CUDA context identity, the free-memory reading of the current
 * device, the host memory reading, the producer-stream ordering rule every
 * descriptor relies on, the device lease handle, and the shared WKB and
 * column flag/validity codes.
 * Does not own: any operation that consumes those codes (the other cuda_interop/ parts)
 * or the core ABI (cugeo/geometry/cuda/api.h). */
#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/arrow_c_device.h"
#include <cuda.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed identity for embedding. The SDK owns the primary-context reference
 * and private stream: callers must not destroy either. Every SDK call restores
 * the calling thread's prior current CUDA context. The selected device's primary
 * context is retained; unavailable ordinals and arbitrary foreign contexts fail
 * explicitly. context, CUDA-context output and device_ordinal output are
 * required; NULL is CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR.
 */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_context_cuda_identity(cugeo_geometry_cuda_context*, CUcontext*, int32_t* device_ordinal, cugeo_geometry_cuda_diagnostic*);

/* One reading of the free memory of the device of the calling thread's
 * current CUDA context, the reading the SDK sizes and admits its own work
 * from. Without a current context it reads, as cudaMemGetInfo does, the CUDA
 * runtime's current device through its primary context. driver_free_bytes and
 * driver_total_bytes are the driver's figures
 * (cuMemGetInfo); their difference is device-wide residency, which bounds
 * nothing. allocatable_bytes is the free memory that sizes work: on a device
 * whose CU_DEVICE_ATTRIBUTE_INTEGRATED is 0 it is driver_free_bytes. An
 * integrated device's free figure leaves out the page cache the kernel
 * reclaims for device allocations; there it is the larger of
 * driver_free_bytes and the bytes /proc/meminfo leaves allocatable
 * (MemAvailable, plus what of the host's allocations free swap can take where
 * the kernel reports the device's allocations as NvMapMemUsed), or
 * driver_free_bytes when /proc/meminfo cannot be read. integrated is that
 * attribute (1 or 0), read once per device for the process; a device whose
 * attribute cannot be read is taken as discrete. The output's struct_size and zero
 * extension are checked as for
 * every output record (CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR). When the
 * driver cannot report the device's memory the call fails with
 * CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, or CUGEO_GEOMETRY_CUDA_CAPACITY for driver memory exhaustion, and
 * leaves the reading unwritten. */
typedef struct {
    uint32_t struct_size;
    uint32_t integrated;
    uint32_t reserved0;
    uint64_t driver_free_bytes, driver_total_bytes;
    uint64_t allocatable_bytes;
} cugeo_geometry_cuda_device_free_memory;
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_device_free_memory_get(cugeo_geometry_cuda_device_free_memory*, cugeo_geometry_cuda_diagnostic*);

/* The host's memory as /proc/meminfo reports it, in bytes: total_bytes is
 * MemTotal and available_bytes MemAvailable, which counts the page cache the
 * kernel reclaims. Read on every call; needs no CUDA context. The output's
 * struct_size and zero extension are checked as for every output record. When
 * /proc/meminfo cannot be read or lacks either field the call fails with
 * CUGEO_GEOMETRY_CUDA_UNSUPPORTED and leaves the reading unwritten. */
typedef struct {
    uint32_t struct_size;
    uint64_t total_bytes, available_bytes;
} cugeo_geometry_cuda_host_memory;
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_host_memory_get(cugeo_geometry_cuda_host_memory*, cugeo_geometry_cuda_diagnostic*);

/* Producer streams. A descriptor's producer_stream must be an explicit,
 * nondefault stream of the descriptor's context. On entry the SDK records an
 * event on it and orders its own stream after that event, so the call sees
 * exactly the device work ordered before that point of producer_stream.
 * Every write to the descriptor's device inputs (and to caller buffers the
 * call writes) must therefore be enqueued on producer_stream before the
 * call, enqueued on a stream producer_stream waits for (cuStreamWaitEvent)
 * before the call, or complete (for example after cuStreamSynchronize on
 * the writing stream) before the call. A synchronous copy is not enough by
 * itself: cuMemcpyHtoD/cudaMemcpy from pageable host memory may return
 * before its DMA lands, and work on the legacy default stream does not order
 * a CU_STREAM_NON_BLOCKING producer_stream. Inputs remain immutable and live
 * as each descriptor states. */

/* Stream-ordered calls. A descriptor whose stream field is set (an explicit,
 * nondefault stream of the context's CUDA context) makes its call
 * stream-ordered: the SDK orders its own stream after the work enqueued on
 * stream before the call, as for a producer stream, enqueues the call's
 * device work without a host wait, and makes stream wait for that work
 * before returning. Work enqueued on stream after the call therefore sees
 * the call's outputs and device words. A failure the device finds is not a
 * returned status: the call writes a failure word to device memory the
 * caller names (8-byte aligned, in a mapped, non-managed allocation of the
 * context's CUDA context): 0 on success, otherwise a nonzero word that
 * cugeo_geometry_cuda_stream_failure_status decodes into the status and message the
 * blocking call would have returned. The returned status covers only what
 * the host checks before enqueueing. The SDK reads no host memory after
 * the call returns: it copies every host descriptor it needs first. Device
 * inputs are read in stream order and stay borrowed, live and immutable,
 * until stream reaches the work enqueued after the call. The SDK's own
 * device storage that the call's work uses is freed in stream order on the
 * context's stream, after that work, so a resource may be released at any
 * point (see each call), and its storage leaves
 * cugeo_geometry_cuda_memory_info.owned_device_bytes at the release. With a
 * device_allocator, releasing a resource does not wait for the device unless
 * it destroys the context. Without one, the storage is a VMM mapping, which
 * cannot be unmapped in stream order: a release that unmaps a mapping while
 * the context's stream has work pending first waits for that stream, so
 * releases with no work queued between them wait at most once. Destroying
 * the context waits for its stream; children retain the context, so the
 * release that destroys it is the context's own last release or, once that
 * has happened, the last child's. A host failure after work was enqueued
 * waits for that work before returning. */
/* The device words of a stream-ordered geometry export, by index. */
typedef uint8_t cugeo_geometry_cuda_stream_outcome_word;
enum {
    CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_FAILURE = 0,
    CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_NULL_COUNT = 1,
    CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_PAYLOAD_BYTES = 2,
    CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_WORDS = 3
};
/* The status of a failure word a stream-ordered call wrote, read back to the
 * host: CUGEO_GEOMETRY_CUDA_SUCCESS for 0, otherwise the call's failure status with its
 * message in the diagnostic, and CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR for a word no
 * stream-ordered call writes. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_stream_failure_status(uint64_t failure, cugeo_geometry_cuda_diagnostic*);

typedef struct cugeo_geometry_cuda_device_lease cugeo_geometry_cuda_device_lease;
typedef uint32_t cugeo_geometry_cuda_row_state_encoding;
enum { CUGEO_GEOMETRY_CUDA_GEOMETRY_ROW_STATE_U8 = 1 };
typedef uint32_t cugeo_geometry_cuda_wkb_validity_encoding;
enum { CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ALL_VALID = 0, CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP = 1 };
/* cugeo_geometry_cuda_cuda_wkb_column_desc.flags and cugeo_geometry_cuda_wkb_host_column_desc.flags. */
typedef uint32_t cugeo_geometry_cuda_wkb_flags;
enum {
    /* offsets addresses rows+1 signed int64 byte offsets (Arrow LargeBinary /
     * libcudf large strings) and offsets_bytes is (rows+1)*8; the pointer
     * stays typed const int32_t* for ABI stability and must be 8-byte
     * aligned. */
    CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64 = 1u << 0,
    /* Planar XY projection: Z and M are validated
     * structurally but not copied, every z/m slot is zero, dimensions[row] is
     * CUGEO_GEOMETRY_CUDA_XY and the decoded geometry reports CUGEO_GEOMETRY_CUDA_AXES_MASK_XY. The
     * report's axes_mask still names the input's observed dimensions. Without
     * it Z and M are retained. */
    CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY = 1u << 1,
    /* Records are EWKB, whose writer (geometry_send, ST_AsEWKB) omits
     * the SRID exactly when it is 0: a record without an EWKB SRID has SRID 0
     * instead of inheriting identity.srid, so it is SRID_MISMATCH unless
     * identity.srid is 0. Records with an EWKB SRID are unaffected.
     * CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID takes precedence over this policy. */
    CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID = 1u << 2,
    /* payload and offsets are an Arrow/libcudf strings column of hexadecimal
     * WKB/EWKB text (canonical hexadecimal geometry text output, e.g.
     * "0101000020E6100000..."): two hex digits (0-9, a-f, A-F) per byte, no
     * prefix, separators or surrounding whitespace, exactly as the reference's
     * geometry input parses it. Row count, offsets width, validity and decode
     * status/SRID policies are
     * unchanged by hex decoding. A present row with an odd digit count
     * or a non-hex byte is INVALID_HEX; a row whose text offsets leave the
     * character buffer is INVALID_OFFSETS; an empty present row decodes as an
     * empty record (TRUNCATED). The flag is independent of
     * CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID: a hex record without an EWKB SRID inherits
     * identity.srid unless that flag is also set. */
    CUGEO_GEOMETRY_CUDA_WKB_INPUT_HEX = 1u << 3,
    /* Every present record uses identity.srid, including an explicit zero.
     * A root EWKB SRID is consumed but overridden; CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID
     * has no effect. Coordinates and dimensions are unchanged. Embedded
     * member SRIDs retain their typed refusal. The caller supplies an
     * already valid identity; this flag performs no SRID normalization. */
    CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID = 1u << 4,
    /* A row rejected as a malformed record decodes as a NULL row instead of
     * failing the call (see cugeo_geometry_cuda_geometry_decode_wkb_device). */
    CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED = 1u << 5,
    /* The records label the column, as PostGIS's one-argument
     * ST_GeomFromWKB does: a record's SRID is its root EWKB SRID clamped as
     * PostGIS clamps it (nonpositive to 0, past 999999 to
     * 999000 + srid % 999), or 0 without one, and no record is
     * SRID_MISMATCH. When the decoded records
     * share one SRID the geometry's identity.srid is that SRID; with no
     * decoded record it is the caller's identity.srid. A row admitted as NULL
     * under CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED is no decoded record. Decoded records of
     * different SRIDs fail the decode with CUGEO_GEOMETRY_CUDA_UNSUPPORTED, after every
     * row-level failure: one geometry holds one SRID. Combined with
     * CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID it is CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
     * CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID adds nothing to it. */
    CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID = 1u << 6
};
typedef uint32_t cugeo_geometry_cuda_column_validity_encoding;
enum {
    CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID=0,
    CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8=1,
    CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP=2
};
typedef uint32_t cugeo_geometry_cuda_point_region_accumulator_kind;
enum {
    CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID=1,
    CUGEO_GEOMETRY_CUDA_POINT_REGION_SUM_VALID_I64=2,
    CUGEO_GEOMETRY_CUDA_POINT_REGION_MAX_ACCUMULATORS=8
};
#ifdef __cplusplus
}
#endif
#endif
