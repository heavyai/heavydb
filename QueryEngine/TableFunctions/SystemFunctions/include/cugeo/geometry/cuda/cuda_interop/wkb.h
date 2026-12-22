// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_GEOMETRY_CUDA_CUDA_INTEROP_WKB_H
#define CUGEO_GEOMETRY_CUDA_CUDA_INTEROP_WKB_H
/* Part of the CUDA interoperability ABI; include cugeo/geometry/cuda/cuda_interop.h.
 * Owns: device and host WKB/EWKB column decode: row statuses, the decode report,
 * the column descriptors and the WKB row-state scan.
 * Does not own: the other geometry formats (cuda_interop/geometry_import.h,
 * cuda_interop/file_decode.h) or geometry export (cuda_interop/geometry_export.h). */
#include "cugeo/geometry/cuda/cuda_interop/common.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Per-row WKB decode status, written to cugeo_geometry_cuda_cuda_wkb_column_desc.row_status.
 * Values below CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE are decoded rows (NULL, or the byte
 * order of a present record: MIXED when a member's order differs from its
 * root's), the rest name why a row was rejected. An EWKB SRID or a Z/M
 * dimension alone does not reject a row. A row carries
 * its first failure in decode order: structure, then the EWKB SRID, then
 * MultiPoint member coordinates, then ring closure, then coordinates. */
typedef uint8_t cugeo_geometry_cuda_wkb_row_status;
enum {
    CUGEO_GEOMETRY_CUDA_WKB_ROW_NULL = 0,
    CUGEO_GEOMETRY_CUDA_WKB_ROW_LITTLE_ENDIAN = 1,
    CUGEO_GEOMETRY_CUDA_WKB_ROW_BIG_ENDIAN = 2,
    CUGEO_GEOMETRY_CUDA_WKB_ROW_MIXED_ENDIAN = 3,
    CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE = 10,
    CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_BYTE_ORDER = 10,      /* byte-order flag not 0/1 */
    CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED = 11,               /* record shorter than it declares */
    CUGEO_GEOMETRY_CUDA_WKB_ROW_COUNT_OVERFLOW = 12,          /* a declared count above INT32_MAX */
    CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_OFFSETS = 13,         /* Arrow offsets outside the payload */
    CUGEO_GEOMETRY_CUDA_WKB_ROW_UNSUPPORTED_DIMENSION = 14,   /* EWKB Z/M flags over an ISO Z/M code */
    CUGEO_GEOMETRY_CUDA_WKB_ROW_GEOMETRY_COLLECTION = 15,     /* family 7, any dimension or SRID */
    CUGEO_GEOMETRY_CUDA_WKB_ROW_UNSUPPORTED_FAMILY = 16,      /* family outside 1..7 (curves, surfaces) */
    CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_FAMILY_MISMATCH = 17,/* member family differs from the multi's */
    CUGEO_GEOMETRY_CUDA_WKB_ROW_TRAILING_BYTES = 18,          /* bytes after the declared record */
    CUGEO_GEOMETRY_CUDA_WKB_ROW_TOO_FEW_POINTS = 19,          /* 1-point LineString, ring below 4 points */
    CUGEO_GEOMETRY_CUDA_WKB_ROW_RING_NOT_CLOSED = 20,         /* first and last ring XY bits differ */
    CUGEO_GEOMETRY_CUDA_WKB_ROW_NONFINITE_COORDINATE = 21,    /* non-finite region-layout XY */
    CUGEO_GEOMETRY_CUDA_WKB_ROW_FAMILY_NOT_REQUESTED = 22,    /* valid family outside the requested kind */
    CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_DIMENSION_MISMATCH = 23, /* member Z/M differs from the multi's */
    CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_SRID = 24,           /* member carries its own EWKB SRID */
    CUGEO_GEOMETRY_CUDA_WKB_ROW_SRID_MISMATCH = 25,           /* EWKB SRID differs from identity.srid */
    CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_HEX = 26              /* CUGEO_GEOMETRY_CUDA_WKB_INPUT_HEX text with an odd digit
                                                   count or a non-hex byte */
};

/* Host summary of one decode (cugeo_geometry_cuda_cuda_wkb_column_desc.report). Initialize
 * with CUGEO_GEOMETRY_CUDA_STRUCT_INIT; the SDK clears it on entry. row_statuses_final is 1
 * when every row went through structural, ring and coordinate validation, so
 * row_status/row_srid hold one final entry per row: on success, and on a
 * row-level rejection (CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR/CUGEO_GEOMETRY_CUDA_UNSUPPORTED naming a row). It
 * stays 0 for descriptor, capacity, device and column-level failures (such as
 * CUGEO_GEOMETRY_CUDA_ANY mixing Point with region families), whose per-row outputs are
 * unspecified. failed_rows counts rows at or above CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE;
 * first_failure_* describe the lowest such row, and first_failure_family is its
 * WKB family (1..7) when the status is FAMILY_NOT_REQUESTED or
 * GEOMETRY_COLLECTION, else 0. family_mask, axes_mask and srid_min/srid_max
 * summarize the rows whose structure was admitted (including rows later
 * rejected for ring closure or coordinates): family_mask is the union of their
 * families (NULL rows have none, so it is 0 when no row is present);
 * axes_mask the union of their dimensions, NULL rows counting as XY;
 * srid_min/srid_max bound the SRIDs of decoded rows (identity.srid, or 0
 * under CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID or CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID, for a record without
 * an EWKB SRID; always
 * identity.srid under CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID) and are
 * INT32_MAX/INT32_MIN when there is none.
 * nonempty_multipolygon is 1 when such a MultiPolygon row holds a vertex,
 * otherwise 0. EMPTY members alone do not make a MultiPolygon nonempty.
 * first_point_row and first_region_row are the lowest such Point row and the
 * lowest such row of any other family (UINT64_MAX when none), so a caller
 * that declares a family set can name a row of a successfully decoded mixed
 * CUGEO_GEOMETRY_CUDA_ANY column that falls outside it. */
typedef struct {
    uint32_t struct_size;
    uint32_t row_statuses_final, first_failure_status;
    uint64_t failed_rows, first_failure_row;
    uint32_t first_failure_family;
    cugeo_geometry_cuda_family_mask family_mask;
    cugeo_geometry_cuda_axes_mask axes_mask;
    uint32_t nonempty_multipolygon;
    int32_t srid_min, srid_max;
    uint64_t first_point_row, first_region_row;
    uint64_t reserved[2];
} cugeo_geometry_cuda_cuda_wkb_decode_report;

/* Device-resident Arrow/libcudf binary-column view. offsets is rows+1 signed
 * int32 byte offsets into payload, or int64 offsets when flags carries
 * CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64; sliced columns may begin at a nonzero offset. Row
 * counts, payload sizes and decoded extents are 64-bit (payload below 2^60
 * bytes, rows below 2^56, CUGEO_GEOMETRY_CUDA_REGION/CUGEO_GEOMETRY_CUDA_ANY rows below INT32_MAX*32); larger
 * columns fail
 * with CUGEO_GEOMETRY_CUDA_CAPACITY. Int64 Parquet views require consumer opt-in
 * (CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS). validity is an Arrow
 * least-significant-bit-first bitmap, or null for
 * an all-valid column.
 *
 * Records are ISO WKB (type F, 1000+F Z, 2000+F M, 3000+F ZM) or EWKB
 * (Z 0x80000000, M 0x40000000 and SRID 0x20000000 flags; the 4-byte SRID
 * follows the type word). The SRID flag may also mark an ISO code; Z/M flags
 * over an ISO Z/M code are UNSUPPORTED_DIMENSION. Root and member byte orders
 * and encodings are independent: an ISO member of an EWKB multi geometry (or
 * the reverse) is accepted when it states the same dimension. A count above
 * INT32_MAX is COUNT_OVERFLOW. CUGEO_GEOMETRY_CUDA_POINT accepts Point. CUGEO_GEOMETRY_CUDA_REGION accepts
 * LineString, Polygon, MultiPoint, MultiLineString and MultiPolygon, mixed by
 * row. A member of a multi geometry must repeat its parent's Z/M and carry no
 * SRID. Unless
 * flags carries CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY, Z and M are retained: each vertex
 * is four binary64 slots [x, y, z, m], with z and m zero where the record has
 * no such ordinate, dimensions[row] reports the record's XY/XYZ/XYM/XYZM and
 * the geometry's axes_mask is their union. Z and M are copied bit for bit.
 * A Point or MultiPoint member whose X and Y are NaN is EMPTY, whatever its Z
 * and M. A Point-layout row keeps any other XY, NaN and
 * infinities included, as a NONEMPTY Point; region-layout XY (a Point among
 * region rows included) must be finite. Polygon rings have at least four coordinates
 * and bit-identical
 * first/last XY; +0 and -0 differ, and Z/M are not compared. A mismatch is
 * CUGEO_GEOMETRY_CUDA_WKB_ROW_RING_NOT_CLOSED and fails the call with CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR.
 * WKT EMPTY-member and requested-family rules are in cugeo_geometry_cuda_cuda_wkt_column_desc
 * (cuda_interop/geometry_import.h).
 * A multi geometry keeps every member in record order: an EMPTY member (a Point member
 * with
 * all-NaN ordinates, a LineString or Polygon member with no points or rings)
 * is a ringless part (cugeo_geometry_cuda_geometry_desc), counted by the geometry's
 * empty_parts. A row is NONEMPTY exactly when it holds a vertex, so
 * MULTIPOINT(EMPTY, EMPTY) is an EMPTY row of two parts and MULTIPOINT EMPTY
 * one of none; an EMPTY Point, LineString or Polygon row holds no part.
 * The curve/surface families are typed rejections, as is GeometryCollection
 * except under CUGEO_GEOMETRY_CUDA_ANY (below).
 *
 * CUGEO_GEOMETRY_CUDA_ANY is family-agnostic: the one structural scan accepts every record
 * either kind accepts and reports the union of the families of decoded (non-
 * NULL) rows. A column with only Point rows is laid
 * out as CUGEO_GEOMETRY_CUDA_POINT; a column with only region-family rows is laid out as
 * CUGEO_GEOMETRY_CUDA_REGION; a column mixing Points with region families is also laid out
 * as CUGEO_GEOMETRY_CUDA_REGION, each Point row as family 1 (see cugeo_geometry_cuda_geometry_desc).
 * Operations accept such Point rows where their semantics are defined for
 * Point operands (topological predicates, pairwise areas); proximity
 * operations still require Polygon/MultiPolygon rows and fail with
 * CUGEO_GEOMETRY_CUDA_UNSUPPORTED. CUGEO_GEOMETRY_CUDA_POINT and CUGEO_GEOMETRY_CUDA_REGION stay strict: a row of the
 * other family is FAMILY_NOT_REQUESTED, and a GeometryCollection row is
 * GEOMETRY_COLLECTION.
 * CUGEO_GEOMETRY_CUDA_ANY also admits GeometryCollection rows, nested to any depth: every
 * member follows the multi geometry member rules above (its parent's Z/M, no
 * SRID, a Multi's members of its family), and every leaf the finite-XY,
 * all-NaN EMPTY Point and ring rules, at any depth. A column holding one is
 * published as CUGEO_GEOMETRY_CUDA_WKB storage (cugeo_geometry_cuda_geometry_desc), whatever its other
 * rows, Points beside regions included: each present row keeps its record,
 * with its root SRID word removed and its EWKB SRID flag cleared (the
 * geometry's identity carries the SRID), its byte orders, Z and M; states,
 * dimensions and families describe the root, and the report's family_mask
 * includes CUGEO_GEOMETRY_CUDA_FAMILY_GEOMETRYCOLLECTION. An all-NaN Point leaf is EMPTY
 * there as in the layouts. Such a column with Z or M under
 * CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY fails with CUGEO_GEOMETRY_CUDA_UNSUPPORTED, since the
 * storage keeps every ordinate.
 * With no present row, declared_family_mask selects the layout and schema;
 * without a declaration CUGEO_GEOMETRY_CUDA_ANY selects the Point default.
 *
 * Under every kind a NULL row contributes no family: the geometry's
 * family_mask is the union of the present rows' families, so NULL rows never
 * widen it past a column's declared families. A geometry with no present row
 * reports declared_family_mask when nonzero, otherwise its kind's default
 * family (Point, or Polygon for CUGEO_GEOMETRY_CUDA_REGION), which the report's family_mask
 * (0) does not include. In a region layout a NULL row is XY and holds the
 * lowest family of the geometry's family_mask, so every row lies within the
 * evidence its storage view carries to cugeo_geometry_cuda_geometry_fill_device. A
 * declaration is a set of the supported Point/region family bits; a present
 * row outside it is CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR. A declaration incompatible with an
 * explicit kind is CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR. CUGEO_GEOMETRY_CUDA_ANY shares the CUGEO_GEOMETRY_CUDA_REGION
 * row-count domain.
 *
 * A record without an EWKB SRID inherits identity.srid (under
 * CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID it has SRID 0 instead); a record SRID that differs
 * from a UNIFORM identity.srid is SRID_MISMATCH. PER_VALUE mode retains each
 * present record's normalized label, including EMPTY, in SDK-owned row storage;
 * a label outside 0..999999 is SRID_MISMATCH. It changes no coordinate.
 * With CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID every
 * present record instead uses identity.srid, including zero, overriding any
 * root EWKB SRID and CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID. The root SRID bytes are still
 * consumed and all structural checks and member-SRID refusals apply. This
 * changes metadata only: coordinates and dimensions retain their values.
 * The caller supplies a valid identity; SRID normalization belongs to it.
 * With CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID no record is SRID_MISMATCH: each record has its
 * EWKB SRID or 0, the geometry takes the decoded records' one SRID (the
 * caller's identity.srid when none decodes), and decoded records of
 * different SRIDs fail with CUGEO_GEOMETRY_CUDA_UNSUPPORTED once no row has failed,
 * reading "WKB rows carry different SRIDs (<min> and <max>)"; the report's
 * srid_min/srid_max name them. RECORD_SRID requires UNIFORM identity mode;
 * combining it with PER_VALUE is CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR.
 *
 * Every row is validated independently and receives a CUGEO_GEOMETRY_CUDA_WKB_ROW_* status.
 * The decode fails closed when any row fails: no geometry is returned, and the
 * status follows the lowest failing row: CUGEO_GEOMETRY_CUDA_CRS_MISMATCH for SRID_MISMATCH,
 * CUGEO_GEOMETRY_CUDA_UNSUPPORTED for a capability gap (UNSUPPORTED_DIMENSION,
 * GEOMETRY_COLLECTION, UNSUPPORTED_FAMILY, FAMILY_NOT_REQUESTED,
 * EMBEDDED_SRID), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR otherwise. The diagnostic reads
 * "invalid WKB row N: <reason>" for that row ("unsupported geometry family
 * <Name>" for FAMILY_NOT_REQUESTED and GEOMETRY_COLLECTION).
 *
 * With CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED, a row rejected as a malformed record (a
 * failure that is CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR above) decodes as a NULL row: the
 * geometry, its info and the report's family_mask, axes_mask, srid_min/max
 * and first_point_row/first_region_row are those of the same column with
 * those rows' validity cleared, so such a row contributes no family,
 * dimension, SRID or storage. row_status names each such row with its
 * failure, and row_srid holds 0 for it. A capability or CRS rejection still
 * fails the call, with the status, diagnostic and report the column with the
 * malformed rows' validity cleared fails with. A call that admits rows
 * succeeds with report.failed_rows and first_failure_* describing them, and
 * its diagnostic, when supplied, keeps status CUGEO_GEOMETRY_CUDA_SUCCESS and holds the
 * message the call without the flag fails with (CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR).
 *
 * Optional outputs, all written on the SDK stream and complete when this
 * blocking call returns (see cugeo_geometry_cuda_cuda_wkb_decode_report.row_statuses_final):
 * row_status receives one CUGEO_GEOMETRY_CUDA_WKB_ROW_* byte per row; row_srid receives one
 * int32 per row: the SRID of a decoded record (its EWKB SRID or the inherited
 * identity.srid; always identity.srid under CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID), the
 * offending record SRID of an SRID_MISMATCH row (0 for a
 * record without one under CUGEO_GEOMETRY_CUDA_WKB_POSTGIS_SRID), 0 for a record without
 * one under CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID, and 0 for
 * NULL rows and rows whose structure was rejected; both are device
 * allocations in this context of exactly rows entries
 * (row_status_bytes = rows, row_srid_bytes = rows*4, 4-byte aligned) that must
 * not overlap the payload, offsets or validity spans (CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR),
 * and must be null with a zero size when absent.
 * report is a host summary.
 *
 * The SDK waits for producer_stream and returns provider-owned structural
 * geometry. Input allocations must remain immutable and live until this
 * blocking call returns. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_geometry_kind kind;
    cugeo_geometry_cuda_wkb_flags flags;
    uint64_t rows, payload_bytes;
    const uint8_t* payload;
    const int32_t* offsets;
    uint64_t offsets_bytes;
    const uint8_t* validity;
    uint64_t validity_bytes, validity_bit_offset;
    cugeo_geometry_cuda_wkb_validity_encoding validity_encoding;
    uint32_t reserved0;
    cugeo_geometry_cuda_geometry_identity identity;
    CUcontext cuda_context;
    CUstream producer_stream;
    int32_t device_ordinal;
    cugeo_geometry_cuda_family_mask declared_family_mask;
    cugeo_geometry_cuda_wkb_row_status* row_status;
    uint64_t row_status_bytes;
    int32_t* row_srid;
    uint64_t row_srid_bytes;
    cugeo_geometry_cuda_cuda_wkb_decode_report* report;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_wkb_column_desc;

/* A successful CUGEO_GEOMETRY_CUDA_WKB_INPUT_HEX decode includes the 8-byte decoded-size
 * planning read in stats.d2h_bytes and one additional stats.scalar_reads unit
 * relative to the equivalent binary WKB column. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_decode_wkb_device(
    cugeo_geometry_cuda_context*, const cugeo_geometry_cuda_cuda_wkb_column_desc*, cugeo_geometry_cuda_geometry**,
    cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);

/* Outputs of cugeo_geometry_cuda_geometry_wkb_states_device: one byte per row each, device
 * allocations in the column's context of exactly column->rows bytes that do
 * not overlap the column's payload, offsets or validity spans
 * (CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR). row_states (required when rows > 0) receives
 * CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_EMPTY or CUGEO_GEOMETRY_CUDA_NONEMPTY; row_families (optional: null
 * with a zero size) receives the record's WKB family 1..7, 0 for NULL. flags
 * and reserved must be zero. Both are unspecified for a failed row. */
typedef struct {
    uint32_t struct_size;
    uint32_t flags, reserved0;
    cugeo_geometry_cuda_row_state* row_states;
    uint64_t row_states_bytes;
    uint8_t* row_families;
    uint64_t row_families_bytes;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_wkb_states_desc;

/* Per-row emptiness (and family) of a device WKB/EWKB column without decoding
 * it. The
 * column descriptor is cugeo_geometry_cuda_geometry_decode_wkb_device's; kind must be
 * CUGEO_GEOMETRY_CUDA_ANY (every family, GeometryCollection included); CUGEO_GEOMETRY_CUDA_WKB_INPUT_HEX
 * is CUGEO_GEOMETRY_CUDA_UNSUPPORTED; CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY has no effect.
 * row_status, row_srid and report carry the decoder's meanings, and a row is
 * validated and reported exactly as that decoder does (byte order,
 * truncation, counts, families and dimensions of members, EWKB SRIDs,
 * trailing bytes, too few points, ring closure on bit-identical XY) with these
 * differences:
 *   - GeometryCollection rows are admitted, nested to any depth; each member
 *     repeats the root's Z/M and carries no SRID, as a multi member does.
 *   - Ordinates are not checked for finiteness: a Point is EMPTY exactly when
 *     its X and Y are NaN, whatever its Z and M (POINT Z (NaN NaN 5) is
 *     POINT Z EMPTY), and is NONEMPTY otherwise (POINT(NaN 1) and
 *     POINT(1 Inf) included). The decoder rejects the rows among these that
 *     are not all-NaN because its consumers need finite coordinates;
 *     emptiness does not.
 *   - Under CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID, records of different SRIDs are admitted:
 *     no geometry is built, so no column SRID is needed.
 * A row is EMPTY when it holds no point: an EMPTY Point, a LineString with no
 * points, a Polygon with no rings, or a multi geometry or GeometryCollection
 * whose members (recursively) are all EMPTY or that has none. The call fails
 * closed like the decoder: CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, CUGEO_GEOMETRY_CUDA_UNSUPPORTED or
 * CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR for the lowest failing row, with report naming it.
 * CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED carries the decoder's meaning: a row rejected as a
 * malformed record (a failure that is CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR) reads as a NULL
 * row (row_states CUGEO_GEOMETRY_CUDA_NULL, row_families 0, row_srid 0), the report's
 * family_mask, axes_mask and srid_min/max are those of the column with those
 * rows' validity cleared, row_status names each such row with its failure,
 * and a capability or CRS rejection still fails the call as that column
 * fails. A call that admits rows succeeds with report.failed_rows and
 * first_failure_* describing them, and its diagnostic, when supplied, keeps
 * status CUGEO_GEOMETRY_CUDA_SUCCESS and holds the message the call without the flag fails
 * with. It blocks until every output is written
 * on the SDK stream. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_wkb_states_device(
    cugeo_geometry_cuda_context*, const cugeo_geometry_cuda_cuda_wkb_column_desc* column,
    const cugeo_geometry_cuda_cuda_wkb_states_desc* out, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);

/* Host-resident WKB/EWKB column, such as a PostgreSQL geometry column streamed
 * through binary COPY. Records, kind, flags, validity, identity (including
 * the SRID policy), per-row statuses, report and failure statuses follow
 * cugeo_geometry_cuda_geometry_decode_wkb_device exactly: this entry copies offsets,
 * payload and validity into provider-owned device staging on the SDK stream,
 * runs that decoder, and releases the staging before it returns. The staging
 * is charged to the context's owned device budget alongside the decoded
 * geometry, so both must fit.
 *
 * Every span is host memory, readable for its byte extent and immutable until
 * this blocking call returns; offsets is aligned to its width (4, or 8 with
 * CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64). row_status (rows bytes) and row_srid (rows int32,
 * 4-byte aligned) are optional host outputs, null with a zero size when
 * absent. They are written only when the decode reached final row statuses
 * (report.row_statuses_final is 1), whether or not the caller supplies a
 * report; otherwise they are left untouched. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_geometry_kind kind;
    cugeo_geometry_cuda_wkb_flags flags;
    uint64_t rows, payload_bytes;
    const uint8_t* payload;
    const int32_t* offsets;
    uint64_t offsets_bytes;
    const uint8_t* validity;
    uint64_t validity_bytes, validity_bit_offset;
    cugeo_geometry_cuda_wkb_validity_encoding validity_encoding;
    uint32_t reserved0;
    cugeo_geometry_cuda_geometry_identity identity;
    cugeo_geometry_cuda_wkb_row_status* row_status;
    uint64_t row_status_bytes;
    int32_t* row_srid;
    uint64_t row_srid_bytes;
    cugeo_geometry_cuda_cuda_wkb_decode_report* report;
    uint64_t reserved[4];
} cugeo_geometry_cuda_wkb_host_column_desc;

CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_decode_wkb_host(
    cugeo_geometry_cuda_context*, const cugeo_geometry_cuda_wkb_host_column_desc*, cugeo_geometry_cuda_geometry**,
    cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
#ifdef __cplusplus
}
#endif
#endif
