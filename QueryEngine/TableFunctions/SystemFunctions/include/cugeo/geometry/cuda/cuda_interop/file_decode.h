// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_GEOMETRY_CUDA_CUDA_INTEROP_FILE_DECODE_H
#define CUGEO_GEOMETRY_CUDA_CUDA_INTEROP_FILE_DECODE_H
/* Part of the CUDA interoperability ABI; include cugeo/geometry/cuda/cuda_interop.h.
 * Owns: FileGDB and FlatGeobuf geometry decode, decimal text parsing, CSV record structure,
 * GeoJSON geometry decode and GeoJSON document framing.
 * Does not own: WKB, WKT, GeoArrow or Shapefile decode (cuda_interop/wkb.h,
 * cuda_interop/geometry_import.h) or geometry export. */
#include "cugeo/geometry/cuda/cuda_interop/common.h"
#ifdef __cplusplus
extern "C" {
#endif
/* FileGDB geometry-row outcome. DECODED includes NULL and typed EMPTY;
 * their distinct states are retained in the resulting geometry. */
typedef uint8_t cugeo_geometry_cuda_filegdb_row_status;
enum {
    CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_DECODED = 0,
    CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_BOUNDS = 1,
    CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_TRUNCATED = 2,
    CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_VARINT_OVERFLOW = 3,
    CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_OVERLONG = 4,
    CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_COUNTS = 5,
    CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_TYPE = 6,
    CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_AXES = 7,
    CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_COORDINATE_OVERFLOW = 8,
    CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_NONFINITE = 9,
    CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_POINT_EMPTY = 10,
    CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_CARDINALITY = 11,
    CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_TRAILING = 12,
    CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_CLOSURE = 13,
    CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_UNSUPPORTED_TYPE = 128,
    CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_UNSUPPORTED_ENCODING = 129
};

typedef uint32_t cugeo_geometry_cuda_filegdb_flags;
enum { CUGEO_GEOMETRY_CUDA_FILEGDB_ADMIT_REJECTED = 1u << 0 };

/* Ordinary version-3 FileGDB geometry fields, in requested row order. data,
 * offsets and lengths are device-resident, non-managed spans in this context;
 * offsets/lengths each contain rows aligned uint64 entries (span_bytes=rows*8).
 * Each present row is bounded by its own [offset,offset+length), within data.
 * Arrow LSB-first validity uses validity_bit_offset; ALL_VALID requires no
 * bitmap, bytes or bit offset. A NULL row ignores its offset/length values.
 *
 * geometry_type is the declared WKB family 1..6, not a FileGDB shape code.
 * kind is ANY or its layout (POINT for family1, REGION otherwise). Encoded
 * multipart lines/polygons may promote the single family to its Multi family.
 * allowed_axes is XY..XYZM as a Z/M admission bound; it is not schema HasZ/
 * HasM evidence. Use XYZM when row axes are not closed by independent evidence.
 * Each row retains its encoded axes, including typed EMPTY; NULL reports XY.
 * origin/scale slots are X,Y,Z,M: active scales must be positive finite and
 * origins finite. Coordinate conversion divides then adds with separate
 * binary64 rounding. Point is unsigned-minus-one; multipart signed deltas
 * carry across every part. Only actual encoded EMPTY line members remain
 * ringless parts; a zero-point whole EMPTY has zero members. Polygon rings
 * require four stored points and XY closure; topology follows the pinned
 * GDAL binary64 probes without repair or inferred validity assurance.
 *
 * source_srid=0 inherits identity.srid; a nonzero disagreement is CRS_MISMATCH.
 * No coordinates are transformed. row_status is device output disjoint from
 * all inputs. With flags=0 it is optional and row_status_bytes is exactly rows
 * when supplied, zero otherwise. With CUGEO_GEOMETRY_CUDA_FILEGDB_ADMIT_REJECTED and rows>0
 * it is required, writable and at least rows bytes; only rows bytes are written.
 * After a completed structural scan every entry is final even
 * when a row fails; earlier descriptor/CUDA failures need not write it.
 * With flags=0 any failing row fails the call: unsupported codes give
 * UNSUPPORTED, other row codes BAD_DESCRIPTOR, naming the lowest failing row.
 * ADMIT_REJECTED turns codes TRUNCATED..CLOSURE into NULL placeholders (XY,
 * no members), retaining the rejection code and every other row's position
 * and value. BOUNDS remains BAD_DESCRIPTOR; unsupported codes remain
 * UNSUPPORTED, naming the lowest fatal row even after a recoverable rejection.
 * Invalid quantization for any allowed axis is BAD_DESCRIPTOR in this mode.
 * Allocation/extent exhaustion is CAPACITY, as is polygon ring refinement
 * over CUGEO_GEOMETRY_CUDA_SHAPEFILE_HOLE_WORK_LIMIT for one ring or
 * CUGEO_GEOMETRY_CUDA_SHAPEFILE_RECORD_WORK_LIMIT for one row's rings (outer-ring edges
 * tested, each index box tested one). A failed call publishes no handle.
 *
 * The blocking call waits for producer_stream and copies to provider-owned
 * geometry. Inputs stay immutable and live until return, including on failure. Outputs and row statuses are
 * complete on return after a completed scan; retain the geometry/leases by
 * the ordinary SDK lifetime rules. Context/device, identity/assurance and
 * resource accounting follow the existing import contract. Rows are below
 * INT32_MAX*32. Unknown flags and nonzero reserved words are BAD_DESCRIPTOR;
 * exact descriptor size required. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_geometry_kind kind;
    cugeo_geometry_cuda_filegdb_flags flags;
    uint32_t geometry_type;
    cugeo_geometry_cuda_dimension allowed_axes;
    cugeo_geometry_cuda_column_validity_encoding validity_encoding;
    uint64_t rows;
    const uint8_t* data;
    uint64_t data_bytes;
    const uint64_t* offsets;
    const uint64_t* lengths;
    uint64_t span_bytes;
    const uint8_t* validity;
    uint64_t validity_bytes, validity_bit_offset;
    double origin[4], scale[4];
    cugeo_geometry_cuda_filegdb_row_status* row_status;
    uint64_t row_status_bytes;
    cugeo_geometry_cuda_geometry_identity identity;
    int32_t source_srid;
    int32_t device_ordinal;
    CUcontext cuda_context;
    CUstream producer_stream;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_filegdb_desc;
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_decode_filegdb_device(
    cugeo_geometry_cuda_context*, const cugeo_geometry_cuda_cuda_filegdb_desc*, cugeo_geometry_cuda_geometry**,
    cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);

/* Per-row outcome of a FlatGeobuf geometry decode (row_status values). Values
 * below CUGEO_GEOMETRY_CUDA_FGB_ROW_FIRST_FAILURE are decoded rows; a failing row reports
 * its first failure in decode order (structure, then ring closure, then
 * coordinates). */
typedef uint8_t cugeo_geometry_cuda_flatgeobuf_row_status;
enum {
    CUGEO_GEOMETRY_CUDA_FGB_ROW_NULL = 0,                 /* feature without a geometry */
    CUGEO_GEOMETRY_CUDA_FGB_ROW_DECODED = 1,
    CUGEO_GEOMETRY_CUDA_FGB_ROW_FIRST_FAILURE = 10,
    CUGEO_GEOMETRY_CUDA_FGB_ROW_FEATURE_BOUNDS = 10,      /* size prefix or feature outside features[] */
    CUGEO_GEOMETRY_CUDA_FGB_ROW_FLATBUFFER = 11,          /* root, vtable, field or vector out of bounds */
    CUGEO_GEOMETRY_CUDA_FGB_ROW_GEOMETRY_TYPE = 12,       /* type disagrees with the header, or none under Unknown */
    CUGEO_GEOMETRY_CUDA_FGB_ROW_UNSUPPORTED_TYPE = 13,    /* GeometryCollection, curve, surface, TIN, ... */
    CUGEO_GEOMETRY_CUDA_FGB_ROW_ORDINATES = 14,           /* odd xy, z/m length or presence disagrees */
    CUGEO_GEOMETRY_CUDA_FGB_ROW_UNSUPPORTED_ORDINATE = 15,/* t or tm ordinates present */
    CUGEO_GEOMETRY_CUDA_FGB_ROW_ENDS = 16,                /* ends not increasing, not ending at the count, or misplaced */
    CUGEO_GEOMETRY_CUDA_FGB_ROW_PARTS = 17,               /* parts outside MultiPolygon, nested, or not Polygon */
    CUGEO_GEOMETRY_CUDA_FGB_ROW_TOO_FEW_POINTS = 18,      /* line below 2 or ring below 4 coordinates */
    CUGEO_GEOMETRY_CUDA_FGB_ROW_RING_NOT_CLOSED = 19,     /* ring first and last XY differ */
    CUGEO_GEOMETRY_CUDA_FGB_ROW_NONFINITE = 20,           /* NaN or infinite region-layout XY (or a partly-NaN empty Point) */
    CUGEO_GEOMETRY_CUDA_FGB_ROW_FAMILY_NOT_REQUESTED = 21,/* valid family outside the requested kind */
    CUGEO_GEOMETRY_CUDA_FGB_ROW_CAPACITY = 22             /* MultiPolygon parts exceed the feature's decode budget */
};
/* cugeo_geometry_cuda_cuda_flatgeobuf_desc.flags. ADMIT_REJECTED decodes a malformed
 * feature as a NULL row (cugeo_geometry_cuda_geometry_decode_flatgeobuf_device). */
typedef uint32_t cugeo_geometry_cuda_flatgeobuf_flags;
enum { CUGEO_GEOMETRY_CUDA_FGB_ADMIT_REJECTED = 1u << 0 };

/* FlatGeobuf geometry decode. features is device resident (mapped,
 * non-managed memory of this context) and holds size-prefixed Feature
 * FlatBuffers: feature_offsets (device, rows uint64 entries, 8-byte aligned)
 * gives the byte offset within features of each row's uint32 size prefix, so
 * rows may be any subset of a file's features in any order (a packed Hilbert
 * R-tree search result, or a full scan). Each feature is bounds-checked independently;
 * reads are unaligned-safe.
 *
 * geometry_type is the header GeometryType (0 Unknown, 1 Point ... 6
 * MultiPolygon; 7 and above fail with CUGEO_GEOMETRY_CUDA_UNSUPPORTED) and dimension the
 * header's CUGEO_GEOMETRY_CUDA_XY..CUGEO_GEOMETRY_CUDA_XYZM (has_z, has_m). A feature's Geometry.type must
 * be 0 or the header type; under an Unknown header it must name the family.
 * Row i decodes feature_offsets[i]:
 *   no geometry                NULL row
 *   Point                      CUGEO_GEOMETRY_CUDA_POINT layout; no coordinate, or all
 *                              ordinates NaN, is EMPTY; any other XY, NaN
 *                              and infinities included, is NONEMPTY
 *   LineString                 one part of one sequence (ends absent or [n])
 *   Polygon                    one part; ends (absent: one ring) delimit rings
 *   MultiPoint                 one part of one coordinate per member
 *   MultiLineString            one part per member line (ends, absent: one);
 *                              zero-length members are omitted
 *   MultiPolygon               one part per parts[] Polygon (type 0 or 3,
 *                              own xy/ends/z/m); empty parts are omitted
 * A row without coordinates (MultiPolygon: without nonempty parts) is EMPTY.
 * The layout is the WKB decoder's: a NULL row is XY (in the region layout
 * holding the lowest family of the geometry's family_mask), contributes XY to
 * axes_mask and no family to family_mask.
 * With no present row the geometry reports the header family (the kind's
 * default under an Unknown header).
 * Lines need 2 and rings 4 coordinates, rings must be XY-closed, and
 * region-layout XY (a Point among region rows included) must be finite. Z and M are
 * retained: each vertex is four binary64 slots
 * [x, y, z, m] (absent ordinates +0); every present row reports the header
 * dimension.
 * A (sub)geometry with coordinates must carry z (m) of exactly its coordinate
 * count when the header has Z (M), and none otherwise; t and tm are
 * CUGEO_GEOMETRY_CUDA_UNSUPPORTED. GeometryCollection, curves and surfaces are typed
 * rejections (CUGEO_GEOMETRY_CUDA_UNSUPPORTED).
 *
 * kind requests the layout as for WKB decode: CUGEO_GEOMETRY_CUDA_POINT admits Point rows,
 * CUGEO_GEOMETRY_CUDA_REGION the other families, CUGEO_GEOMETRY_CUDA_ANY lays a column out by its
 * families (Point header: CUGEO_GEOMETRY_CUDA_POINT; other headers: CUGEO_GEOMETRY_CUDA_REGION; Unknown:
 * by the decoded rows, Point when only Points are present, otherwise
 * CUGEO_GEOMETRY_CUDA_REGION, a Point row then one part of one single-vertex sequence with
 * family 1, as for WKB decode). MultiPoint/MultiLineString geometry
 * follows the WKB, WKT, Shapefile and GeoArrow rule for the operations that
 * execute it.
 *
 * source_srid is the header CRS as an SRID (0 when the file has none): a
 * nonzero source_srid that differs from identity.srid fails with
 * CUGEO_GEOMETRY_CUDA_CRS_MISMATCH; 0 inherits identity.srid.
 *
 * A MultiPolygon's parts[] slots may reference one Polygon table, and Polygon
 * tables one xy, z, m or ends vector; each slot decodes as its own part. A
 * feature's decode budget is its size in bytes. Each part, in parts[] order,
 * is charged 4 bytes, 4 per ends entry and 16 per coordinate (8 more for each
 * of z and m the header has), the bytes it occupies when stored apart, before
 * its rings are read; the part that exceeds the budget fails the row with
 * CAPACITY. Parts stored apart always fit, so a row decodes at most one
 * vertex per 16 feature bytes; shared references decode while they fit.
 *
 * Any failing row fails the whole decode, CUGEO_GEOMETRY_CUDA_UNSUPPORTED for
 * UNSUPPORTED_TYPE, UNSUPPORTED_ORDINATE and FAMILY_NOT_REQUESTED,
 * CUGEO_GEOMETRY_CUDA_CAPACITY for CAPACITY and CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR otherwise, naming the
 * lowest failing row ("invalid FlatGeobuf row N: <reason>"). When row_status
 * is non-null it receives one CUGEO_GEOMETRY_CUDA_FGB_ROW_* byte per row (row_status_bytes
 * == rows) whether or not the decode succeeds: a decode failing in its
 * structural scan reports every row's structural status; later failures
 * report final statuses.
 *
 * With CUGEO_GEOMETRY_CUDA_FGB_ADMIT_REJECTED, a malformed feature (a failure that is
 * CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR above) decodes as a NULL row, as a feature without a
 * geometry there would: the geometry and its info are those of the same rows
 * with that feature read as one without a geometry, so it contributes XY and
 * no family. row_status then receives every row's final status, each
 * malformed feature its own failure. UNSUPPORTED_TYPE, UNSUPPORTED_ORDINATE,
 * FAMILY_NOT_REQUESTED, CAPACITY and a CRS mismatch still fail the call, with
 * the status and diagnostic the rows with the malformed features read so fail
 * with. A call that admits rows succeeds, and its diagnostic, when supplied,
 * keeps status CUGEO_GEOMETRY_CUDA_SUCCESS and holds the message the call without the flag
 * fails with.
 *
 * Rows below 2^56; region layouts below the prefix-scan limit
 * (INT32_MAX*32 rows). The call waits for producer_stream, is blocking and
 * copies into provider-owned storage; features and feature_offsets are
 * borrowed until it returns. flags is zero or CUGEO_GEOMETRY_CUDA_FGB_ADMIT_REJECTED and
 * reserved words must be zero; identity takes any assurance tag
 * (cugeo_geometry_cuda_geometry_identity). */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_geometry_kind kind;
    cugeo_geometry_cuda_flatgeobuf_flags flags;
    const uint8_t* features;
    uint64_t features_bytes;
    const uint64_t* feature_offsets;
    uint64_t rows;
    uint32_t geometry_type, dimension;
    int32_t source_srid;
    uint32_t reserved0;
    cugeo_geometry_cuda_flatgeobuf_row_status* row_status;
    uint64_t row_status_bytes;
    cugeo_geometry_cuda_geometry_identity identity;
    CUcontext cuda_context;
    CUstream producer_stream;
    int32_t device_ordinal;
    uint32_t reserved1;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_flatgeobuf_desc;

CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_decode_flatgeobuf_device(
    cugeo_geometry_cuda_context*, const cugeo_geometry_cuda_cuda_flatgeobuf_desc*, cugeo_geometry_cuda_geometry**,
    cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
/* cugeo_geometry_cuda_cuda_decimal_column_desc.flags. OFFSETS_INT64 as for WKT.
 * ADMIT_REJECTED turns a column with rejected rows into a success: every
 * rejected row still receives its status (and 0.0 when values is present),
 * and the report counts them. Without it the call fails on any rejected row. */
typedef uint32_t cugeo_geometry_cuda_decimal_flags;
enum { CUGEO_GEOMETRY_CUDA_DECIMAL_OFFSETS_INT64 = 1u << 0, CUGEO_GEOMETRY_CUDA_DECIMAL_ADMIT_REJECTED = 1u << 1 };
/* Per-row decimal parse status, one byte per row. */
typedef uint8_t cugeo_geometry_cuda_decimal_row_status;
enum {
    CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_NULL = 0,             /* input row is NULL */
    CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_VALID = 1,            /* a finite binary64 value */
    CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_FIRST_FAILURE = 16,
    CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_INVALID_NUMBER = 16,  /* empty, outside the decimal grammar, or
                                               its exact conversion did not settle */
    CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_NONFINITE = 17,       /* the value rounds to +-infinity */
    CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_BAD_OFFSETS = 18      /* row offsets leave [0, chars_bytes] */
};
/* Host summary (cugeo_geometry_cuda_cuda_decimal_column_desc.report), cleared on entry.
 * row_statuses_final is 1 when every row status is final: on success and on
 * a row rejection. failed_rows counts rows at or above FIRST_FAILURE, and
 * first_failure_row/status name the lowest (first_failure_row is 0 when
 * none). */
typedef struct {
    uint32_t struct_size;
    uint32_t row_statuses_final, first_failure_status;
    uint64_t failed_rows, first_failure_row;
    uint64_t reserved[2];
} cugeo_geometry_cuda_cuda_decimal_parse_report;

/* Exactly rounded decimal text to IEEE-754 binary64, with the WKT parser's
 * rules: each present row of a device-resident Arrow/libcudf strings column, after trimming leading and trailing ASCII
 * whitespace (space, \t, \n, \v, \f, \r, as PostgreSQL's float8 input
 * does), must match [+-]? ( D+ ( '.' D* )? | '.' D+ ) ( [eE] [+-]? D+ )? and
 * is rounded to nearest, ties to even, bit-identical to a conforming strtod.
 * NaN/Infinity spellings, hexadecimal floats and digit separators are
 * INVALID_NUMBER; a value that rounds to +-infinity is NONFINITE; a value
 * below the smallest subnormal rounds to a signed zero, as in strtod.
 *
 * values, when present, is a device allocation of exactly rows doubles
 * (values_bytes = rows*8, 8-byte aligned) that receives each VALID row's
 * value and 0.0 for NULL and rejected rows; it may be null (validation
 * only) with values_bytes 0. row_status, when present, receives rows status
 * bytes. Outputs must not overlap the chars, offsets or validity spans
 * (CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR). Validity is
 * CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID or CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP with
 * a bit offset. Without CUGEO_GEOMETRY_CUDA_DECIMAL_ADMIT_REJECTED a rejected present row
 * fails the call with CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, whose diagnostic names the lowest
 * rejected row ("invalid decimal row N: <reason>"); BAD_OFFSETS always fails.
 * The SDK waits for producer_stream; every output is complete when this
 * blocking call returns, and inputs must stay immutable and live until then.
 * Rows are below 2^56. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_decimal_flags flags;
    cugeo_geometry_cuda_column_validity_encoding validity_encoding;
    uint64_t rows, chars_bytes;
    const uint8_t* chars;
    const void* offsets;
    uint64_t offsets_bytes;
    const uint8_t* validity;
    uint64_t validity_bytes, validity_bit_offset;
    double* values;
    uint64_t values_bytes;
    cugeo_geometry_cuda_decimal_row_status* row_status;
    uint64_t row_status_bytes;
    cugeo_geometry_cuda_cuda_decimal_parse_report* report;
    CUcontext cuda_context;
    CUstream producer_stream;
    int32_t device_ordinal;
    uint32_t reserved0;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_decimal_column_desc;

CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_decimal_parse_binary64_device(
    cugeo_geometry_cuda_context*, const cugeo_geometry_cuda_cuda_decimal_column_desc*, cugeo_geometry_cuda_stats*,
    cugeo_geometry_cuda_diagnostic*);

/* CSV record structure (cugeo_geometry_cuda_cuda_csv_structure_report.status). */
typedef uint32_t cugeo_geometry_cuda_csv_structure_status;
enum {
    CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_OK = 0,
    /* a non-blank record's field count differs from the first non-blank
       record's (the header's) */
    CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_FIELD_COUNT = 1,
    /* the input ends inside a quoted field */
    CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_UNTERMINATED_QUOTE = 2,
    /* a closing quote is followed by a byte other than the delimiter, a line
       end or a second (doubling) quote; or a doubled quote starts right after
       a line feed inside a quoted field, where libcudf's row and field
       splitters disagree */
    CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_MALFORMED_QUOTE = 3,
    /* a record starts with a carriage return that is not a CRLF line end
       (libcudf's skip_blank_lines would drop the whole record) */
    CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_CARRIAGE_RETURN = 4
};
/* Host summary (cugeo_geometry_cuda_cuda_csv_structure_desc.report, required), cleared on
 * entry. records counts non-blank records (the header included) and fields
 * is the header's field count. On a failure, status names the failure at the
 * lowest byte offset first_bad_byte (a record's first byte for FIELD_COUNT
 * and CARRIAGE_RETURN, the offending quote or byte for MALFORMED_QUOTE, the
 * unterminated field's opening quote for UNTERMINATED_QUOTE);
 * first_bad_record is the index, among non-blank records (the header is 0),
 * of the record holding it, and first_bad_fields that record's field count
 * (FIELD_COUNT only, else 0). bad_records counts every FIELD_COUNT record. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_csv_structure_status status;
    uint32_t reserved0;
    uint64_t records, fields, bad_records;
    uint64_t first_bad_record, first_bad_fields, first_bad_byte;
    uint64_t reserved[2];
} cugeo_geometry_cuda_cuda_csv_structure_report;

/* Record structure of device-resident CSV bytes, under libcudf's CSV rules
 * (quotechar and doublequote on, no escape or comment character,
 * skip_blank_lines on): a quote opens a quoted field only as the field's
 * first byte and is literal data elsewhere; inside a quoted field a doubled
 * quote is a literal quote; a line feed outside a quoted field ends a record
 * (a CRLF's carriage return is data of the record it ends and is outside
 * every field count); the last record needs no line end; a record whose
 * first byte is a line feed or a carriage return is blank. A record's field
 * count is one plus its delimiters outside quoted fields. delimiter and
 * quote are distinct bytes, neither a line feed nor a carriage return.
 *
 * The call succeeds when the structure was determined; the
 * verdict is report->status. The SDK waits for producer_stream; the input
 * must stay immutable and live until this blocking call returns. flags,
 * reserved fields and reserved words are zero. */
typedef struct {
    uint32_t struct_size;
    uint32_t flags;
    uint8_t delimiter, quote;
    uint16_t reserved0;
    const uint8_t* chars;
    uint64_t chars_bytes;
    cugeo_geometry_cuda_cuda_csv_structure_report* report;
    CUcontext cuda_context;
    CUstream producer_stream;
    int32_t device_ordinal;
    uint32_t reserved1;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_csv_structure_desc;

CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_csv_structure_device(
    cugeo_geometry_cuda_context*, const cugeo_geometry_cuda_cuda_csv_structure_desc*, cugeo_geometry_cuda_stats*,
    cugeo_geometry_cuda_diagnostic*);

/* cugeo_geometry_cuda_cuda_geojson_column_desc.flags. OFFSETS_INT64: offsets are rows+1
 * signed int64 byte offsets (8-byte aligned); otherwise int32 (4-byte
 * aligned). ROW_SPANS: offsets holds rows {begin, end} pairs of uint64_t byte
 * positions into chars (16 * rows bytes, 8-byte aligned; any order, overlap
 * allowed; no validity bitmap), as cugeo_geometry_cuda_geojson_frame_device writes each
 * Feature's "geometry" value. INVALID_AS_NULL admits a column with rejected
 * rows by emitting each rejected row as NULL; its row_status still names the
 * rejection. */
typedef uint32_t cugeo_geometry_cuda_geojson_flags;
enum { CUGEO_GEOMETRY_CUDA_GEOJSON_OFFSETS_INT64 = 1u << 0, CUGEO_GEOMETRY_CUDA_GEOJSON_INVALID_AS_NULL = 1u << 1,
       CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_SPANS = 1u << 2 };
/* Per-row GeoJSON decode status, one byte per row. Values below 16 are
 * admitted rows; 16 and above are rejections, numbered as the WKT statuses
 * where the meaning is shared. Precedence: JSON syntax (MALFORMED) and
 * NESTING, then DUPLICATE_MEMBER, then TYPE, then GEOMETRY_COLLECTION, then
 * a missing or non-array "coordinates" (MALFORMED), then UNSUPPORTED_FAMILY,
 * then the first structural defect of "coordinates" in reading order, then
 * CRS, then the first UNCLOSED_RING/NONFINITE/INVALID_NUMBER conversion
 * defect. */
typedef uint8_t cugeo_geometry_cuda_geojson_row_status;
enum {
    CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_NULL = 0,             /* NULL input row, or the JSON literal null */
    CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_VALID = 1,            /* nonempty geometry */
    CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_EMPTY = 2,            /* "coordinates": [], or a Multi of
                                               empty members only */
    CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_MALFORMED = 16,       /* not one RFC 8259 JSON object (or null)
                                               with nothing after it; "coordinates"
                                               missing, not an array, or not nested
                                               arrays of positions for the family */
    CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_INVALID_NUMBER = 17,  /* ordinate outside the JSON number
                                               grammar, or its exact conversion did
                                               not settle */
    CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_DIMENSION = 18,       /* a position with fewer than 2 or more
                                               than 3 numbers, or positions of one
                                               geometry with different counts */
    CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_CARDINALITY = 19,     /* LineString member < 2 positions,
                                               Polygon ring < 4 (an empty ring too) */
    CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_UNCLOSED_RING = 20,   /* ring's first and last XY differ bitwise */
    CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_NONFINITE = 21,       /* an ordinate rounds to +-infinity */
    CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_CRS = 22,             /* a legacy "crs" member other than null
                                               or OGC CRS84 */
    CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_GEOMETRY_COLLECTION = 23, /* unsupported family */
    CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_BAD_OFFSETS = 25,     /* row offsets/span leave [0, chars_bytes] */
    CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_UNSUPPORTED_FAMILY = 26, /* a family the requested kind does
                                               not admit */
    CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_TYPE = 27,            /* "type" missing, not a string, or not
                                               an RFC 7946 geometry type (exact,
                                               case-sensitive, after unescaping) */
    CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_NESTING = 28,         /* containers nest deeper than 128
                                               levels inside the row's value */
    CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_DUPLICATE_MEMBER = 29 /* "type", "coordinates" or "crs" twice */
};

/* Device-resident column of RFC 7946 GeoJSON Geometry objects, one per row:
 * an Arrow/libcudf strings column (rows+1 offsets and an optional validity
 * bitmap) or, with CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_SPANS, byte spans into one buffer (a
 * whole document framed by cugeo_geometry_cuda_geojson_frame_device). Each present row is
 * the JSON literal null (a NULL row) or one Geometry object, with optional
 * JSON whitespace around it. The object is validated as RFC 8259 JSON (string
 * escapes and UTF-8 included); members other than "type", "coordinates" and
 * "crs" ("bbox", "geometries" of a non-collection, foreign members) are
 * ignored. "type" is one of the six RFC 7946 geometry types, compared
 * exactly; GeometryCollection is a typed rejection. "coordinates" nests
 * arrays by family (Point: a position; LineString, MultiPoint: positions;
 * Polygon, MultiLineString: arrays of positions; MultiPolygon: arrays of
 * those), and an empty "coordinates" array is an EMPTY row. An empty member
 * (a MultiPoint position, MultiLineString line or MultiPolygon polygon) is
 * an EMPTY member, a part with no sequence in member order, unless every
 * member is empty: then the row is EMPTY with no part, as the pinned oracle's
 * ST_GeomFromGeoJSON reads it. An empty ring is CARDINALITY and any other
 * empty position DIMENSION. A position has 2 (XY) or 3 (XYZ) JSON numbers;
 * an EMPTY member has none, and every position of a row has the same count
 * and the dimension is detected per row, never truncated or padded. Numbers
 * are exactly rounded to binary64 (bit-identical to strtod; -0 is kept) and
 * must be finite. Ring closure and cardinality are as for WKT (first and
 * last XY bitwise equal, at least four positions; line strings at least
 * two). Coordinates are never modified (no antimeridian or winding
 * normalization).
 *
 * RFC 7946 coordinates are OGC CRS84 (WGS 84 longitude/latitude), SRID
 * 4326, whether or not a "crs" member is present: identity.srid must be 4326
 * (any other binding fails the call with CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, before any row
 * is read), and the reader does not transform. A legacy GeoJSON 2008 "crs"
 * member is accepted only as null or as the named OGC CRS84
 * ("urn:ogc:def:crs:OGC:1.3:CRS84" or "urn:ogc:def:crs:OGC::CRS84"), which
 * changes nothing, and is otherwise the typed rejection CRS.
 *
 * kind, the layout (including MultiPoint/MultiLineString and the operations
 * that execute them), CUGEO_GEOMETRY_CUDA_ANY family discovery, axes_mask, INVALID_AS_NULL,
 * row_status completeness and failure statuses follow
 * cugeo_geometry_cuda_geometry_decode_wkt_device exactly: without INVALID_AS_NULL a
 * rejected row fails the call naming the lowest rejected row, with
 * CUGEO_GEOMETRY_CUDA_UNSUPPORTED for GeometryCollection and unsupported
 * families, CUGEO_GEOMETRY_CUDA_CRS_MISMATCH for CRS and CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR otherwise;
 * BAD_OFFSETS always fails. The SDK waits for producer_stream; inputs must
 * remain immutable and live until this blocking call returns. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_geometry_kind kind;
    cugeo_geometry_cuda_geojson_flags flags;
    cugeo_geometry_cuda_column_validity_encoding validity_encoding;
    uint32_t reserved0;
    uint64_t rows, chars_bytes;
    const uint8_t* chars;
    const void* offsets;
    uint64_t offsets_bytes;
    const uint8_t* validity;
    uint64_t validity_bytes, validity_bit_offset;
    cugeo_geometry_cuda_geojson_row_status* row_status;
    uint64_t row_status_bytes;
    cugeo_geometry_cuda_geometry_identity identity;
    CUcontext cuda_context;
    CUstream producer_stream;
    int32_t device_ordinal;
    uint32_t reserved1;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_geojson_column_desc;

CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_decode_geojson_device(
    cugeo_geometry_cuda_context*, const cugeo_geometry_cuda_cuda_geojson_column_desc*, cugeo_geometry_cuda_geometry**,
    cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);

/* cugeo_geometry_cuda_cuda_geojson_frame_desc.mode: an RFC 7946 FeatureCollection text, or
 * a sequence of Feature texts (RFC 8142 GeoJSON text sequences and
 * newline-delimited GeoJSON). */
typedef uint32_t cugeo_geometry_cuda_geojson_frame_mode;
enum { CUGEO_GEOMETRY_CUDA_GEOJSON_FEATURE_COLLECTION = 1, CUGEO_GEOMETRY_CUDA_GEOJSON_SEQUENCE = 2 };
/* cugeo_geometry_cuda_geojson_frame_report.status: the first defect of the document in
 * byte order (a missing member is reported at the end of its object). */
typedef uint32_t cugeo_geometry_cuda_geojson_document_status;
enum {
    CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_OK = 0,
    CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_MALFORMED = 1,        /* not RFC 8259 JSON, text after the
                                                    root, or (sequence) records not
                                                    separated by LF or RS */
    CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_NESTING = 2,          /* containers nest deeper than 128
                                                    levels (inside a Feature, or from
                                                    the root) */
    CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_NOT_FEATURE_COLLECTION = 3, /* the root is not an object
                                                    whose "type" is "FeatureCollection" */
    CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_FEATURES = 4,         /* "features" missing or not an array */
    CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_NOT_FEATURE = 5,      /* a "features" element or sequence
                                                    record is not an object whose
                                                    "type" is "Feature" */
    CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_FEATURE_MEMBER = 6,   /* a Feature without "geometry", or
                                                    whose "geometry" is not an object or
                                                    null, "properties" not an object or
                                                    null, or "id" not a string or number */
    CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_DUPLICATE_MEMBER = 7, /* "type", "features" or "crs" twice
                                                    in the root; "type", "geometry",
                                                    "properties", "id" or "crs" twice in
                                                    a Feature; a name twice among the
                                                    top-level members of "properties"
                                                    (compared after unescaping) */
    CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_CRS = 8               /* a root or Feature "crs" other than
                                                    null or OGC CRS84 */
};
/* cugeo_geometry_cuda_geojson_frame_report.flags */
typedef uint32_t cugeo_geometry_cuda_geojson_document_flags;
enum { CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_BOM = 1u << 0,   /* a UTF-8 byte order mark was skipped */
       CUGEO_GEOMETRY_CUDA_GEOJSON_DOCUMENT_CRS84 = 1u << 1  /* a root or Feature "crs" names OGC
                                                  CRS84 (informational: RFC 7946
                                                  GeoJSON is CRS84 either way) */
};

/* Frames a device-resident GeoJSON document into per-Feature byte spans. The whole
 * document is validated: the root object (FEATURE_COLLECTION) or the record
 * separators (SEQUENCE: only JSON whitespace and RS, 0x1E, with an LF or RS
 * between records), every Feature, and the separators between Features. A
 * UTF-8 byte order mark is accepted at offset 0 only. Unknown (foreign)
 * members and "bbox" are validated as JSON and ignored. Members are matched
 * after unescaping; "type" values are compared exactly.
 *
 * For each Feature k (document order) the SDK writes, into every non-null
 * span array, entry {begin, end} (uint64_t byte positions into chars) at
 * [2k, 2k+1]: feature_spans the Feature object; geometry_spans its "geometry"
 * value (an object or null; pass these spans to
 * cugeo_geometry_cuda_geometry_decode_geojson_device with CUGEO_GEOMETRY_CUDA_GEOJSON_ROW_SPANS);
 * properties_spans its "properties" value (an object or null) and id_spans
 * its "id" value (a string or number token). An absent "properties" or "id"
 * is the empty span {end, end} of its Feature. Values are not unescaped or
 * converted.
 *
 * capacity counts span entries (pairs). A size query passes capacity 0 and
 * no span arrays: it counts the Feature candidates (report.features) after
 * validating the document up to "features", and validates nothing else. A
 * framing call needs capacity >= the count, else it fails with CUGEO_GEOMETRY_CUDA_CAPACITY
 * and reports the count (the arrays are then unspecified); a document whose
 * count is 0 is framed (and so validated) with capacity 1. On a defect the
 * call fails (CUGEO_GEOMETRY_CUDA_CRS_MISMATCH for DOCUMENT_CRS, else CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR)
 * and the report names the status, the byte offset and, for a defect inside
 * a Feature or the separator after it, the Feature index (else UINT64_MAX).
 * Property names within one "properties" object must be unique after
 * unescaping (DUPLICATE_MEMBER at the repeated key); comparison is exact after
 * unescaping.
 * Framing uses about chars_bytes plus 256 MiB of device scratch (plus about
 * 32 bytes per property member). The call is blocking; chars must stay
 * immutable until it returns, and the SDK waits for producer_stream first. flags and reserved
 * words must be zero. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_geojson_frame_mode mode;
    uint32_t flags;
    uint64_t chars_bytes;
    const uint8_t* chars;
    uint64_t capacity;
    uint64_t* feature_spans;
    uint64_t* geometry_spans;
    uint64_t* properties_spans;
    uint64_t* id_spans;
    CUcontext cuda_context;
    CUstream producer_stream;
    int32_t device_ordinal;
    uint32_t reserved0;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_geojson_frame_desc;
/* Host summary of one framing call. Initialize with CUGEO_GEOMETRY_CUDA_STRUCT_INIT; the
 * SDK clears it on entry. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_geojson_document_status status;
    cugeo_geometry_cuda_geojson_document_flags flags;
    uint64_t features;
    uint64_t error_offset;
    uint64_t error_feature;
    uint64_t reserved[2];
} cugeo_geometry_cuda_geojson_frame_report;

CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geojson_frame_device(
    cugeo_geometry_cuda_context*, const cugeo_geometry_cuda_cuda_geojson_frame_desc*, cugeo_geometry_cuda_geojson_frame_report*,
    cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
#ifdef __cplusplus
}
#endif
#endif
