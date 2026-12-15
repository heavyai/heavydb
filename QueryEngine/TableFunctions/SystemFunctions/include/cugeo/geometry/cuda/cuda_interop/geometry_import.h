// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_GEOMETRY_CUDA_CUDA_INTEROP_GEOMETRY_IMPORT_H
#define CUGEO_GEOMETRY_CUDA_CUDA_INTEROP_GEOMETRY_IMPORT_H
/* Part of the CUDA interoperability ABI; include cugeo/geometry/cuda/cuda_interop.h.
 * Owns: GeoArrow import and the WKT/EWKT and ESRI Shapefile geometry decoders.
 * Does not own: WKB decode (cuda_interop/wkb.h), FlatGeobuf/GeoJSON/CSV/decimal decode
 * (cuda_interop/file_decode.h) or export (cuda_interop/geometry_export.h). */
#include "cugeo/geometry/cuda/cuda_interop/common.h"
#ifdef __cplusplus
extern "C" {
#endif
/* GeoArrow import through the Arrow C Data and C Device interfaces. schema is
 * one GeoArrow field: its metadata must carry ARROW:extension:name and may
 * carry ARROW:extension:metadata. array is the matching ArrowDeviceArray.
 *
 * Accepted extension types and storage:
 *   geoarrow.point            coordinates
 *   geoarrow.linestring       list<coordinates>
 *   geoarrow.polygon          list<list<coordinates>>
 *   geoarrow.multipoint       list<coordinates>
 *   geoarrow.multilinestring  list<list<coordinates>>
 *   geoarrow.multipolygon     list<list<list<coordinates>>>
 *   geoarrow.wkb              binary ("z") or large_binary ("Z")
 * Every list level may independently be list ("+l", Int32 offsets) or
 * large_list ("+L", Int64 offsets). coordinates is either a struct of float64
 * children named x,y / x,y,z / x,y,m / x,y,z,m ("separated"), or a
 * fixed_size_list<float64> of width 2/3/4 whose child is named xy, xyz, xym
 * or xyzm ("interleaved"; width 2 and 4 also accept any child name). Every
 * array may be sliced (offset != 0) as the Arrow C Data interface defines.
 * The offsets of every list element the rows reach, a NULL row's included,
 * must be nonnegative, nondecreasing and within their child; a native-family
 * row that breaks this fails with CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR. Only the top-level
 * array may contain nulls: a nested array whose validity bitmap is present
 * must report null_count 0. List views, binary views,
 * dictionaries, geoarrow.wkt/box/geometry and other extensions are rejected.
 * ARROW:extension:metadata, when present and nonempty, must be one JSON
 * object whose only keys are crs, crs_type and edges; edges other than
 * "planar" fail with CUGEO_GEOMETRY_CUDA_UNSUPPORTED. The CRS is not interpreted:
 * identity.srid is the caller's binding of it.
 *
 * kind requests the layout. CUGEO_GEOMETRY_CUDA_POINT admits geoarrow.point; CUGEO_GEOMETRY_CUDA_REGION
 * admits the other five native families; CUGEO_GEOMETRY_CUDA_ANY admits every native family
 * and lays geoarrow.point out as CUGEO_GEOMETRY_CUDA_POINT and the others as CUGEO_GEOMETRY_CUDA_REGION.
 * geoarrow.wkb is decoded by cugeo_geometry_cuda_geometry_decode_wkb_device semantics with
 * the same kind (including its CUGEO_GEOMETRY_CUDA_ANY family discovery). A family outside
 * the requested kind fails with CUGEO_GEOMETRY_CUDA_UNSUPPORTED.
 *
 * Native families retain their Z and M ordinates: each vertex occupies four
 * binary64 slots x, y, z, m; absent ordinates are +0 and every row reports the
 * column's dimension. A NULL row is NULL. A Point whose ordinates are all NaN
 * is EMPTY; a Point with NaN XY and another ordinate that is not NaN fails;
 * any other Point XY, NaN and infinities included, is NONEMPTY. LineString and
 * MultiLineString members need at least two coordinates or none, and Polygon
 * rings at least four with XY closure; region XY must be finite. Each member
 * of a Multi row is one part, in member order, as ST_AsEWKB writes
 * them (ST_NumGeometries counts them for a NONEMPTY row and is 0 for an EMPTY
 * one): MultiPoint rows lay out one part per member Point, each
 * a one-coordinate sequence; MultiLineString rows one part per member, each
 * one open coordinate sequence; MultiPolygon rows one part per member, its
 * rings in order. An EMPTY member is a ringless part (cugeo_geometry_cuda_geometry_desc;
 * cugeo_geometry_cuda_geometry_info.empty_parts counts them): a MultiLineString member with
 * no coordinates, a MultiPolygon member with no rings, and a MultiPoint member
 * whose ordinates are all NaN; a MultiPoint member with NaN XY and another
 * ordinate that is not NaN fails, as does any other NaN or infinite member
 * XY. A row that is not NULL is NONEMPTY exactly when it holds a vertex, so a
 * row with no coordinates (for Polygon/MultiPolygon, no rings), or whose
 * members are all EMPTY, is EMPTY. A GeoArrow export of the geometry
 * (cuda_interop/geometry_export.h) writes the same members, and its import
 * gives the same layout. MultiPoint/MultiLineString geometry is reported by
 * cugeo_geometry_cuda_geometry_get_info and executes only in the per-row measures and
 * derivations, exact pair distances and fixed-k nearest queries; no index
 * holds it and every other operation refuses it.
 *
 * array->device_type must be ARROW_DEVICE_CUDA and device_id this context's
 * device ordinal. Native float64 coordinate buffers may start at any byte
 * alignment; list offsets and ordered-import failure words retain their
 * element alignment. Every buffer must lie in a mapped, non-managed allocation of
 * this context. A non-null sync_event points to a CUevent (cudaEvent_t),
 * recorded after every write to the buffers, that the SDK stream waits on
 * before reading. A null sync_event declares every write to the buffers
 * complete on the device before the call: the SDK then reads on its own
 * non-blocking stream with no wait; prior writes must satisfy the
 * producer-stream rule in cuda_interop/common.h. Without
 * stream the call is blocking and copies into provider-owned storage: schema,
 * array and their buffers are borrowed only until it returns, must stay
 * immutable meanwhile, and are never released by the SDK. flags and reserved
 * words must be zero. identity takes any assurance tag
 * (cugeo_geometry_cuda_geometry_identity).
 *
 * With stream the import is stream-ordered (cuda_interop/common.h) and
 * failure names its device failure word; failure must be null otherwise.
 * It admits native families and geoarrow.wkb. For WKB, wkb_payload_bytes
 * is the accessible payload capacity (the last offset remains device data);
 * it must be zero for other imports. WKB is copied to owned storage, retains
 * complete records and publishes pending WKB storage. Invalid rows reach
 * failure before extraction or export reads them. The SDK waits for sync_event, when
 * set, and for the work
 * enqueued on stream before the call. schema and the ArrowDeviceArray and
 * ArrowArray structures are copied before the call returns and may be
 * released then; sync_event is waited on before it returns and may be
 * destroyed then. The buffers stay borrowed until stream reaches the work
 * enqueued after the call. Row failures, a nested null and the extent
 * checks the blocking call makes on the host are written to the failure
 * word. The output is sized by the array's child lengths instead of the
 * counts the rows reach: the offsets rule above keeps every row's members,
 * rings and coordinates within them, and an input that breaks it is written
 * as EMPTY and NULL rows, within them too. The returned
 * geometry is pending: it holds no host count of the rows' parts, rings or
 * vertices, so cugeo_geometry_cuda_geometry_export_arrow_device
 * with a stream (which reads the rows only when the failure word is 0) and
 * cugeo_geometry_cuda_geometry_retain and cugeo_geometry_cuda_geometry_release are the only calls that
 * accept it, as does cugeo_geometry_cuda_geometry_collection_extract_device. Every other
 * call fails with CUGEO_GEOMETRY_CUDA_UNSUPPORTED. A stream-ordered
 * export holds a reference to it until the export's array is released, and
 * its last release frees its storage in stream order after the import's
 * device work (cuda_interop/common.h). */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_geometry_kind kind;
    uint32_t flags;
    const struct ArrowSchema* schema;
    const struct ArrowDeviceArray* array;
    cugeo_geometry_cuda_geometry_identity identity;
    CUstream stream;
    uint64_t* failure;
    uint64_t wkb_payload_bytes;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_geoarrow_desc;

CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_import_arrow_device(
    cugeo_geometry_cuda_context*, const cugeo_geometry_cuda_cuda_geoarrow_desc*, cugeo_geometry_cuda_geometry**,
    cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);

/* cugeo_geometry_cuda_cuda_wkt_column_desc.flags. OFFSETS_INT64: offsets are rows+1 signed
 * int64 byte offsets (Arrow LargeUtf8 / libcudf large strings) and must be
 * 8-byte aligned; otherwise int32 and 4-byte aligned. INVALID_AS_NULL admits a
 * column with rejected rows by emitting each rejected row as NULL; its
 * row_status still names the rejection. ADMIT_REJECTED admits only the rows
 * rejected as malformed text; it excludes INVALID_AS_NULL. */
typedef uint32_t cugeo_geometry_cuda_wkt_flags;
enum {
    CUGEO_GEOMETRY_CUDA_WKT_OFFSETS_INT64 = 1u << 0,
    CUGEO_GEOMETRY_CUDA_WKT_INVALID_AS_NULL = 1u << 1,
    CUGEO_GEOMETRY_CUDA_WKT_ADMIT_REJECTED = 1u << 2,
    /* Consume a valid EWKT SRID prefix but label every present row with
     * identity.srid, including zero. Coordinates and dimensions are unchanged. */
    CUGEO_GEOMETRY_CUDA_WKT_EXPLICIT_SRID = 1u << 3
};
/* Per-row WKT decode status, one byte per row. Values below 16 are admitted
 * rows; 16 and above are rejections. Precedence follows the WKB decoder: a
 * malformed prefix or keyword, then GEOMETRY_COLLECTION, then
 * UNSUPPORTED_FAMILY (decided from the keyword), then the first structural
 * defect of the body in reading order, then SRID_MISMATCH, then the first
 * UNCLOSED_RING/NONFINITE/INVALID_NUMBER conversion defect. */
typedef uint8_t cugeo_geometry_cuda_wkt_row_status;
enum {
    CUGEO_GEOMETRY_CUDA_WKT_ROW_NULL = 0,             /* input row is NULL */
    CUGEO_GEOMETRY_CUDA_WKT_ROW_VALID = 1,            /* nonempty geometry */
    CUGEO_GEOMETRY_CUDA_WKT_ROW_EMPTY = 2,            /* an EMPTY geometry: EMPTY, or a Multi
                                           body of EMPTY members only */
    CUGEO_GEOMETRY_CUDA_WKT_ROW_MALFORMED = 16,       /* unknown keyword, misplaced delimiter,
                                           unbalanced parentheses, trailing text */
    CUGEO_GEOMETRY_CUDA_WKT_ROW_INVALID_NUMBER = 17,  /* ordinate outside the decimal grammar,
                                           or its exact conversion did not settle */
    CUGEO_GEOMETRY_CUDA_WKT_ROW_DIMENSION = 18,       /* ordinates per coordinate differ from the
                                           declared (Z/M/ZM) or first coordinate's,
                                           or an undeclared row mixes an EMPTY
                                           member with a coordinate other than XY */
    CUGEO_GEOMETRY_CUDA_WKT_ROW_CARDINALITY = 19,     /* Point != 1 coordinate, LineString < 2,
                                           ring < 4, wrapped MultiPoint member != 1 */
    CUGEO_GEOMETRY_CUDA_WKT_ROW_UNCLOSED_RING = 20,   /* ring's first and last XY differ bitwise
                                           (Z and M are not compared) */
    CUGEO_GEOMETRY_CUDA_WKT_ROW_NONFINITE = 21,       /* an ordinate rounds to +-infinity */
    CUGEO_GEOMETRY_CUDA_WKT_ROW_SRID_MISMATCH = 22,   /* EWKT SRID differs from identity.srid */
    CUGEO_GEOMETRY_CUDA_WKT_ROW_GEOMETRY_COLLECTION = 23, /* unsupported family */
    CUGEO_GEOMETRY_CUDA_WKT_ROW_BAD_OFFSETS = 25,     /* row offsets leave [0, chars_bytes] */
    CUGEO_GEOMETRY_CUDA_WKT_ROW_UNSUPPORTED_FAMILY = 26 /* a row whose family the requested kind
                                           does not admit */
};

/* Device-resident Arrow/libcudf strings column of WKT/EWKT text, one geometry
 * per row. Rows are NULL (validity bit clear) or WKT: optional whitespace, an
 * optional EWKT "SRID=<digits>;" prefix (bound or overridden by flags), a
 * case-insensitive family keyword, an optional Z/M/ZM dimension (attached or
 * separated by whitespace), then EMPTY or a parenthesized body. Without a
 * dimension keyword the first coordinate's ordinate count (2, 3 or 4) selects
 * XY, XYZ or XYZM. Every coordinate of a row has the same ordinate count, and
 * ordinates are exactly rounded to binary64 (round-to-nearest-even, identical
 * to strtod) and must be finite. A member of a Multi body may be EMPTY, and
 * each MultiPoint member is EMPTY, bare "x y" or wrapped "(x y)". Without a
 * dimension keyword, an EMPTY member of any Multi body is XY, so every
 * coordinate in that row must be XY. Polygon rings
 * have at least four coordinates and their first and last XY are bitwise
 * equal (0 and -0 differ; Z and M are not compared);
 * line strings have at least two coordinates. The WKB closure contract is
 * cugeo_geometry_cuda_cuda_wkb_column_desc (cuda_interop/wkb.h).
 * GEOMETRYCOLLECTION is a typed rejection.
 *
 * kind selects the layout and admits families exactly as for WKB. CUGEO_GEOMETRY_CUDA_POINT
 * admits Point rows; CUGEO_GEOMETRY_CUDA_REGION admits LineString, Polygon, MultiPoint,
 * MultiLineString and MultiPolygon rows; any other valid row of a known family
 * is UNSUPPORTED_FAMILY. The region layout is the WKB decoder's: MultiPoint
 * rows lay out one part per member Point, each a one-coordinate sequence, and
 * MultiLineString rows one part per member, each one open coordinate
 * sequence. An EMPTY member is a part with no sequence, in member order
 * (cugeo_geometry_cuda_geometry_desc), as the WKB decoder lays it out, and a row is NONEMPTY
 * exactly when it holds a coordinate: MULTIPOINT(EMPTY, EMPTY) is an EMPTY
 * row of two parts. As for WKB, MultiPoint/MultiLineString geometry is
 * reported by cugeo_geometry_cuda_geometry_get_info and executes only where WKB's does. An
 * EWKT SRID follows the WKB policy: a row without one inherits identity.srid.
 * Without EXPLICIT_SRID a differing prefix is SRID_MISMATCH; with it, every
 * present row takes identity.srid without transforming coordinates. CUGEO_GEOMETRY_CUDA_ANY admits
 * both sets and gives CUGEO_GEOMETRY_CUDA_POINT when only Point rows (or no admitted present
 * row) are present and CUGEO_GEOMETRY_CUDA_REGION otherwise; a column mixing admitted Point
 * and region rows is laid out as regions, as for WKB decode (each Point row
 * one part of one single-vertex sequence with family 1; pass CUGEO_GEOMETRY_CUDA_POINT or
 * CUGEO_GEOMETRY_CUDA_REGION to reject one side per row instead). Z and M are
 * retained in the four-slot [x, y, z, m] records (unused slots hold 0.0) and
 * reported through dimensions and axes_mask (the union of every row's
 * dimension; NULL and rejected rows are XY). As for WKB, NULL rows (and rows
 * INVALID_AS_NULL emits as NULL) contribute no family to family_mask, and in
 * the region layout hold its lowest family; with no present row the geometry
 * reports its kind's default family.
 *
 * Without CUGEO_GEOMETRY_CUDA_WKT_INVALID_AS_NULL any rejected present row fails the call,
 * naming the lowest rejected row: CUGEO_GEOMETRY_CUDA_UNSUPPORTED for GeometryCollection
 * and unsupported families, CUGEO_GEOMETRY_CUDA_CRS_MISMATCH for an SRID
 * mismatch and CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR otherwise. BAD_OFFSETS always fails the
 * call.
 *
 * With CUGEO_GEOMETRY_CUDA_WKT_ADMIT_REJECTED, a row rejected as malformed text (a
 * rejection that is CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR above, BAD_OFFSETS aside) is emitted
 * as NULL: the geometry and its info are those of the same column with those
 * rows' validity cleared, so such a row contributes no family and an XY
 * dimension. A GeometryCollection, an unsupported family or an SRID mismatch
 * still fails the call, with the status and diagnostic the column with the
 * malformed rows' validity cleared fails with. A call that admits rows
 * succeeds, and its diagnostic, when supplied, keeps status CUGEO_GEOMETRY_CUDA_SUCCESS and
 * holds the message the call without the flag fails with. row_status, when non-null,
 * receives rows status bytes and is complete
 * when the call returns CUGEO_GEOMETRY_CUDA_SUCCESS or fails on a row rejection. Validity is
 * CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID (validity null) or
 * CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP with a bit offset. Rows are below the
 * region prefix-scan domain (INT32_MAX*32). The SDK waits for producer_stream;
 * inputs must remain immutable and live until this blocking call returns. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_geometry_kind kind;
    cugeo_geometry_cuda_wkt_flags flags;
    cugeo_geometry_cuda_column_validity_encoding validity_encoding;
    uint32_t reserved0;
    uint64_t rows, chars_bytes;
    const uint8_t* chars;
    const void* offsets;
    uint64_t offsets_bytes;
    const uint8_t* validity;
    uint64_t validity_bytes, validity_bit_offset;
    cugeo_geometry_cuda_wkt_row_status* row_status;
    uint64_t row_status_bytes;
    cugeo_geometry_cuda_geometry_identity identity;
    CUcontext cuda_context;
    CUstream producer_stream;
    int32_t device_ordinal;
    uint32_t reserved1;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_wkt_column_desc;

CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_decode_wkt_device(
    cugeo_geometry_cuda_context*, const cugeo_geometry_cuda_cuda_wkt_column_desc*, cugeo_geometry_cuda_geometry**,
    cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);

/* Per-row outcome of a Shapefile geometry decode (row_status values). A row
 * reports the first failure its record shows; VALID rows decoded. */
typedef uint8_t cugeo_geometry_cuda_shapefile_row_status;
enum {
    CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_VALID = 0,
    CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_RECORD_BOUNDS = 1, /* .shx entry outside the .shp record area */
    CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_RECORD_HEADER = 2, /* record number/length disagrees with .shx */
    CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_SHAPE_TYPE = 3,    /* neither Null nor the file's shape type */
    CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_TRUNCATED = 4,     /* content shorter than its counts require */
    CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_COUNTS = 5,        /* negative or inconsistent part/point counts */
    CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_PART_INDEX = 6,    /* parts[] not 0-based, increasing, in range */
    CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_SHORT = 7,         /* line part < 2 or ring < 4 points */
    CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_UNCLOSED_RING = 8, /* ring first and last XY differ */
    CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_NONFINITE = 9,     /* NaN or infinite X or Y outside a Point shape */
    CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_RING_WORK = 10     /* hole assignment over a work bound below */
};

/* Work bounds of Polygon hole assignment, in ring edges tested (each
 * candidate exterior's bounding-box test counts as one). One hole's search
 * may test at most CUGEO_GEOMETRY_CUDA_SHAPEFILE_HOLE_WORK_LIMIT and all holes of one
 * record together at most CUGEO_GEOMETRY_CUDA_SHAPEFILE_RECORD_WORK_LIMIT; a record over
 * either bound reports CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_RING_WORK and fails the decode
 * with CUGEO_GEOMETRY_CUDA_CAPACITY instead of running unbounded. A hole's search costs
 * about its record's exterior count plus the vertex count of each exterior
 * whose bounding box holds it, up to the first (smallest) one containing it. */
#define CUGEO_GEOMETRY_CUDA_SHAPEFILE_HOLE_WORK_LIMIT ((uint64_t)1 << 30)
#define CUGEO_GEOMETRY_CUDA_SHAPEFILE_RECORD_WORK_LIMIT ((uint64_t)1 << 36)

/* cugeo_geometry_cuda_cuda_shapefile_desc.flags. ADMIT_REJECTED decodes a malformed record
 * as a NULL row (cugeo_geometry_cuda_geometry_decode_shapefile_device). */
typedef uint32_t cugeo_geometry_cuda_shapefile_flags;
enum { CUGEO_GEOMETRY_CUDA_SHAPEFILE_ADMIT_REJECTED = 1u << 0 };

/* ESRI Shapefile geometry decode. shp is the complete .shp file, device
 * resident (shp_bytes, mapped non-managed memory of this context); shx is the
 * complete .shx index in host memory and is parsed on the host. Both headers
 * must carry file code 9994, version 1000, the same shape type and a file
 * length equal to the buffer size.
 *
 * Rows are the .shx records in file order or, when records is non-null, the
 * record_count zero-based uint64 record indices it lists. records is device
 * resident (mapped non-managed memory of this context, ready on
 * producer_stream) and is checked on the device: the indices must be
 * strictly increasing and below the .shx record count, else the decode fails
 * with CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR (row_status then reports offending rows as
 * CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_RECORD_BOUNDS). records == NULL requires
 * record_count == 0. Each row whose .shx entry places the record header and
 * content inside the .shp charges its 8 + content bytes, overlapping records
 * once per row; a total above the record area (shp_bytes - 100) fails the
 * call with CUGEO_GEOMETRY_CUDA_CAPACITY before any multipart record is scanned or region
 * output allocated, and row_status is then unspecified. A selection error is
 * reported before this refusal. Disjoint records always fit.
 * Row i decodes one record:
 *   Null (0)                       NULL row
 *   Point, PointZ, PointM          CUGEO_GEOMETRY_CUDA_POINT layout; any XY, NaN and
 *                                  infinities included, is NONEMPTY
 *   MultiPoint[Z|M]                MultiPoint; zero points is EMPTY
 *   PolyLine[Z|M]                  LineString with one part, MultiLineString
 *                                  with more, decided per row on the device
 *   Polygon[Z|M]                   Polygon or MultiPolygon per row
 * Polygon rings follow ESRI semantics: a clockwise ring (negative shoelace
 * area, y up; zero area counts as clockwise) is an exterior and a
 * counterclockwise ring a hole. Each hole belongs to the smallest-area
 * exterior of its record that contains it, decided on the device by a
 * ring-in-ring test; a hole no exterior contains becomes an exterior itself.
 * The search is bounded (CUGEO_GEOMETRY_CUDA_SHAPEFILE_HOLE_WORK_LIMIT and
 * CUGEO_GEOMETRY_CUDA_SHAPEFILE_RECORD_WORK_LIMIT).
 * A record with one resulting exterior is a Polygon, with several a
 * MultiPolygon whose parts keep the source order of their exteriors, each
 * followed by its holes in source order. Vertex order is preserved. A record
 * with zero parts and zero points is EMPTY.
 *
 * Z shape types retain Z; M is retained when the record carries the optional
 * M section (for Z types and M types alike). ESRI "no data" M values (any
 * value below -1e38) decode as a quiet NaN; other M values are kept exactly. Each
 * vertex occupies four binary64 slots x, y, z, m and
 * every row reports its own dimension. MultiPatch fails with
 * CUGEO_GEOMETRY_CUDA_UNSUPPORTED; other shape type codes with CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR.
 *
 * kind requests the layout as for WKB decode: CUGEO_GEOMETRY_CUDA_POINT admits Point files,
 * CUGEO_GEOMETRY_CUDA_REGION the other families, CUGEO_GEOMETRY_CUDA_ANY lays each out by its type. A
 * file of Null shape type is laid out as CUGEO_GEOMETRY_CUDA_POINT unless CUGEO_GEOMETRY_CUDA_REGION is
 * requested. Records are validated on the device; any invalid row fails the
 * whole decode with CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR naming the lowest failing row (or
 * CUGEO_GEOMETRY_CUDA_CAPACITY when that row exceeds a hole-assignment work bound). When
 * row_status is non-null it receives one CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_* byte per row
 * (row_status_bytes == rows) whether or not the decode succeeds; a failed
 * decode reports the rows of the validation phase that failed.
 * The layout is the WKB decoder's: MultiPoint rows lay out one part per
 * point, each a one-coordinate sequence, and MultiLineString rows one part per
 * line, each one open sequence. A Null record is a NULL row exactly as WKB
 * lays one out (XY; in the region layout the lowest family of the
 * geometry's family_mask), contributes XY to axes_mask and no family to
 * family_mask. MultiPoint/MultiLineString geometry follows
 * the WKB, WKT and GeoArrow rule for the operations that execute it.
 *
 * A Shapefile carries no per-record SRID and the .prj is not read: the
 * geometry takes identity.srid unchanged, as a WKB record without an EWKB SRID
 * does. The SDK neither derives nor verifies a CRS; binding identity.srid is
 * the caller's statement.
 *
 * With CUGEO_GEOMETRY_CUDA_SHAPEFILE_ADMIT_REJECTED, a malformed record (a row status from
 * RECORD_BOUNDS through NONFINITE) decodes as a NULL row, as a Null record
 * there would: the geometry and its info are those of the same records with
 * that row's record read as Null, so it contributes XY and no family.
 * row_status then receives every row's final status, each malformed record
 * its own failure. A record over a hole-assignment work bound, a failed .shx
 * or header check and an invalid record selection still fail the call as
 * above. A call that admits rows succeeds, and its diagnostic, when supplied,
 * keeps status CUGEO_GEOMETRY_CUDA_SUCCESS and holds the message the call without the flag
 * fails with.
 *
 * The call waits for producer_stream, is blocking and copies into
 * provider-owned storage; shp, shx and records are borrowed until it returns.
 * flags is zero or CUGEO_GEOMETRY_CUDA_SHAPEFILE_ADMIT_REJECTED and reserved words must be
 * zero; identity takes any assurance tag (cugeo_geometry_cuda_geometry_identity). */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_geometry_kind kind;
    cugeo_geometry_cuda_shapefile_flags flags;
    const uint8_t* shp;
    uint64_t shp_bytes;
    const uint8_t* shx;
    uint64_t shx_bytes;
    const uint64_t* records;
    uint64_t record_count;
    cugeo_geometry_cuda_shapefile_row_status* row_status;
    uint64_t row_status_bytes;
    cugeo_geometry_cuda_geometry_identity identity;
    CUcontext cuda_context;
    CUstream producer_stream;
    int32_t device_ordinal;
    uint32_t reserved1;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_shapefile_desc;

CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_decode_shapefile_device(
    cugeo_geometry_cuda_context*, const cugeo_geometry_cuda_cuda_shapefile_desc*, cugeo_geometry_cuda_geometry**,
    cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
#ifdef __cplusplus
}
#endif
#endif
