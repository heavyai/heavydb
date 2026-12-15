// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_GEOMETRY_CUDA_CUDA_INTEROP_GEOMETRY_OPERATIONS_H
#define CUGEO_GEOMETRY_CUDA_CUDA_INTEROP_GEOMETRY_OPERATIONS_H
/* Part of the CUDA interoperability ABI; include cugeo/geometry/cuda/cuda_interop.h.
 * Owns: device-resident row selections, gathers, relabels, per-row
 * measures, derivations and overlays, region-pair areas, distance pairs,
 * Point/region pair predicates over device maps and grouped Point hulls.
 * Does not own: geometry storage borrowing/filling or result leases
 * (cuda_interop/leases.h). */
#include "cugeo/geometry/cuda/cuda_interop/common.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Device-resident original row IDs selected by a downstream consumer such as
 * libcudf TopK. The input order and duplicates are significant. The blocking
 * gather waits for producer_stream and borrows the immutable row-ID allocation
 * only for the duration of the call. Empty selections omit the pointer and may
 * use any explicit same-context producer stream. */
typedef struct {
    uint32_t struct_size;
    uint32_t flags, reserved0;
    uint64_t count;
    const uint64_t* rows;
    uint64_t rows_bytes;
    CUcontext cuda_context;
    CUstream producer_stream;
    int32_t device_ordinal;
    uint32_t reserved1;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_row_selection_desc;

/* Creates the exact fixed-k Point-to-Region cursor over a device-resident
 * sparse query domain. request.first_query must be zero and
 * request.query_count must equal selection.count. Selection rows must be
 * strictly increasing original Point row IDs (therefore duplicate-free). The
 * blocking create waits for producer_stream, validates every ID before any
 * geometry read, and copies the IDs into cursor-owned device storage. Caller
 * storage may be changed or released after successful creation. Empty
 * selections omit rows. The ordinary cursor create retains its contiguous
 * interval semantics unchanged. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status
cugeo_geometry_cuda_point_region_nearest_cursor_create_selected_device(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_index*,
    const cugeo_geometry_cuda_point_region_nearest_request*,
    const cugeo_geometry_cuda_cuda_row_selection_desc*,
    cugeo_geometry_cuda_point_region_nearest_cursor**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);

/* Creates the KNN bound certificate cursor over a device-resident sparse
 * query domain with the selection rules of
 * cugeo_geometry_cuda_point_region_nearest_cursor_create_selected_device: first_query must
 * be zero, query_count must equal selection.count, and the rows must be
 * strictly increasing original Point row IDs. Output row o certifies
 * selected row o. The blocking create waits for producer_stream, validates
 * and copies the IDs into cursor-owned device storage. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status
cugeo_geometry_cuda_point_region_knn_bound_cursor_create_selected_device(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_index*,
    const cugeo_geometry_cuda_point_region_knn_bound_request*,
    const cugeo_geometry_cuda_cuda_row_selection_desc*,
    cugeo_geometry_cuda_point_region_knn_bound_cursor**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);

/* Device-resident candidate pairs selected by an upstream exact predicate and
 * ordinary key filter. Pair order and duplicates are significant. Both spans
 * are borrowed until the blocking call returns. Measurement accepts flags 0
 * or CUGEO_GEOMETRY_CUDA_REGION_PAIR_AREAS_ONLY; predicate evaluation requires flags 0. */
#define CUGEO_GEOMETRY_CUDA_REGION_PAIR_AREAS_ONLY 1u
typedef struct {
    uint32_t struct_size;
    uint32_t flags, reserved0;
    uint64_t count;
    const uint64_t* left_rows;
    const uint64_t* right_rows;
    uint64_t left_rows_bytes, right_rows_bytes;
    CUcontext cuda_context;
    CUstream producer_stream;
    int32_t device_ordinal;
    uint32_t reserved1;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_region_pair_selection_desc;

/* Owned nullable Booleans of selected occurrences, in map order with duplicates.
 * Contains requires Region layout; Intersects also takes Point storage.
 * WKB operands must be derived with CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_INTERSECTS_OPERAND first.
 * Maps are aligned device spans
 * of exactly count uint64 IDs; UINT64_MAX is missing. Validate all ranges before
 * admission/body work (earliest occurrence, left first at a tie). Missing/NULL
 * suppresses the other body; present families 1/2/3/6 precede SRID validation,
 * then EMPTY yields FALSE. XY topology and reference divergences follow
 * contracts/region-pair-predicates.md; numeric limits follow the Region cursor.
 * Zero count still validates ownership, descriptor and producer stream, waits
 * and returns an owned empty result. Flags/reserved fields are zero. The call
 * waits for producer_stream, retires borrowed work on every exit and restores
 * the caller context. Selection size/span/range failures are BAD_DESCRIPTOR.
 * Foreign ownership is WRONG_OWNER; family/numeric refusal is UNSUPPORTED;
 * differing SRIDs give CRS_MISMATCH, exhaustion gives CAPACITY, host allocation
 * failure gives HOST_ALLOCATION_FAILED and other driver failures give DEVICE_ERROR.
 * Missing implementation is UNSUPPORTED_IMPLEMENTATION. Failure clears *out.
 * Parent inputs may release on return; result leases retain the existing
 * blocking consumer-stream lifetime. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_evaluate_selected_region_pairs_device(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* left, cugeo_geometry_cuda_geometry* right,
    cugeo_geometry_cuda_operation, const cugeo_geometry_cuda_cuda_region_pair_selection_desc*,
    cugeo_geometry_cuda_result**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);

/* Selected finite XY Point/Point or Point/polygonal relations, both orders.
 * Uses exact shell-first parity and nominal areal dimensions independently
 * of assurance. The maps, demand, SRID, stream and ownership rules are in
 * contracts/selected-relate.md. Failure clears *out. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_evaluate_selected_relate_device(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* left, cugeo_geometry_cuda_geometry* right,
    const cugeo_geometry_cuda_relate_request*, const cugeo_geometry_cuda_cuda_region_pair_selection_desc*,
    cugeo_geometry_cuda_result**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);

/* Gathers exact XY bits from decoded Point geometry. Every selected row ID is
 * validated against the original geometry extent before publication. NULL and
 * typed-empty Points produce a null coordinate pair; nonempty Points preserve
 * the selected order and duplicate occurrences. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_gather_point_coordinates_device(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*, const cugeo_geometry_cuda_cuda_row_selection_desc*,
    cugeo_geometry_cuda_result**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);

/* Device-resident rows selected from one or more source geometries. Output
 * row i copies row rows[i] of sources[source_of[i]] (of sources[0] when
 * source_of is NULL). The row ID CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW selects no source row:
 * output row i is SQL NULL. Order and duplicates are significant. Both spans
 * are borrowed only until the blocking gather returns; empty selections omit
 * them. flags is 0, CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT or CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT. */
#define CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW UINT64_MAX
/* The output has the region layout whatever the sources' kinds, which may
 * mix CUGEO_GEOMETRY_CUDA_POINT and CUGEO_GEOMETRY_CUDA_REGION. A NONEMPTY or EMPTY row of a Point-layout
 * source becomes the region row of that Point: family Point, its state and
 * dimension, one part of one one-vertex sequence when NONEMPTY and no part
 * when EMPTY. A NULL row of a Point-layout source holds no part, is XY and
 * takes the family a decode of the output's rows gives a NULL row: the
 * lowest family of the output's rows that are not NULL, else Polygon. A
 * NONEMPTY Point whose X and Y are NaN becomes an EMPTY region row, whatever
 * its Z and M, as the pinned oracle reads POINT(NaN NaN) and POINT Z (NaN NaN 5) from
 * WKB. Region XY is finite: a selected NONEMPTY Point with one NaN or an
 * infinite X or Y has no region row, and the call publishes nothing and
 * returns CUGEO_GEOMETRY_CUDA_UNSUPPORTED naming the earliest such position, after the
 * out-of-range check. */
#define CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT 1u
/* The output has the Point layout whatever the sources' kinds, which may mix
 * CUGEO_GEOMETRY_CUDA_POINT and CUGEO_GEOMETRY_CUDA_REGION. Each selected row of a region-layout source
 * must be NULL or a Point: a NONEMPTY Point keeps the exact X, Y, Z and M bits
 * of its one vertex, its state and dimension; an EMPTY Point keeps its state
 * and dimension and has zero coordinates; a NULL row becomes an XY NULL Point
 * with zero coordinates, as a decode writes them. A selected row of any other
 * family publishes nothing and returns CUGEO_GEOMETRY_CUDA_UNSUPPORTED naming the earliest
 * such position, after the out-of-range check. */
#define CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT 2u
typedef struct {
    uint32_t struct_size;
    uint32_t flags, reserved0;
    uint64_t count;
    const uint64_t* rows;
    const uint32_t* source_of;
    uint64_t rows_bytes, source_of_bytes;
    cugeo_geometry_cuda_geometry_identity identity;
    CUcontext cuda_context;
    CUstream producer_stream;
    int32_t device_ordinal;
    uint32_t reserved1;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_geometry_gather_desc;

/* Gathers the selected rows into a new provider-owned geometry of the
 * sources' kind (all sources share one kind, CUGEO_GEOMETRY_CUDA_UNSUPPORTED otherwise),
 * of the region kind with CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT or of the Point kind
 * with CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT (both flags: CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR); every
 * source is owned by the context. A row of a source of the output's kind
 * keeps its exact coordinates, state, family, dimension and part/ring
 * structure, and a row of a source of the other layout takes the structure
 * its flag states, so the output needs no revalidation.
 * The output takes
 * selection->identity, which must carry the sources' common SRID
 * (CUGEO_GEOMETRY_CUDA_CRS_MISMATCH otherwise); its assurance may be VALID only when every
 * source's is (CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR otherwise). family_mask and axes_mask are
 * the union over every output row, NULL rows included, as registration
 * reports them (a CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW row is an XY Polygon; a Point output
 * reports CUGEO_GEOMETRY_CUDA_FAMILY_POINT). present_family_mask and present_axes_mask are
 * those of the output rows that are not NULL; a gather of no row reports the
 * union of its sources' present masks (of their Point rows for a Point
 * output). Every
 * selected row and source index is validated before publication; an
 * out-of-range one publishes nothing and returns CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR naming
 * the earliest offending position. The output owns copies only: sources may be
 * released after return. A decoded output without CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT
 * retains its sources' prepared-operand restrictions. The waits, stream and
 * ownership rules are those of cugeo_geometry_cuda_gather_point_coordinates_device.
 * If any source is CUGEO_GEOMETRY_CUDA_WKB, flags must be 0 (CUGEO_GEOMETRY_CUDA_UNSUPPORTED otherwise)
 * and the output is CUGEO_GEOMETRY_CUDA_WKB, including Point-only, EMPTY, NULL-only and
 * zero-row selections. Sources may mix WKB and decoded Point/region storage.
 * Gather copies complete WKB records and serializes only selected decoded
 * rows, preserving their coordinate bits, dimensions, state, member order
 * and EMPTY members. Sparse NONEMPTY NaN-Point facts survive the copy.
 * NULL rows have no payload, family 0 and XY dimensions. The output owns its
 * WKB storage; prepared-operand consumers refuse it with CUGEO_GEOMETRY_CUDA_UNSUPPORTED
 * when selected rows include MultiPoint or MultiLineString families.
 * Normalized layout flags do not convert WKB to decoded storage. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_gather_device(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* const* sources, uint32_t source_count,
    const cugeo_geometry_cuda_cuda_geometry_gather_desc*, cugeo_geometry_cuda_geometry**, cugeo_geometry_cuda_stats*,
    cugeo_geometry_cuda_diagnostic*);

typedef uint32_t cugeo_geometry_cuda_geometry_relabel_flags;
enum {
    /* Retain immutable input storage by reference; allocate no device storage.
     * The output has its own identity. Either handle may be released first. */
    CUGEO_GEOMETRY_CUDA_GEOMETRY_RELABEL_SHARE_STORAGE = 1u << 0
};

/* A new provider-owned geometry holding every row of `geometry` under the
 * identity request->identity, as ST_SetSRID relabels a geometry: the
 * same kind, rows, coordinate bits, states, families, dimensions, part/ring
 * structure, family_mask, axes_mask and executable gate (MultiPoint and
 * MultiLineString rows included). identity.srid is any SRID; the assurance
 * may be VALID only when the input's is (CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR otherwise).
 * The call is stream-ordered: it copies the input's storage on the context's
 * stream after producer_stream, orders producer_stream after the copy and
 * returns without waiting for the device. Any stored row, non-finite coordinates
 * included, is relabeled without validation. Later
 * calls of the context read the output in stream order. The input is not
 * modified and may be released after return; releasing the input or the
 * output frees its storage in stream order after the copy
 * (cuda_interop/common.h).
 * WKB storage keeps its bytes except an embedded root EWKB SRID word, which
 * is updated in the record's byte order; records without that word inherit
 * the output identity. Nested member bytes are unchanged. The input must be
 * owned by the context; a geometry from a stream-ordered import is
 * CUGEO_GEOMETRY_CUDA_UNSUPPORTED. cuda_context,
 * device_ordinal and producer_stream must belong to the context
 * (CUGEO_GEOMETRY_CUDA_WRONG_OWNER otherwise); unknown flag bits and nonzero reserved
 * fields are CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR. With CUGEO_GEOMETRY_CUDA_GEOMETRY_RELABEL_SHARE_STORAGE,
 * storage is shared by reference instead of copied; embedded EWKB SRID words
 * are interpreted under the output identity and remain unchanged in storage. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_geometry_relabel_flags flags;
    cugeo_geometry_cuda_geometry_identity identity;
    CUcontext cuda_context;
    CUstream producer_stream;
    int32_t device_ordinal;
    uint32_t reserved0;
    uint64_t reserved[2];
} cugeo_geometry_cuda_cuda_geometry_relabel_desc;

CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_relabel_device(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*, const cugeo_geometry_cuda_cuda_geometry_relabel_desc*,
    cugeo_geometry_cuda_geometry**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);

/* Copy Point, packed Region or WKB geometry into normalized geographic storage.
 * Processes exactly the supplied rows; gather demanded rows before calling.
 * Finite X is folded to [-180,180] by remainder modulo 360; Y is folded to
 * [-180,180], then reflected into [-90,90]. In-range signed zeros and active
 * Z/M are copied exactly. NULL/EMPTY coordinates are not normalized. Row states,
 * dimensions, family, member/ring order and offsets are preserved, including
 * empty and nested members of every WKB family. WKB storage keeps its byte
 * order, extra ordinate bits and header widths; existing root SRID words take
 * the output SRID. Export supplies an absent root word when EWKB requires it.
 * request carries the output identity, context, device and explicit producer
 * stream; its flags and reserved fields must be zero (CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR
 * otherwise). SRID is
 * supplied by the caller, which classifies geographic CRS and defaults zero
 * to 4326; this call neither classifies nor transforms CRS. Assurance is the
 * caller's declaration about the output, never inferred from the input.
 * Zero rows use geometry_relabel_device and its assurance checks. Other
 * inputs follow geometry_relabel_device's stream order, ownership, release
 * and refusals (a stream-ordered import is CUGEO_GEOMETRY_CUDA_UNSUPPORTED) without its
 * assurance rule: the copy and normalization run on the context's stream
 * after producer_stream, producer_stream is ordered after them, and the call
 * returns without waiting for the device or reading anything back. The input's storage was validated when it was published and
 * is not validated again; non-finite coordinates are copied unchanged, and
 * the Geography distance operations that read them return CUGEO_GEOMETRY_CUDA_UNSUPPORTED
 * (contracts/distance-pairs.md). Row ids and source family codes are not
 * carried. The context owns the output. No output is published on failure. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_to_geography_device(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*, const cugeo_geometry_cuda_cuda_geometry_relabel_desc*,
    cugeo_geometry_cuda_geometry**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);

/* Per-row measures of one geometry, written to caller device spans. */
typedef uint32_t cugeo_geometry_cuda_geometry_measure;
enum {
    /* binary64 ST_Area of Polygon / MultiPolygon rows: per part the shell's
     * area minus each hole's, parts added, within the tolerance B of the
     * exact area and the same bits as the region-pair areas
     * (contracts/geometry-functions.md, "Area"); 0 for every other family. */
    CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA = 1,
    /* int32 ST_NPoints: the row's vertices, ring closures included (0 for an
     * EMPTY row); under CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_OMIT_RING_CLOSURES each ring
     * of a Polygon or MultiPolygon row counts its vertices less its closing
     * one (Presto ST_NumPoints), and every other family every vertex. */
    CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_NPOINTS = 2,
    /* binary64 ST_XMin / ST_YMin / ST_XMax / ST_YMax of the row's XY
     * vertices, of a Polygon / MultiPolygon row's shells only (the pinned oracle's
     * box: a hole that leaves its shell widens nothing); NULL for an EMPTY
     * row. */
    CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_XMIN = 3,
    CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_YMIN = 4,
    CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_XMAX = 5,
    CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_YMAX = 6,
    /* uint8 type code: the WKB family 1..7 | (dimension CUGEO_GEOMETRY_CUDA_XY..XYZM << 3).
     * An EMPTY row keeps its family and dimension. */
    CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_TYPE = 7,
    /* binary64 ST_Length: the sum of the XY segment lengths of a LineString
     * or MultiLineString row (EMPTY members add nothing); 0 for every other
     * family. Within the accuracy and oracle comparison bounds of
     * contracts/geometry-functions.md ("Length and perimeter"); a zero length
     * is +0. */
    CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_LENGTH = 8,
    /* binary64 ST_Perimeter: the same sum over every ring, shells and holes,
     * of a Polygon or MultiPolygon row; 0 for every other family. */
    CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_PERIMETER = 9,
    /* binary64 XMIN, YMIN, XMAX and YMAX of each row from one pass, in four
     * planes of rows values each (plane k at element k * rows), with the
     * validity of XMIN. */
    CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_BOX = 10
};
/* cugeo_geometry_cuda_cuda_geometry_measure_desc.flags: 0, or OMIT_RING_CLOSURES with
 * CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_NPOINTS. */
typedef uint32_t cugeo_geometry_cuda_geometry_measure_flags;
enum { CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_OMIT_RING_CLOSURES = 1u };

/* values holds rows elements of the measure's width (8, 4 or 1 bytes, aligned
 * to it; BOX: 4 * rows binary64 values, aligned to 8) and valid rows bytes:
 * 1 where the value is defined, 0 for a NULL row (and, for the box
 * ordinates, an EMPTY one), whose value is 0. Both are
 * device allocations of the geometry's context that do not overlap.
 * selected is NULL (every row is measured) or one device byte per row
 * (selected_bytes == rows, else 0): a row whose byte is zero is measured as
 * NULL without being read, so a row the measure cannot take (a
 * GeometryCollection, CUGEO_GEOMETRY_CUDA_UNSUPPORTED for every measure but TYPE) is
 * refused only when selected. The call waits for producer_stream, which with
 * cuda_context/device_ordinal must belong to this context, and blocks until
 * every value is written. Reserved fields must be zero, and flags another
 * value than the measure admits is CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_geometry_measure measure;
    cugeo_geometry_cuda_geometry_measure_flags flags;
    void* values;
    uint64_t values_bytes;
    uint8_t* valid;
    uint64_t valid_bytes;
    CUcontext cuda_context;
    CUstream producer_stream;
    int32_t device_ordinal;
    uint32_t reserved0;
    const uint8_t* selected;
    uint64_t selected_bytes;
    uint64_t reserved[2];
} cugeo_geometry_cuda_cuda_geometry_measure_desc;

CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_measure_device(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*, const cugeo_geometry_cuda_cuda_geometry_measure_desc*,
    cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);

/* Geometries derived row by row from one geometry. Row i of the output is
 * derived from row i of the input; a NULL row stays NULL.
 *   CENTROID: an XY Point. A Point-layout row preserves its XY bits. A region
 *     row is area-weighted when its area is nonzero (shells add and holes
 *     subtract absolute area), else length-weighted over its segments, else
 *     the mean of each sequence's first vertex. A MultiPoint weighs every
 *     nonempty member equally. Finite inputs give finite centroids.
 *     The ordinate tolerance and its exceptions are in CENTROID
 *     (contracts/geometry-functions.md). EMPTY gives POINT EMPTY, or NULL
 *     with CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_EMPTY_AS_NULL.
 *   ENVELOPE: a region geometry, ST_Envelope: the exact XY box of a
 *     nonempty row (the XMIN..YMAX measures) as a Point (zero width and
 *     height), a two-vertex LineString (zero width or height) or the closed
 *     Polygon ring (xmin ymin, xmin ymax, xmax ymax, xmax ymin, xmin ymin),
 *     all XY. An EMPTY row stays EMPTY with its family and dimension. A
 *     selected NONEMPTY Point with NaN or infinite X or Y has no region row:
 *     the call is CUGEO_GEOMETRY_CUDA_UNSUPPORTED naming the lowest such row.
 *   BUFFER: ST_Buffer(geometry, distance), with quadrant_segments segments per
 *     quarter circle and round caps/joins, yielding an XY Polygon or MultiPolygon
 *     with clockwise shells and counterclockwise holes. An EMPTY row, a point
 *     or line with distance <= 0, and a polygon eroded away give
 *     POLYGON EMPTY. A selected NONEMPTY Point with NaN or infinite X or Y
 *     makes the call CUGEO_GEOMETRY_CUDA_UNSUPPORTED naming the lowest such
 *     row, before the distance is checked. quadrant_segments must be in [1, 65536]
 *     (CUGEO_GEOMETRY_CUDA_UNSUPPORTED otherwise). A non-finite distance (NaN or either
 *     infinity) fails with CUGEO_GEOMETRY_CUDA_NON_FINITE_DISTANCE and message
 *     "GEOSBuffer: IllegalArgumentException:
 *     BufferOp::getResultGeometry distance must be a finite value" when a
 *     selected row is neither NULL nor EMPTY; otherwise EMPTY rows give
 *     POLYGON EMPTY and NULL rows NULL, before distance evaluation. A row whose
 *     noded curves are inconsistent (they cross inside an edge, or result edges do not
 *     link into rings) is run again alone by a snap-rounding noder. Its valid
 *     result lies on a binary grid of about 46 bits of the row's largest
 *     ordinate; comparison with a fixed-precision retry is up to the coarser
 *     grid, not ring for ring. A row even that fails (offset curves that
 *     leave binary64) is CUGEO_GEOMETRY_CUDA_UNSUPPORTED naming the lowest such row;
 *     no other row fails once snap-rounded.
 *     Some self-overlapping lines far from the origin node consistently and
 *     stay in floating point. Their stored comparison captures are snap-rounded
 *     and can lose area or become EMPTY, while this result stays close to the
 *     buffer of the input moved to the origin. These exceptions and the ordinary
 *     floating-point comparison bounds are specified in
 *     contracts/geometry-functions.md, BUFFER; the captures are in
 *     tests/geometry/fixtures/buffer-snap-oracle.tsv.
 *   UNARY_UNION: a region geometry, ST_UnaryUnion(geometry) of each
 *     XY Polygon or MultiPolygon row on its own (cugeo-geometry-cuda
 *     contracts/areal-unary-union.md): an EMPTY row stays as stored; a row
 *     with one polygon whose shell has a vertex gives that polygon as a
 *     Polygon, with the input's bits; any other row gives the union of its
 *     polygons, an XY Polygon or MultiPolygon in pinned-oracle output order
 *     (cugeo-geometry-cuda contracts/region-union.md). A selected row of another
 *     family, or with Z or M axes, fails the call with CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
 *     naming the lowest such row; a row whose union the engine fails to
 *     evaluate fails it with CUGEO_GEOMETRY_CUDA_GEOMETRY_EVALUATION_FAILED, naming that
 *     row. Copied rows keep their validity: the output may
 *     declare VALID only when the input carries VALID
 *     (CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR otherwise).
 *   INTERSECTS_OPERAND: a region geometry matching the input's pinned
 *     ST_Intersects results under CUGEO_GEOMETRY_CUDA_INTERSECTS only
 *     (contracts/intersects-operand.md). Input of any layout, GeometryCollection
 *     rows of CUGEO_GEOMETRY_CUDA_WKB storage at any nesting depth included; a pending input
 *     is CUGEO_GEOMETRY_CUDA_UNSUPPORTED. A Point, LineString, Polygon or MultiPolygon row
 *     is copied as stored and a MultiPoint row with one nonempty Point is
 *     that Point; any other MultiPoint, MultiLineString or GeometryCollection
 *     row is a MultiPolygon of zero-area rings for its lines and Points beside
 *     its Polygons, and the output keeps each row's input family. A pair
 *     takes the pinned oracle's Point rule from the two rows' input families: the
 *     Points of a Point or MultiPoint row are located in a Polygon or
 *     MultiPolygon row by the ring rule, and in any other row by the region
 *     rule. With CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_STORED_ROWS every selected row is
 *     copied as stored, so every operation reads the output as the input: a
 *     selected row that is not a Point, LineString, Polygon or MultiPolygon
 *     (EMPTY included) is CUGEO_GEOMETRY_CUDA_UNSUPPORTED. A ring of more than UINT32_MAX
 *     vertices or a row of more than UINT32_MAX members is CUGEO_GEOMETRY_CUDA_CAPACITY.
 *     Each refusal names the lowest such selected row.
 *   BOUNDARY: planar XY Point, Polygon, MultiPolygon, empty and singleton
 *   LineString. Empty and singleton LineStrings give MULTIPOINT EMPTY. Point gives
 *     POINT EMPTY; Polygon with no rings gives MULTILINESTRING EMPTY;
 *     MultiPolygon with no surviving rings gives GEOMETRYCOLLECTION EMPTY.
 *     One surviving ring gives LineString, multiple give MultiLineString,
 *     in source part/ring order with exact copied XY, closure and repeats.
 *     Point-layout input gives owned Point storage; region-layout input
 *     gives owned WKB storage. Selected other families or axes fail with
 *     CUGEO_GEOMETRY_CUDA_UNSUPPORTED naming the lowest row. WKB counts beyond UInt32
 *     or Int64 payload extent fail with CUGEO_GEOMETRY_CUDA_CAPACITY.
 *   CONVEX_HULL: a region geometry, the exact convex hull of the row's
 *     vertices (only the shell of a Polygon row; every ring of a
 *     MultiPolygon row, holes included) in PostGIS ST_ConvexHull's form.
 *     One distinct XY point gives that Point; two give the LineString of
 *     them in vertex order, each its first occurrence (-0 equals +0);
 *     collinear points give the LineString from the lowest point (least Y,
 *     then least X) to the other end; any other row gives the closed
 *     Polygon ring of its strict extreme points clockwise from the lowest.
 *     Orientations are exact for every finite coordinate, so every
 *     nonempty XY row is answered. Where PostGIS 3.6.4 / GEOS 3.14.1's hull
 *     is the convex hull this is it bit for bit; where GEOS's is not (an
 *     orientation overflows or underflows binary64, or more than 50 points
 *     with repeats keep reflex vertices) or GEOS reads past its input, this
 *     is the convex hull. Every output is XY: an M ordinate is dropped, as
 *     PostGIS drops it; a nonempty row with a Z ordinate, which PostGIS
 *     keeps, is CUGEO_GEOMETRY_CUDA_UNSUPPORTED naming the lowest such row, as is a
 *     selected Point with NaN or infinite X or Y (PostGIS returns that
 *     Point; region XY is finite). An EMPTY row
 *     stays EMPTY with its family, dimension and members, as PostGIS
 *     returns it unchanged.
 * selected is NULL (every row is derived) or one device byte per input row
 * (selected_bytes == rows, else 0): a row whose byte is zero derives a NULL
 * row without being read, so it is never refused; the caller passes the rows
 * it will read.
 * The output takes identity (any assurance tag: every derivation but
 * UNARY_UNION and INTERSECTS_OPERAND is valid by construction, so the caller
 * may declare VALID; INTERSECTS_OPERAND refuses VALID with
 * CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR; the input's SRID and SRID mode:
 * CUGEO_GEOMETRY_CUDA_CRS_MISMATCH otherwise). In PER_VALUE mode output row i carries
 * input row i's label. Its family_mask and axes_mask are the union
 * over every output row (a NULL row counts as the EMPTY row it would
 * derive, and under INTERSECTS_OPERAND or WKB BOUNDARY as nothing). The
 * waits, stream and ownership rules are those of cugeo_geometry_cuda_geometry_gather_device.
 * flags is 0,
 * CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_STORED_ROWS under INTERSECTS_OPERAND or
 * CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_EMPTY_AS_NULL under CENTROID, and reserved fields
 * must be zero (CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR otherwise). */
typedef uint32_t cugeo_geometry_cuda_geometry_derive;
enum {
    CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CENTROID = 1,
    CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_ENVELOPE = 2,
    CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BUFFER = 3,
    CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_UNARY_UNION = 4,
    CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_INTERSECTS_OPERAND = 5,
    CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BOUNDARY = 6,
    CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CONVEX_HULL = 7
};
typedef uint32_t cugeo_geometry_cuda_geometry_derive_flags;
enum { CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_STORED_ROWS = 1, CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_EMPTY_AS_NULL = 2 };
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_geometry_derive operation;
    cugeo_geometry_cuda_geometry_derive_flags flags;
    double distance;
    uint32_t quadrant_segments, reserved0;
    cugeo_geometry_cuda_geometry_identity identity;
    CUcontext cuda_context;
    CUstream producer_stream;
    int32_t device_ordinal;
    uint32_t reserved1;
    const uint8_t* selected;
    uint64_t selected_bytes;
    uint64_t reserved[2];
} cugeo_geometry_cuda_cuda_geometry_derive_desc;

CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_derive_device(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*, const cugeo_geometry_cuda_cuda_geometry_derive_desc*,
    cugeo_geometry_cuda_geometry**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);

/* Geometries overlaying the rows of two geometries of any layout, as
 * ST_Intersection(a, b), ST_Difference(a, b), ST_Union(a, b) and
 * ST_SymDifference(a, b), compared with the pinned oracle. Output row i
 * overlays row a = left_rows[i] of left with row
 * b = right_rows[i] of right (row i of each when its span is NULL; count
 * must then not exceed that geometry's rows); CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW or a
 * NULL operand row gives a NULL row.
 *   A GeometryCollection operand, GEOMETRYCOLLECTION EMPTY included, is
 *     refused CUGEO_GEOMETRY_CUDA_UNSUPPORTED (a missing capability) when its row is
 *     converted, so no rule below applies to it.
 *   EMPTY operands: INTERSECTION gives
 *     the EMPTY operand (b when both are), DIFFERENCE gives a, UNION the
 *     other operand (b when a is EMPTY) and SYM_DIFFERENCE the other operand
 *     (a when b is EMPTY), each verbatim.
 *   Boxes that do not meet: INTERSECTION is POLYGON EMPTY; UNION and
 *     SYM_DIFFERENCE are a MultiPolygon of a's parts then b's, verbatim.
 *   Otherwise both operands must be XY Polygons or MultiPolygons
 *     (CUGEO_GEOMETRY_CUDA_UNSUPPORTED names the lowest other row) and the row is their
 *     overlay: the regularized region, as an XY Polygon (one part),
 *     MultiPolygon or POLYGON EMPTY with clockwise shells and
 *     counterclockwise holes. Ring starts, part and hole order match the
 *     pinned oracle, with operand vertices bit for bit and crossing vertices
 *     within 4 eps x S of its result (S the largest operand coordinate magnitude;
 *     cugeo-geometry-cuda
 *     contracts/geometry-overlay.md, "Numerics").
 * Edge/point contacts and retained zero-width spikes produce lower dimensions; a row is
 * then a LineString,
 * Point, Multi* or flat GeometryCollection (polygons, then lines, then
 * points; contracts/geometry-overlay.md, "Lower-dimension parts"). The
 * output is CUGEO_GEOMETRY_CUDA_REGION storage when no row has lines or points, else
 * CUGEO_GEOMETRY_CUDA_WKB storage holding every row. contacts is NULL or count device
 * bytes (contacts_bytes == count): with it, the output is each row's
 * polygonal part in CUGEO_GEOMETRY_CUDA_REGION storage and contacts[i] is 1 where the
 * row's result also has lines or points, else 0. The area of a row is that
 * of the pinned oracle's result either way.
 * Operands whose rings overlap each other by more than the row's snapping
 * pixel (invalid polygons) are CUGEO_GEOMETRY_CUDA_UNSUPPORTED naming the lowest such
 * row, independently of the reference (contracts/geometry-overlay.md); a thinner
 * overlap collapses
 * in the snap-rounded rerun below and the row is answered, as the pinned oracle's
 * snapping retry answers it. Rows the pinned oracle nodes only through its snapping
 * retries are run again
 * alone by a snap-rounding noder (valid output on a binary grid of about 46
 * bits of the row's largest ordinate, equal to the pinned oracle's answer up to the
 * snapping precision); a row even that fails (an ordinate that is not
 * finite or is at least 2^1023) is CUGEO_GEOMETRY_CUDA_UNSUPPORTED; no other row fails
 * once snap-rounded.
 * The output takes identity (any assurance tag: an overlay is valid by
 * construction, so the caller may declare VALID; the operands' common SRID:
 * CUGEO_GEOMETRY_CUDA_CRS_MISMATCH otherwise). Operands of two SRIDs are
 * CUGEO_GEOMETRY_CUDA_CRS_MISMATCH with the pinned oracle's message, "lwgeom_intersection_prec:
 * Operation on mixed SRID geometries (L != R)" (the prefix is
 * "lwgeom_difference_prec:", "lwgeom_union_prec:" or
 * "lwgeom_symdifference_prec:" for the other operations), L and R the left and right
 * SRIDs, whatever rows the request selects. family_mask and axes_mask are
 * the union over every output row (in CUGEO_GEOMETRY_CUDA_REGION storage a NULL row is an
 * XY Polygon). Row spans
 * are 8-byte aligned device memory of 8 * count bytes, borrowed until the
 * blocking call returns; an out-of-range row is CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR. The
 * waits, stream and ownership rules are those of
 * cugeo_geometry_cuda_geometry_gather_device; flags and reserved fields must be zero. */
typedef uint32_t cugeo_geometry_cuda_geometry_overlay;
enum {
    CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_INTERSECTION = 1,
    CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_DIFFERENCE = 2,
    CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_UNION = 3,
    CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_SYM_DIFFERENCE = 4
};
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_geometry_overlay operation;
    uint32_t flags;
    uint64_t count;
    const uint64_t* left_rows;
    const uint64_t* right_rows;
    uint64_t left_rows_bytes, right_rows_bytes;
    uint8_t* contacts;
    uint64_t contacts_bytes;
    cugeo_geometry_cuda_geometry_identity identity;
    CUcontext cuda_context;
    CUstream producer_stream;
    int32_t device_ordinal;
    uint32_t reserved0;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_geometry_overlay_desc;

CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_overlay_device(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* left, cugeo_geometry_cuda_geometry* right,
    const cugeo_geometry_cuda_cuda_geometry_overlay_desc*, cugeo_geometry_cuda_geometry**, cugeo_geometry_cuda_stats*,
    cugeo_geometry_cuda_diagnostic*);

/* Repairs Polygon and MultiPolygon rows with ST_MakeValid's default linework
 * semantics (contracts/makevalid.md), compared with the pinned oracle.
 * input may have any
 * layout. Output row i repairs row rows[i] of input (row i
 * when rows is NULL; count must then not exceed the input's rows); a NULL
 * row, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW, or a row whose selected byte is zero gives a
 * NULL row, the last without being read (selected is NULL or count device
 * bytes, selected_bytes == count). Rows may repeat and come in any order.
 *   An EMPTY Polygon or MultiPolygon stays EMPTY with its family.
 *   A row OGC-valid under the reference's validity check is returned as stored:
 *     every ring, vertex and repeated vertex, its family, dimensions and
 *     orientation. The caller's assurance tag does not bypass this check.
 *   Other rows follow the pinned linework oracle exactly (no coordinate
 *     tolerance): a Polygon, MultiPolygon, LineString,
 *     MultiLineString, Point, MultiPoint or GeometryCollection of the area,
 *     the edges left over and the collapsed points, a Polygon, LineString or
 *     Point result of a MultiPolygon row made the Multi of it, and NULL
 *     where the pinned oracle throws. Ring starts and the order of sibling components may
 *     differ from the pinned oracle's.
 * Before any row is read, a row id at or beyond the input's rows is
 * CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, demanded or not, and a demanded non-NULL row that is
 * not an XY Polygon or MultiPolygon is CUGEO_GEOMETRY_CUDA_UNSUPPORTED, naming the lowest
 * such output row. The passes that read the rows then refuse in turn, naming
 * the lowest output row the first refusing pass refuses: a ring with no
 * point or not closed, a coordinate that is not finite or (nonzero) of
 * magnitude outside [2^-300, 2^300], and a row whose repair the pinned oracle computes
 * only by snapping its noding are CUGEO_GEOMETRY_CUDA_UNSUPPORTED; a call whose demanded
 * rows' rings exceed 2^31 - 1 points, as read or once noded, is
 * CUGEO_GEOMETRY_CUDA_CAPACITY. The output is CUGEO_GEOMETRY_CUDA_WKB storage (little-endian ISO WKB,
 * XY, no SRID word) and takes identity (any assurance tag; the input's SRID:
 * CUGEO_GEOMETRY_CUDA_CRS_MISMATCH otherwise). Its cugeo_geometry_cuda_geometry_info.family_mask is the
 * union of its non-NULL rows' families. The row span is 8-byte aligned
 * device memory of 8 * count bytes, borrowed until the blocking call
 * returns. The waits, stream and ownership rules are those of
 * cugeo_geometry_cuda_geometry_gather_device; flags and reserved fields must be zero. */
typedef struct {
    uint32_t struct_size;
    uint32_t flags;
    uint64_t count;
    const uint64_t* rows;
    uint64_t rows_bytes;
    const uint8_t* selected;
    uint64_t selected_bytes;
    cugeo_geometry_cuda_geometry_identity identity;
    CUcontext cuda_context;
    CUstream producer_stream;
    int32_t device_ordinal;
    uint32_t reserved0;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_geometry_make_valid_desc;

CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_make_valid_device(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* input, const cugeo_geometry_cuda_cuda_geometry_make_valid_desc*,
    cugeo_geometry_cuda_geometry**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
/* Region geometries unioned group by group with ST_Union(geometry)
 * aggregate semantics, compared with the pinned oracle
 * (contracts/grouped-region-union.md). Group g is the member rows
 * [group_offsets[g], group_offsets[g + 1]) of members, so members holds the
 * groups' rows in group order; group_offsets has group_count + 1 entries,
 * starts at 0, never decreases and ends at the member row count (a repeated
 * offset is a group with no member). Output row g is group g:
 *   No member that is not NULL: a NULL row (an XY Polygon).
 *   Members that are not NULL all EMPTY: an EMPTY row of the highest family
 *     among them (MULTIPOLYGON EMPTY over POLYGON EMPTY).
 *   One nonempty polygon among the group's members (a Polygon, or the one
 *     nonempty part of a MultiPolygon, beside any EMPTY or NULL members):
 *     that polygon as an XY Polygon, its rings and vertices bit for bit and unchecked.
 *   Otherwise: the union of the nonempty members' regions, noded in binary64
 *     (rows the pinned oracle nodes only through its snapping retries are snap-rounded),
 *     as an XY Polygon (one part) or MultiPolygon with clockwise shells and
 *     counterclockwise holes. Vertex sequences equal the pinned oracle's up to the vertex
 *     a ring starts at, and parts and holes may come in another order.
 * Every member that is not NULL must be an XY Polygon or MultiPolygon:
 * CUGEO_GEOMETRY_CUDA_UNSUPPORTED names the lowest other row. A member whose rings overlap
 * each other (an invalid polygon) contributes the region of positive
 * winding depth, which the pinned oracle may answer otherwise or refuse. A group the
 * engine cannot node even snap-rounded is CUGEO_GEOMETRY_CUDA_UNSUPPORTED naming it, and
 * one whose curves exceed the engine's segment index is CUGEO_GEOMETRY_CUDA_CAPACITY.
 * The output takes identity: a UNIFORM SRID (CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR
 * otherwise) equal to the UNIFORM members' SRID (CUGEO_GEOMETRY_CUDA_CRS_MISMATCH
 * otherwise), and VALID only over VALID members (CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR
 * otherwise);
 * family_mask and axes_mask are the union over every output row. Offsets
 * are 8-byte aligned device memory of 8 * (group_count + 1) bytes, borrowed
 * until the blocking call returns; offsets outside their domain are
 * CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR naming the lowest position. The waits, stream and
 * ownership rules are those of cugeo_geometry_cuda_geometry_gather_device; flags and
 * reserved fields must be zero. */
typedef struct {
    uint32_t struct_size;
    uint32_t flags, reserved0;
    uint64_t group_count;
    const uint64_t* group_offsets;
    uint64_t group_offsets_bytes;
    cugeo_geometry_cuda_geometry_identity identity;
    CUcontext cuda_context;
    CUstream producer_stream;
    int32_t device_ordinal;
    uint32_t reserved1;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_geometry_union_groups_desc;

CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_union_groups_device(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* members,
    const cugeo_geometry_cuda_cuda_geometry_union_groups_desc*, cugeo_geometry_cuda_geometry**, cugeo_geometry_cuda_stats*,
    cugeo_geometry_cuda_diagnostic*);

/* Assemble ST_Collect groups from XY Point..MultiPolygon members, preserving
 * non-NULL occurrences and EMPTY members (contracts/grouped-collect.md).
 * Homogeneous simple members give their Multi family; other present groups
 * give GeometryCollection. No present member gives NULL. Offsets partition
 * all member rows, are aligned Uint64 device memory, have group_count + 1
 * entries and exact byte extent. Output owns its WKB, uses the UNIFORM
 * identity.srid, and requires unchecked assurance. Members are UNIFORM with
 * the same srid. The call waits for producer_stream and retires borrowed
 * memory before returning. Invalid offsets/flags/reserved fields or a
 * PER_VALUE output identity: CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR; PER_VALUE members or
 * another member SRID: CUGEO_GEOMETRY_CUDA_CRS_MISMATCH; GC or Z/M members:
 * CUGEO_GEOMETRY_CUDA_UNSUPPORTED; a WKB count or allocation limit: CUGEO_GEOMETRY_CUDA_CAPACITY.
 */
typedef struct {
    uint32_t struct_size;
    uint32_t flags, reserved0;
    uint64_t group_count;
    const uint64_t* group_offsets;
    uint64_t group_offsets_bytes;
    cugeo_geometry_cuda_geometry_identity identity;
    CUcontext cuda_context;
    CUstream producer_stream;
    int32_t device_ordinal;
    uint32_t reserved1;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_geometry_collect_groups_desc;

CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_collect_groups_device(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* members,
    const cugeo_geometry_cuda_cuda_geometry_collect_groups_desc*, cugeo_geometry_cuda_geometry**, cugeo_geometry_cuda_stats*,
    cugeo_geometry_cuda_diagnostic*);


/* Extracts the components of family (1 Point, 2 LineString, 3 Polygon) as
 * ST_CollectionExtract(geometry, family) does
 * (contracts/collection-extract.md). input may have any layout, a
 * GeometryCollection column (CUGEO_GEOMETRY_CUDA_WKB storage) included. Output row i
 * extracts from row rows[i] of input (row i when rows is NULL; count must
 * then not exceed the input's rows); a NULL row, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW, or a
 * row whose selected byte is zero gives a NULL row, the last without being
 * read (selected is NULL or count device bytes, selected_bytes == count).
 * Rows may repeat and come in any order.
 *   A Point, LineString or Polygon row of family is returned as stored, EMPTY
 *     included; one of another family is the EMPTY row of family.
 *   A Multi or GeometryCollection row is the Multi of family whose members
 *     are the row's nonempty components of family at any nesting depth, in
 *     record order, each as stored (EMPTY when there is none). Extraction
 *     is not union: components are neither merged nor dissolved.
 * Every row keeps its input's dimensions; coordinates are copied, not
 * computed. A row id at or beyond the input's rows is CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
 * demanded or not, naming the lowest such output row; family outside 1..3 is
 * CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR. The output is CUGEO_GEOMETRY_CUDA_WKB storage (a little-endian ISO
 * root, members as the input stores them) and takes identity (any assurance
 * tag; the input's SRID: CUGEO_GEOMETRY_CUDA_CRS_MISMATCH otherwise). Its
 * completed cugeo_geometry_cuda_geometry_info.family_mask is the union of its non-NULL rows'
 * families. The row span is 8-byte aligned device memory of 8 * count bytes,
 * borrowed until producer_stream reaches work enqueued after the call.
 * The call is stream ordered and accepts pending input. failure names one
 * aligned device word, written with the input or extraction failure (zero
 * on success), decoded by cugeo_geometry_cuda_stream_failure_status. Output retains its
 * device totals and validation; stream-ordered WKB export and extraction
 * consume it without a host read, except mapped WKB export when the source
 * has no host row-size bound (geometry_export.h). cugeo_geometry_cuda_geometry_get_info is a blocking
 * batch decision which resolves its exact facts and raises a row failure.
 * Other consumers require that inspection first. Storage capacity may exceed
 * its exact payload. The output owns its storage independently; reserved
 * fields must be zero. */
typedef struct {
    uint32_t struct_size;
    uint32_t family;
    uint64_t count;
    const uint64_t* rows;
    uint64_t rows_bytes;
    const uint8_t* selected;
    uint64_t selected_bytes;
    cugeo_geometry_cuda_geometry_identity identity;
    CUcontext cuda_context;
    CUstream producer_stream;
    int32_t device_ordinal;
    uint32_t reserved0;
    uint64_t* failure;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_geometry_collection_extract_desc;

CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_collection_extract_device(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* input, const cugeo_geometry_cuda_cuda_geometry_collection_extract_desc*,
    cugeo_geometry_cuda_geometry**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);

/* Builds the region selection mask consumed by cugeo_geometry_cuda_index_prepare_selected
 * from device-resident original region row IDs. regions must be
 * CUGEO_GEOMETRY_CUDA_REGION or CUGEO_GEOMETRY_CUDA_POINT geometry owned by the context
 * (CUGEO_GEOMETRY_CUDA_UNSUPPORTED otherwise).
 * The published result is context-owned CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS with
 * length == capacity == the region row count and all_valid set: every value
 * is 1 at a selected row and 0 elsewhere. Selection order is irrelevant and
 * duplicate row IDs are accepted (the row is selected once); an empty
 * selection (count 0, rows may be NULL) yields an all-zero mask. The call
 * waits for producer_stream, which with cuda_context/device_ordinal must
 * belong to this context (CUGEO_GEOMETRY_CUDA_WRONG_OWNER otherwise); rows must be 8-byte
 * aligned and rows_bytes == 8 * count. It is blocking: the row span is
 * borrowed only until it returns. Every selected ID is validated against the
 * region extent; an out-of-range ID publishes nothing and returns
 * CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR naming the earliest offending selection position and
 * its row. flags and all reserved fields must be zero. A provider without
 * the device path returns CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_region_selection_create_device(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* regions,
    const cugeo_geometry_cuda_cuda_row_selection_desc* rows, cugeo_geometry_cuda_result** out,
    cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);

/* Measures binary64 ST_Area of both selected regions and their intersection
 * under the CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA contract. Pairs involving a family
 * other than Polygon or MultiPolygon have overlap +0. Every other overlap
 * is the area of
 * the row cugeo_geometry_cuda_geometry_overlay_device writes for
 * CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_INTERSECTION, bit for bit, measured through the
 * geometry engine without writing the geometry; a pair the engine cannot
 * answer rejects the call (the lowest failing pair position is reported)
 * rather than publishing an approximation: an operand whose rings overlap
 * is CUGEO_GEOMETRY_CUDA_UNSUPPORTED, as for the overlay. NULL and typed-empty behavior is
 * preserved. With CUGEO_GEOMETRY_CUDA_REGION_PAIR_AREAS_ONLY the call measures only the
 * two source areas (ST_Area has no topology precondition): it runs no overlay,
 * so invalid polygon topology, mixed SRIDs and overlay workspace limits do not
 * fail it, and every overlap is 0 with validity 0 (not measured).
 * See contracts/region-pair-area.md. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_measure_region_pair_areas_device(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* left, cugeo_geometry_cuda_geometry* right,
    const cugeo_geometry_cuda_cuda_region_pair_selection_desc*, cugeo_geometry_cuda_result**,
    cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);

/* ST_Distance or planar ST_DWithin of `count` row pairs of two
 * geometries of either layout and any family: Point, LineString, Polygon,
 * MultiPoint, MultiLineString, MultiPolygon, and columns mixing them
 * (contracts/distance-pairs.md). Pair i reads left row left_rows[i] (or
 * left_row for every pair when left_rows is NULL) and right row likewise;
 * a map entry of UINT64_MAX is a missing operand, read as SQL NULL. Maps are
 * device spans of count uint64 entries (rows_bytes == 8 * count), 8-byte
 * aligned; an entry at or beyond its geometry's rows fails the call with
 * CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR naming the earliest such pair. The constant row of an
 * unmapped side must be in range whenever count > 0.
 *
 * The value is the minimum over nonempty part pairs, accumulated from
 * FLT_MAX; a candidate replaces it only when strictly smaller. Finite
 * coordinates are exact reals for intersection and nonzero-winding membership.
 * Polygon pairs select the separating shell or first containing hole from
 * their first stored vertices; disjoint exact part boxes bypass membership.
 * A one-vertex line is its point. Left and right retain SQL argument order.
 * contracts/distance-pairs.md specifies the part-pair rules, reference
 * divergences and comparison tolerance (2^-45 S + 2^-510, with S the pair's
 * largest finite coordinate magnitude).
 *
 * CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DISTANCE: values holds count binary64 distances; valid
 * is 0 (NULL, value 0) when an operand is NULL or EMPTY or the accumulator
 * stays at the sentinel or above, else 1. radius must be 0.
 * CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN: values holds count bytes, 1 where
 * radius >= accumulator (the pinned oracle's tolerance comparison: a NaN radius is
 * FALSE, +infinity TRUE for nonempty operands); valid is 0 (NULL) when an
 * operand or the radius is NULL, an EMPTY operand gives FALSE. The radius is
 * `radius` for every pair, or radii[i] when radii is set (count binary64
 * values, radii_bytes == 8 * count, and then radius must be 0); radii_valid,
 * when set, holds count bytes with 0 for a NULL radius. Neither span is read
 * for ST_Distance, which requires both to be absent.
 * With distance_mode CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_PER_PAIR, modes holds count bytes
 * (modes_bytes == count): pair i is measured in mode modes[i]
 * (CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE or CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID), and a 0 byte
 * makes the pair NULL (a NULL mode, or a NULL radius the caller folds in):
 * it is not evaluated and raises nothing. radii_valid must then be absent.
 * Any other byte fails the call with CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR naming the earliest
 * such pair. modes must be absent for every other distance_mode.
 * On success stats->matched_pairs is the number of pairs written valid (1).
 *
 * Errors follow the pair guards of cugeo_geometry_cuda_evaluate_dwithin_pairs, for both
 * operations and every family: a pair with an operand or its radius NULL is
 * never an error; a pair of two non-NULL operands fails with
 * CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS when its radius is negative, else with
 * CUGEO_GEOMETRY_CUDA_CRS_MISMATCH when the operands' SRIDs differ, else with
 * CUGEO_GEOMETRY_CUDA_DISTANCE_EVALUATION_FAILED if a reached ring-membership check finds
 * unequal endpoints under IEEE XY equality (including NaN). The earliest failing
 * pair decides the call's error. A map entry out of range fails the call
 * before either. With `raised` set (a device span of count bytes,
 * raised_bytes == count), a pair whose evaluation fails is not the call's
 * error: raised[i] is 1 and the pair NULL (valid 0), and raised[i] is 0 for
 * every other pair; the radius and CRS errors are unchanged. values and valid are device
 * allocations of the context; on failure their contents are unspecified. The
 * call waits for producer_stream and blocks until every value is written; it
 * reads the maps and radius spans in place and copies nothing from the host.
 * flags and reserved fields must be zero. */
/* PLANAR preserves coordinate-unit Geometry semantics. WGS84 modes declare
 * Geography explicitly. All seven simple-feature families are supported in
 * Point, packed Region or WKB storage, including nested GeometryCollection.
 * XY is normalized finite longitude/latitude degrees, SRID 4326; Z/M is ignored.
 * Distance returns meters. DWithin tests the actual minimum <= the binary64
 * meter radius. NULL suppresses body checks; mixed SRIDs precede EMPTY and
 * radius rules. EMPTY yields NULL Distance or false DWithin. A present negative
 * or NaN geography radius yields false; +infinity covers nonempty operands.
 * Equal non-WGS84 SRIDs, unnormalized XY and nonunique antipodal edges return
 * CUGEO_GEOMETRY_CUDA_UNSUPPORTED. Unresolved numerical evaluation returns
 * CUGEO_GEOMETRY_CUDA_DISTANCE_EVALUATION_FAILED. Unknown modes return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR.
 * Minor great-circle edges and filled polygon interiors define the point sets.
 * See contracts/distance-pairs.md for geography modes and numerical bounds. */
typedef uint32_t cugeo_geometry_cuda_distance_mode;
enum { CUGEO_GEOMETRY_CUDA_DISTANCE_PLANAR = 0, CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE = 1,
       CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID = 2, CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_PER_PAIR = 3 };
typedef uint32_t cugeo_geometry_cuda_distance_pairs_operation;
enum { CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DISTANCE = 1, CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN = 2 };
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_distance_pairs_operation operation;
    uint32_t flags;
    cugeo_geometry_cuda_distance_mode distance_mode;
    uint64_t count;
    const uint64_t* left_rows;
    const uint64_t* right_rows;
    uint64_t left_rows_bytes, right_rows_bytes;
    uint64_t left_row, right_row;
    double radius;
    const double* radii;
    uint64_t radii_bytes;
    const uint8_t* radii_valid;
    uint64_t radii_valid_bytes;
    void* values;
    uint64_t values_bytes;
    uint8_t* valid;
    uint64_t valid_bytes;
    uint8_t* raised;
    uint64_t raised_bytes;
    CUcontext cuda_context;
    CUstream producer_stream;
    int32_t device_ordinal;
    uint32_t reserved0;
    const uint8_t* modes;
    uint64_t modes_bytes;
    uint64_t reserved[2];
} cugeo_geometry_cuda_cuda_distance_pairs_desc;

CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_measure_distance_pairs_device(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* left, cugeo_geometry_cuda_geometry* right,
    const cugeo_geometry_cuda_cuda_distance_pairs_desc*, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);

/* cugeo_geometry_cuda_evaluate_pairing's CUGEO_GEOMETRY_CUDA_PAIR_INDEXED mode over device row maps: the
 * same operations, operand orders, geometries, result (a context-owned
 * CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS result of pair_count rows), NULL and EMPTY rules and
 * CRS errors (contracts/point-region-semantics.md). Pair i reads Point row
 * point_rows[i] and region row region_rows[i]; UINT64_MAX marks a missing
 * operand (value 0, valid 0). Duplicates and any row order are accepted.
 *
 * Each map is a device span of pair_count uint64 entries in cuda_context
 * (*_rows_bytes == 8 * pair_count), 8-byte aligned. When pair_count is 0
 * the call reads neither map and a map may be null, but *_rows_bytes are 0
 * and a non-null map is 8-byte aligned, as in cugeo_geometry_cuda_evaluate_pairing. The
 * call waits for producer_stream, reads the maps in place, copies no map
 * between host and device, borrows them only until it returns, and blocks
 * until the result is written. An entry at or beyond its
 * geometry's rows fails the call with CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR naming the
 * earliest such pair (its Point entry first), before the region family
 * check, result admission and any CRS error, as in cugeo_geometry_cuda_evaluate_pairing.
 * A map of another CUDA context or device, or a cuda_context or
 * device_ordinal other than the SDK context's, fails with
 * CUGEO_GEOMETRY_CUDA_WRONG_OWNER; a map that is not device memory, a span of another
 * length, a misaligned map, nonzero flags and nonzero reserved fields fail
 * with CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_operation operation;
    cugeo_geometry_cuda_operand_order operand_order;
    uint32_t flags, reserved0;
    uint64_t pair_count;
    const uint64_t* point_rows;
    const uint64_t* region_rows;
    uint64_t point_rows_bytes, region_rows_bytes;
    CUcontext cuda_context;
    CUstream producer_stream;
    int32_t device_ordinal;
    uint32_t reserved1;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_pairing_desc;

CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_evaluate_pairing_device(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_geometry* regions,
    const cugeo_geometry_cuda_cuda_pairing_desc*, cugeo_geometry_cuda_result**, cugeo_geometry_cuda_stats*,
    cugeo_geometry_cuda_diagnostic*);

/* A topology predicate over `count` row pairs of two prepared indexes, each
 * prepared over every row of its geometry (cugeo_geometry_cuda_index_prepare; an index
 * over selected rows is CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR) of the families a region-pair
 * cursor takes: Points of either layout, LineStrings, Polygons and
 * MultiPolygons (a MultiPoint row is CUGEO_GEOMETRY_CUDA_UNSUPPORTED). left and right may
 * be one index, so a row pairs with itself. Pair i reads row left_rows[i]
 * of left and row right_rows[i] of right and decides
 * `left operation right` (CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_CONTAINS, CUGEO_GEOMETRY_CUDA_WITHIN,
 * CUGEO_GEOMETRY_CUDA_COVERS, CUGEO_GEOMETRY_CUDA_COVERED_BY or CUGEO_GEOMETRY_CUDA_TOUCHES) exactly as
 * cugeo_geometry_cuda_region_pair_request defines it: the same box test, refinement,
 * invalid-polygon construction and numeric envelope, whose refusal fails
 * the call with CUGEO_GEOMETRY_CUDA_UNSUPPORTED naming a source pair.
 *
 * The result is a context-owned CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS result of count rows:
 * NULL (value 0, valid 0) when a map entry is UINT64_MAX or either row is
 * NULL, FALSE when either row is EMPTY. When the indexes' SRIDs differ, a
 * pair of two non-NULL rows fails the call with CUGEO_GEOMETRY_CUDA_CRS_MISMATCH.
 *
 * Each map is a device span of count uint64 entries in cuda_context
 * (*_rows_bytes == 8 * count), 8-byte aligned; when count is 0 a map may be
 * null and *_rows_bytes are 0. An entry at or beyond its index's rows fails
 * the call with CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR naming the earliest such pair (its left
 * entry first), before every other failure but the span, owner and
 * descriptor checks. The call waits for producer_stream, reads the maps in
 * place, borrows them only until it returns, and blocks until the result is
 * written. A map, cuda_context or device_ordinal of another context or
 * device fails with CUGEO_GEOMETRY_CUDA_WRONG_OWNER; flags and reserved fields must be
 * zero. */
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_operation operation;
    uint32_t flags;
    uint64_t count;
    const uint64_t* left_rows;
    const uint64_t* right_rows;
    uint64_t left_rows_bytes, right_rows_bytes;
    CUcontext cuda_context;
    CUstream producer_stream;
    int32_t device_ordinal;
    uint32_t reserved0;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_region_pairs_desc;

CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_evaluate_region_pairs_device(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_index* left, cugeo_geometry_cuda_index* right,
    const cugeo_geometry_cuda_cuda_region_pairs_desc*, cugeo_geometry_cuda_result**, cugeo_geometry_cuda_stats*,
    cugeo_geometry_cuda_diagnostic*);

/* Device-resident grouped Point membership.  group_offsets has
 * group_count+1 uint64 entries, starts at zero, ends at member_count, and is
 * nondecreasing.  point_rows preserves duplicate membership and arbitrary row
 * order.  expected_point_identity binds the request to the immutable decoded
 * Point carrier.  Both spans are borrowed only until this blocking call
 * returns. */
typedef struct {
    uint32_t struct_size;
    uint32_t flags, reserved0;
    uint64_t member_count;
    const uint64_t* point_rows;
    uint64_t point_rows_bytes;
    uint64_t group_count;
    const uint64_t* group_offsets;
    uint64_t group_offsets_bytes;
    cugeo_geometry_cuda_geometry_identity expected_point_identity;
    CUcontext cuda_context;
    CUstream producer_stream;
    int32_t device_ordinal;
    uint32_t reserved1;
    uint64_t reserved[4];
} cugeo_geometry_cuda_cuda_grouped_point_rows_desc;

/* Fused ST_Area(ST_ConvexHull(ST_Collect(grouped Points))), the area of the
 * exact hull within contracts/grouped-point-hull-area.md's bound.  SQL
 * grouping and keys remain the caller's responsibility.  NULL members are
 * ignored; a group with no non-NULL member is NULL, while a present group with
 * only EMPTY Points is valid +0.  Hull membership is exact for every finite
 * coordinate, so when every member has finite XY every group is answered and
 * no area is NaN: an area is +inf only when the exact area provably exceeds
 * the largest finite binary64, never a failure.  A member naming a NONEMPTY Point with NaN or infinite X or
 * Y makes the whole call CUGEO_GEOMETRY_CUDA_UNSUPPORTED, after the descriptor checks, and
 * no group is answered; the diagnostic names its row and membership
 * position. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_compute_grouped_point_hull_areas_device(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* points,
    const cugeo_geometry_cuda_cuda_grouped_point_rows_desc*, cugeo_geometry_cuda_result**,
    cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);

/* Grouped hull vertex selection: the Point rows the grouped hull area of the
 * same request depends on, as a CUGEO_GEOMETRY_CUDA_RESULT_SELECTION (sorted unique row IDs;
 * borrow with cugeo_geometry_cuda_result_borrow_rows_device).  Per group it selects each
 * strict hull vertex once (one row per distinct XY), the distinct non-EMPTY
 * members of a group with fewer than three or of a collinear group's two
 * extremes, and one EMPTY member of a group with no non-EMPTY member; it
 * never selects a NULL member.  A row in several groups is selected once.
 * With each row in one group, the grouped hull areas over any union of
 * groups' selected rows and other member rows equal, bit for bit, the areas
 * over all those groups' members, validity included, so a caller can reduce
 * members incrementally.  Validation, the non-finite refusal and memory
 * rules are those of the area call. */
CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_select_grouped_point_hull_vertices_device(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry* points,
    const cugeo_geometry_cuda_cuda_grouped_point_rows_desc*, cugeo_geometry_cuda_result**,
    cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
#ifdef __cplusplus
}
#endif
#endif
