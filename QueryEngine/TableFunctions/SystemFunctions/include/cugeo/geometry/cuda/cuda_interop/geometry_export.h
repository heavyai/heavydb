// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_GEOMETRY_CUDA_CUDA_INTEROP_GEOMETRY_EXPORT_H
#define CUGEO_GEOMETRY_CUDA_CUDA_INTEROP_GEOMETRY_EXPORT_H
/* Include cugeo/geometry/cuda/cuda_interop.h for the CUDA interoperability ABI. */
#include "cugeo/geometry/cuda/cuda_interop/common.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Geometry export through the Arrow C Data and C Device interfaces: the
 * reverse of cugeo_geometry_cuda_geometry_import_arrow_device. The SDK produces one Arrow
 * field and array for rows [first_row, first_row+row_count) of a geometry;
 * the consumer owns both and must call their release callbacks. The schema
 * and array release independently; the array (and each child moved out of
 * it) keeps the device storage and the context alive until it is released.
 *
 * encoding selects the output:
 *   CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB     geoarrow.wkb, large_binary ("Z"; "z" with
 *       CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS). Little-endian ISO WKB: Z/M are
 *       kept with the ISO type codes (+1000 Z, +2000 M, +3000 ZM). With
 *       CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB the rows use EWKB with Z/M in
 *       the 0x80000000/0x40000000 flags and, when the effective SRID is nonzero,
 *       the root carries 0x20000000 and the SRID; the field then has no
 *       extension type, since geoarrow.wkb is ISO WKB. With
 *       CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BIG_ENDIAN every (sub-)geometry is big-endian
 *       (XDR): byte order 0, then big-endian type words, SRID, counts and
 *       binary64 ordinates, the bytes ST_AsBinary(g, 'XDR') and
 *       ST_AsEWKB(g, 'XDR') give; the sizes and the layout are unchanged.
 *   CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW  native GeoArrow of one family, with
 *       separated float64 x, y[, z][, m] coordinates and large_list ("+L")
 *       offsets ("+l" with CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS). The type
 *       follows the (family, dimension) set of the range's present rows
 *       (EMPTY rows included; NULL rows, which the readers lay out as XY, do
 *       not count; a range without a present row, zero rows or all NULL,
 *       follows the geometry's present_family_mask and present_axes_mask
 *       (cugeo_geometry_cuda_geometry_info), Polygon XY, or Point XY for CUGEO_GEOMETRY_CUDA_POINT,
 *       when they are zero): Point for CUGEO_GEOMETRY_CUDA_POINT or for Point rows alone in the
 *       region layout; LineString, Polygon or MultiPoint alone; LineString
 *       with MultiLineString as MultiLineString; Polygon with MultiPolygon
 *       as MultiPolygon. Any other family mix, or more than
 *       one dimension, fails with CUGEO_GEOMETRY_CUDA_UNSUPPORTED (export WKB instead).
 *       A nonzero geometry_type declares the type instead, as the ISO WKB
 *       type code (family 1..6 plus 1000 for XYZ, 2000 for XYM, 3000 for
 *       XYZM): every present row must have its dimension and its family,
 *       except that a LineString row of a declared MultiLineString and a
 *       Polygon row of a declared MultiPolygon are written as one part.
 *       Any other row, and a declared type other than Point over a
 *       geometry whose kind is CUGEO_GEOMETRY_CUDA_POINT, fails with CUGEO_GEOMETRY_CUDA_UNSUPPORTED.
 *       A zero-row or all-NULL range takes the declared type. Point is one
 *       coordinate per row in either layout. A MultiPoint row's coordinates
 *       are one per member in member order: the member's vertex, or
 *       quiet-NaN ordinates in the row's dimension for an EMPTY member (a
 *       ringless part), so an EMPTY MultiPoint row writes one NaN coordinate
 *       per member and none when it has no member. An EMPTY member of a
 *       MultiLineString or MultiPolygon row is an empty list.
 *   CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKT  ISO WKT as large_utf8 ("U"; "u" with
 *       CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS), without extension metadata. EWKT
 *       uses CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKT: a nonzero identity.srid
 *       prefixes the root with "SRID=<srid>;"; XYM uses "M" after the family
 *       name and other dimensions have no qualifier. ISO uses " Z ", " M "
 *       or " ZM " for XYZ, XYM or XYZM. A Point, LineString or Polygon with
 *       no vertices, or a Multi or GeometryCollection with no members, writes
 *       its name and any qualifier followed by EMPTY. Multi rows retain EMPTY
 *       members as bare EMPTY tokens; nonempty Multi members are parenthesized
 *       except MultiPoint members in EWKT. Every GeometryCollection member,
 *       including nested and EMPTY geometries, writes its own name and any
 *       qualifier without an SRID prefix. Ordinates are space separated.
 *       Vertices, sequences and members are comma separated without spaces.
 *       decimal_digits explicitly supplies ST_AsText's maxdecimaldigits (whose
 *       SQL default is 15); 0 writes no fractional digits, and callers pass 0
 *       for a negative maxdecimaldigits. Each ordinate uses the shortest decimal
 *       digits that read back as the binary64 value, rounded half to even to at
 *       most decimal_digits places after the point, without trailing zeros, a
 *       bare point or a sign on rounded zero. Fixed notation is used when
 *       1e-8 < |value| < 1e15; otherwise the rounded mantissa is followed by
 *       "e", a sign and exponent digits without leading zeros
 *       (9.996e20 at 2 digits is "10e+20").
 *       Both zeros are "0"; nonfinite values are "NaN", "Infinity" and
 *       "-Infinity". Scan scratch is reserved for every vertex of the geometry,
 *       regardless of the exported range.
 *   CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BBOX  the per-row XY bounding box as a struct of
 *       float64 xmin, ymin, xmax, ymax (the GeoParquet 1.1 covering layout).
 *       NULL and EMPTY rows are null; the children share the struct's
 *       validity bitmap and hold +0 under null rows.
 * Every encoding makes NULL rows null. Point and Region storage export from
 * the normalized layout; WKB storage exports from certified WKB records.
 * In the normalized layout, an EMPTY row keeps its family (a Point EMPTY is
 * all-NaN ordinates), and an EMPTY Multi member is a ringless part
 * (cugeo_geometry_cuda_geometry_desc); the WKB, WKT and GeoJSON readers and native GeoArrow
 * import retain them. WKB writes a ringless MultiPoint part as a Point of quiet-NaN
 * ordinates in the row's dimension, a ringless MultiLineString part as a
 * LineString of count 0 and a ringless MultiPolygon part as a Polygon of 0
 * rings. EWKB writes every member of
 * every row, as ST_AsEWKB and geometry text output do; ISO WKB
 * writes every member of a NONEMPTY row and no member of an EMPTY Multi
 * row, as ST_AsBinary does. GEOARROW writes a ringless MultiPoint part as a
 * coordinate of quiet-NaN ordinates and any other ringless part as an empty
 * list (above); BBOX reads vertices only, which a ringless part lacks. The
 * top-level field is nullable and named "geometry" ("bbox" for BBOX, "wkt"
 * for WKT). Only the top level carries a validity bitmap, and only when it
 * has nulls; nested fields are non-nullable, except that the BBOX children
 * are nullable and share the struct's bitmap. A validity bitmap spans whole
 * 64-byte blocks, libcudf's bitmask allocation, and its bits past the last
 * row are zero.
 *
 * CUGEO_GEOMETRY_CUDA_WKB storage supports blocking and stream-ordered WKB large_binary,
 * and blocking WKT/EWKT with either text offset width. WKB export rewrites
 * complete records as ISO or EWKB, little- or big-endian, according to
 * flags, retaining all axes and coordinate bits. EWKB writes every member,
 * nested EMPTY members included. ISO WKB writes a Multi or
 * GeometryCollection, root or nested, with no nonempty leaf as its header
 * and a count of 0, as ST_AsBinary does, and every other member as stored.
 * A Point claimed NONEMPTY (wkb_nan_points) is a nonempty leaf. EWKB carries
 * the effective SRID on the root (effective_srids below). ISO schema
 * metadata is {}; the embedding caller retains/reapplies the source CRS,
 * planar-edge and unit declaration through its Arrow schema owner
 * (geometry_import.h). Wire WKB alone cannot distinguish
 * EMPTY from a NONEMPTY NaN-XY Point; the handle retains that companion fact.
 * Native GeoArrow, BBOX, ORDER_KEY and WKB with Int32 offsets from this
 * storage are CUGEO_GEOMETRY_CUDA_UNSUPPORTED. WKB accepts only EWKB and BIG_ENDIAN
 * flags; WKT accepts EWKT and INT32_OFFSETS. Stream-ordered export consumes
 * pending extraction and import facts; its outcome carries their failures. A mapped
 * extraction uses the completed source's largest row to bound payload and
 * scratch allocation. If its source is pending or has no host row-size bound
 * (normalized Region storage), export makes one stream wait and one exact
 * payload-size readback before allocation; it does not reserve the
 * physical column capacity times the logical row count.
 *
 * WKB counts are 32-bit: a row with more than UINT32_MAX members, rings or
 * vertices in one sequence fails with CUGEO_GEOMETRY_CUDA_CAPACITY, as does any WKB or WKT
 * offset past CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_PAYLOAD_LIMIT with
 * CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS.
 *
 * effective_srids is an optional device Int32 span: entry i replaces
 * identity.srid for geometry row first_row+i, at the root only. Normalized and
 * CUGEO_GEOMETRY_CUDA_WKB storage support labels in both completion modes. A nonzero
 * label adds the EWKB SRID flag and four bytes; zero omits both. Labels are
 * serialized as supplied, without normalization or coordinate transformation.
 * A present span requires WKB with CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB, four-byte
 * alignment and exactly row_count*4 bytes in this context's device storage.
 * A null pointer requires zero bytes and retains the geometry's natural labels
 * (row_srid in PER_VALUE mode, identity.srid otherwise). With zero
 * rows a nonnull aligned pointer with zero bytes is also valid and unread.
 * NULL geometry reads no label; a NULL label must already be represented by
 * NULL geometry, with no separate label validity. Before a blocking call all
 * label writes must have completed, and the span stays live and immutable
 * until return. With stream, labels follow its input-readiness and borrowed
 * lifetime rules (cuda_interop/common.h), through export completion.
 *
 * Without stream the call is blocking and synchronizes the provider stream
 * twice. The first synchronization reads back the range plan (for WKB and
 * WKT, together with the payload total from a device prefix scan over the
 * row sizes). The second drains the stream after the write pass; for BBOX it
 * also reads back the range bounds, a second scalar readback. On return
 * array->sync_event is null and the buffers are ready on every stream.
 *
 * With stream the export is stream-ordered (cuda_interop/common.h): only
 * CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB is, and another encoding fails with
 * CUGEO_GEOMETRY_CUDA_UNSUPPORTED. outcome names CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_WORDS device words
 * (cugeo_geometry_cuda_stream_outcome_word) and must be null without stream. The device
 * writes the failure word, the range's NULL row count and its payload bytes.
 * The failure word holds the import's failure for a pending geometry whose
 * import failed (geometry_import.h), and otherwise the failures the blocking
 * call raises: a WKB count above UINT32_MAX, an invalid family code and a
 * payload past CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_PAYLOAD_LIMIT with
 * CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS. When it is nonzero the buffers hold no
 * rows to read. The payload is allocated for the
 * largest WKB the geometry's counts (for a pending geometry, the bounds its
 * import sized) allow for the range, so allocation_bytes may exceed the
 * payload. Every part, ring and vertex of the geometry counts, so a strict
 * sub-range reserves the payload and ring scratch of the whole geometry: the
 * range's own counts are known only on the device. array->null_count is -1
 * and the validity bitmap is always present; array->sync_event points to an
 * event, owned by the array, that completes with the export's device work.
 * info, when not null, receives rows and the allocation; its counts and
 * type_mask are 0 and its bounds NaN. The array holds a reference to the
 * geometry, so the geometry may be released after the call; releasing the
 * array frees its storage in stream order after the export's device work
 * (cuda_interop/common.h).
 *
 * Releasing the array returns its
 * storage without waiting for, or ordering after, work on the consumer's
 * streams: work a consumer enqueued that reads the buffers must complete
 * before it calls the release callback (for example, synchronize the stream
 * that copies them out). array->device_type is ARROW_DEVICE_CUDA and
 * device_id this context's device ordinal. Output storage is charged to the
 * context's owned device budget until released. info, when not null,
 * receives the range's null and empty row counts, its observed
 * (family, dimension) set, payload bytes and bounds as specified below.
 * flags other than the four above, nonzero reserved words, a
 * geometry_type that is not 0 or a code above, a nonzero geometry_type with
 * another encoding than GEOARROW, and a nonzero decimal_digits with another
 * encoding than WKT fail with CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR; EWKB and BIG_ENDIAN
 * require WKB, and EWKT requires WKT. */
/* ORDER_KEY writes a binary "z"/"Z" array named "order_key", without
 * extension metadata. NULL rows are null. EMPTY rows have valid keys.
 * Unsigned lexicographic order, with proper prefixes first, follows the
 * pinned geometry btree comparison within one SRID, subject to the rules
 * below. Equal keys denote geometries equal under SQL `=`.
 *
 * The key is one byte (0 EMPTY, 1 nonempty), the sortable hash as big-endian
 * u64, one byte (Z << 1 | M), then the serialized v2 body. The hash is zero
 * for EMPTY. Otherwise it is the Hilbert index of the binary32 center of
 * the outward-rounded binary32 box, with SRID 3857, 3395 and 4326 adjustments.
 * A Polygon's box covers its shell. Tied bounds take the later vertex within
 * a part and the earlier part across parts, preserving the chosen zero's sign.
 *
 * The body uses little-endian u32 types and counts, Polygon u32 ring sizes
 * padded to 8 bytes, and little-endian binary64 ordinates. EMPTY Multi members
 * use zero point or line counts, or zero Polygon rings, including in an EMPTY
 * Multi row. They do not affect bounds.
 *
 * Keys place different Z/M flags before body bytes. The reference ranks body
 * prefixes first, which can cycle across XY, XYM and XYZ. NaNs in keys use
 * the device bit pattern including its sign. Host arithmetic can produce
 * different NaN bits and a different order. */
typedef uint32_t cugeo_geometry_cuda_geometry_export_encoding;
enum {
    CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB=1,
    CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW=2,
    CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BBOX=3,
    CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_ORDER_KEY=4,
    CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKT=5
};
typedef uint32_t cugeo_geometry_cuda_geometry_export_flags;
enum {
    CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB=1u << 0,
    CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS=1u << 1,
    CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BIG_ENDIAN=1u << 2,
    CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKT=1u << 3
};
/* The largest WKB or WKT payload, in bytes, an export with
 * CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS holds: the last Int32 offset. */
#define CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_PAYLOAD_LIMIT ((uint64_t)2147483647)
typedef struct {
    uint32_t struct_size;
    cugeo_geometry_cuda_geometry_export_encoding encoding;
    cugeo_geometry_cuda_geometry_export_flags flags;
    uint64_t first_row, row_count;
    uint32_t geometry_type, decimal_digits;
    CUstream stream;
    uint64_t* outcome;
    const int32_t* effective_srids;
    uint64_t effective_srids_bytes;
    uint64_t reserved[3];
} cugeo_geometry_cuda_cuda_geometry_export_desc;

/* type_mask has bit (family-1)*4+dimension set for every present (non-NULL)
 * row, EMPTY rows included: family is the WKB family code 1..7 and dimension
 * CUGEO_GEOMETRY_CUDA_XY..CUGEO_GEOMETRY_CUDA_XYZM. payload_bytes is the binary payload for WKB and ORDER_KEY, the
 * text bytes for WKT, and zero otherwise. bounds is {xmin, ymin, xmax, ymax} over the nonempty rows for
 * BBOX; it is all-NaN for other encodings and when no row is nonempty.
 * allocation_base and allocation_bytes are the device storage the array
 * holds until it is released: its one allocation, which contains every buffer
 * of the array with its alignment padding, rounded to the 256-byte slot it
 * occupies in a shared allocation page or, for an allocation of its own, to
 * the physical bytes mapped for it (null and 0 for an export with no storage).
 * The allocation_bytes of live exports add up without overlap and never
 * exceed the context's owned_device_bytes; releasing one need not lower
 * owned_device_bytes, since a page is returned only when its last slot is. */
typedef struct {
    uint32_t struct_size;
    uint32_t type_mask, reserved0;
    uint64_t rows, null_count, empty_count, payload_bytes;
    double bounds[4];
    uint64_t allocation_bytes;
    const void* allocation_base;
    uint64_t reserved[2];
} cugeo_geometry_cuda_geometry_export_info;

CUGEO_GEOMETRY_CUDA_API cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_export_arrow_device(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*, const cugeo_geometry_cuda_cuda_geometry_export_desc*,
    struct ArrowSchema* schema, struct ArrowDeviceArray* array,
    cugeo_geometry_cuda_geometry_export_info*, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
#ifdef __cplusplus
}
#endif
#endif
