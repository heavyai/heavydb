# cuGeo in-process GPU bridge

Status: GPU-validated on an RTX 4090. Primary implementation:
`QueryEngine/TableFunctions/SystemFunctions/CuGeoDistanceTableFunctions.{hpp,cpp}`,
`CuGeoArrowColumn.h`, `CuGeoPackedColumn.h`; vendored SDK headers under
`include/cugeo/`.

This is the flagship workstream: plain-SQL GPU geospatial operators with no
SDK, no CUDA toolchain, and no client-side bindings. Anyone who can write SQL
gets GPU-accelerated geometry today.

## Mechanism

**Runtime, not link-time.** The bridge `dlopen`s
`libcugeo_geometry_cuda.so` at first use (`CUGEO_CUDA_LIBRARY` env
override), so heavydb ships without a hard CUDA dependency and CPU-only
builds degrade to a clean error. `CuGeoRuntime` is a process-static
singleton; SDK init failure (e.g. GPU-full on first call) latches
`ready()=false` and needs a process restart.

**Columnar, not row-wise.** cuGeo is a columnar CUDA SDK that launches
its own kernels; there is no scalar UDF seam. The integration point is
the UDTF cursor: a `CURSOR(SELECT geom ...)` column is marshalled once
per call into the SDK's admitted layout, evaluated in one device launch,
and results are exported back as output columns. All marshal/admission
cost is therefore *per-call fixed cost*, not per-row.

**Marshal path evolution (why the current design exists):**

| Gen | Path | Cost |
|---|---|---|
| G0 | `column_to_wkb` → host WKB parse → SDK | byte-write + full host parse per row |
| G1 | GeoArrow marshal → `geometry_import_arrow_device` | one marshal per column, stream-ordered import (`CUGEO_GEOARROW_BLOCKING=1` reverts to blocking) |
| G2b | **packed `CUGEOA01`/`CUGEOA02` columns** — the exec-context seam packs each cursor geo column once, TFs adopt the blob zero-copy via `GeoArrowColumn` borrowed views | zero per-TF marshal; dedup'd across repeated binds of one column (self-pairs) |
| C1 | packed blob as opt-in TF **output** (`CUGEO_PACKED_OUTPUT=1`) — chained `tf_cugeo_*` calls pass GPU-layout columns through with zero marshals in either direction | `ResultSetIteration` decodes packed rows for display/materialization at the 5 lazy-fetch sites |

The packed contract is a single contiguous buffer riding the existing
`{int8_t* flatbuffer_, int64_t num_rows_}` TF cursor ABI: 80-byte header
(magic, family, depth, row/coord counts, offset/validity/empties section
sizes) then `f64 coords | i32 offsets | validity | empties` (+ `counts`
in A02 for scalar-geo readers). Layout is documented and codified in
`CuGeoPackedColumn.h` (named header-field offsets pinned to the header
size by `static_assert`); `geoarrow_adopt` bounds-checks every declared
section against the recorded container size plus the prefix-sum
invariants, so a truncated or layout-skewed blob throws instead of
misdecoding. `CUGEO_PACKED_VERIFY=1` does a byte-exact
pack/adopt round-trip check; `CUGEO_PACKED_COLUMNS=0` force-off;
`CUGEO_INPUT_FORMAT=wkb` selects the legacy path end-to-end.

**Device memory admission control.** The SDK pre-admits working sets per
call. Budget = `CUGEO_OWNED_DEVICE_FRACTION` × free VRAM at context init
(default 0.75, measured via `cuMemGetInfo` on the primary context), or
absolute `CUGEO_OWNED_DEVICE_BYTES`. Heavyweight multipolygons
(~9 KB avg coords) run ~100–200 KB/row on-device → ~60–100k-row ceiling
on a 24 GB card. Budget is per-call admission control, not a streaming
cap: larger inputs batch by key range (`UNION ALL` over `WHERE key
BETWEEN` partitions) or sequential per-shard calls.

**NULL/EMPTY semantics.** Both stored empty encodings are detected —
zero-coord rows and the `fromWkb` sentinel `MULTIPOLYGON (((0 0,
1.2345e-7 0, 0 1.2345e-7)))` — and map to NULL (PostGIS distance-family
convention). SQL `BOOLEAN` NULL is int8 −128, not `Column<bool>`'s
sentinel +1 — the bool output column writes bytes directly for this
reason. Caveat carried from the engine: a sentinel stored in a
`COMPRESSED(32)` column quantizes past recognition, and the bridge
matches engine semantics (treated as a real degenerate polygon).

**Deployment contract.** `GDAL::init()` force-resolves
`PROJ_DATA`/`GDAL_DATA` to `<root>/ThirdParty/{proj,gdal}` where root
comes from `/proc/self/exe`. Standard installs work; loader-wrapped
instances must symlink `ThirdParty/` into the instance dir or every
SRID-4326 transform-dependent op fails `GEOS: Geo-related error` on
missing `proj.db`.

## Function surface

`tf_cugeo_*` UDTFs in `CuGeoDistanceTableFunctions.hpp`, whitelisted in
`TableFunctionsFactory.cpp` (binary_search — entries must stay
alphabetically sorted or they silently don't register):

| Family | TFs | Notes |
|---|---|---|
| geodesic distance | `geog_distance`, `geog_dwithin` | meters, Karney-class spheroid; all 6 geo families; `radius_m` arg on dwithin |
| planar predicates | `st_intersects`, `st_contains`, `st_within`, `st_covers`, `st_coveredby`, `st_touches`, `st_disjoint` | shared `evaluate_region_pairs` op enum; disjoint = NOT intersects with identical NULL masking; no GeoMultiPoint (SDK domain) |
| relate / DE-9IM | `st_equals`, `st_crosses`, `st_overlaps`, `st_relate` | matrix mode (9-char Text) + boolean-mask mode; SDK admission currently Point/Point and Point/{Polygon,MultiPolygon} — wider pairs return capability-gap, not wrong answers |
| overlay | `st_intersection`, `st_difference`, `st_union`, `st_symdifference` | geometry-out via `EXPORT_GEOARROW` → `GeoMultiPolygon`; optional `dropped_parts` |
| derive | `st_buffer` (distance + quadrant_segments), `st_unaryunion`, `st_centroid`, `st_envelope`, `st_convexhull`, `st_boundary` | buffer/unaryunion probe-validated |
| measure | `st_area`, `st_length`, `st_perimeter`, `st_npoints`, `st_geometrytype`, `st_xmin/xmax/ymin/ymax`, `st_extent` | unary scalar-out — enables `SUM(tf_cugeo_st_area(...))`-style GPU aggregation |

Predicates are **planar**: a point planar-on a segment is true even at
geodesic distance — correct, and deliberately distinct from the `geog_*`
geodesic family.

## Validation

- `Tests/geo/cugeo_oracle/` — generated probe suite vs a PostGIS 3.6
  oracle (`gen_probes.py` → `probes_*.sql`, `capture_cugeo.py`,
  `compare.py`, expected answers in `answers_*_expected.csv`). NULL-row
  and computed-empty masking verified; honest capability gaps are
  recorded, not faked.
- 33-probe derive suite (2026-12-11): buffer constructed areas exact vs
  ideal n-gon math, erosion→EMPTY collapse, multipoint merge/split,
  quadrant_segments edge cases, NaN/invalid args refused pre-flight;
  unaryunion dissolve exact.
- Two defects filed upstream into the cuGeo tracker: relate-domain
  widening and boundary-epsilon snapping.

## Initial performance — SpatialBench sf1, RTX 4090 (2026-12-11)

Apache SpatialBench sf1: `sb_trip` 6,000,000 points, `sb_zone` 156,095
multipolygons (all inputs verified valid). Wall-clock via heavysql.

Shared-GPU run (~1.4 GB free — floor, not ceiling):

| Workload | native heavydb | cuGeo TF |
|---|---|---|
| Point-in-polygon join, 156k mpoly × 6M pts | **33.5 s** (3,054,053 matches) | — (pairwise-eval today; spatial-join integration is the roadmap item) |
| Pairwise `ST_Contains`, 30k pairs | 1.1 s | **0.8 s** warm (1.6 s cold) |
| Pairwise `ST_Contains`, 60k pairs | 2.0 s | **1.3 s** |
| `ST_Buffer` all 156k multipolys | **fails** — `GEOS: Geo-related error` on clean inputs | input ceiling under residual VRAM |
| `tf_cugeo_st_buffer`, 100-zone slice | ~2 s | **0.2 s** warm |
| `tf_cugeo_st_unaryunion`, 500-zone slice | no native equivalent | **0.4 s** |

Dedicated-GPU run (2026-12-11, evening — after the device budget moved
from a hard-coded 512 MB to ¾ of free VRAM):

| Workload | native heavydb | cuGeo TF |
|---|---|---|
| Join-cursor `tf_cugeo_st_contains`, 60k real-multipoly pairs | — | **5.3 s** (previously: 37 GB CPU fallback → host OOM) |
| Pairwise `ST_Contains`, 120k small-poly pairs | **0.34 s** | 1.1 s (fixed overhead dominates at light weights) |
| `ST_Buffer` 100 m, zones avg 559 pts (max 133k) | 13.0 s per 5k zones (`sum(ST_Area(...))` real eval) | **1.34 s per 2k zones (~3.9×)** |
| `tf_cugeo_st_unaryunion`, zones | no native equivalent | 0.74 s @1k · 3.3 s @5k · **4.2 s @60k** |
| Full 156k heavy zones in one call | — | exceeds ~18 GB budget → chunked calls (~100k-row ceiling) |

**Honest read:**

- ~0.5–0.7 s fixed cost per TF call (cursor materialization + H2D
  upload) dominates small batches. For lightweight polys, native
  row-wise GEOS is already fast and wins; cuGeo's advantage concentrates
  in **derive ops** (~4× on buffer, unaryunion where no native path
  exists) and **heavyweight geometry** where CPU cost scales with
  vertex count.
- The 512 MB budget was the wall, not the card — sizing from free VRAM
  moved ops from ~1k-poly OOM to ~60–100k rows.
- `count(<geo op>)` elides evaluation (operand-nullability codegen) —
  honest native timing needs a value-dependent aggregate like
  `sum(ST_Area(...))`.
- Robustness is part of the win, not just speed: native `ST_Buffer`
  errored on valid real-world multipolygons where cuGeo processed the
  identical corpus cleanly (the original failure traced to a missing
  `proj.db` in the loader-root layout — environment defect, since
  fixed).

## Operational traps (each cost a debugging cycle)

- **GPU co-tenancy**: multiple heavydb processes each reserve a large
  default buffer pool → SDK allocs fail `CUGEO_GEOMETRY_CUDA_CAPACITY`
  looking like a code bug. Test instances launch with
  `--gpu-buffer-mem-bytes 536870912`; check `fuser -v /dev/nvidia*` for
  holders first.
- **TF cursors must read physical columns** — cursors over join/derived
  subqueries materialize flatbuffer intermediates; the seam now
  GPU-codegens those, but the guard exists (`MemAvailable` error instead
  of unbounded CPU columnarization → OOM-kill).
- **heavysql quirks**: `result` is a reserved word (quote `t."result"`);
  `INSERT ... SELECT`, not `VALUES` with function args; `CAST(x AS
  DOUBLE)` for radius literals.
- MULTILINESTRING scalar-rejection lives in the translator, not the
  bridge — `tf_cugeo_*` doesn't unblock scalar `ST_*(MLS, *)`.
