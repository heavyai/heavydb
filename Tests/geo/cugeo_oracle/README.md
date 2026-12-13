# cugeo_oracle — differential oracle for the cuGeo TF bridge

PostGIS-oracle differential suite for `tf_cugeo_*` table functions
(`QueryEngine/TableFunctions/SystemFunctions/os/CuGeoDistanceTableFunctions.*`).
Reuses `../boundary_oracle/cases.jsonl` (46 WKT pairs); reference engine is
PostGIS 3.6 (utility-postgres MCP).

## Files

- `answers_postgis.csv` — raw PostGIS answers, 46 cases x 11 ops
- `answers_cugeo_expected.csv` — bridge-expected: same, except `null.*` cases
  expect NULL for every op (bridge masks EMPTY->NULL uniformly; PostGIS
  returns false per-op — documented divergence)
- `gen_probes.py` — emits `probes_<op>.sql` + `probes_all.sql` (506 probes)
- `capture_cugeo.py` — runs on the maraathi host, one heavysql call/probe
- `compare.py` — classification: match / numeric-close / divergence /
  capability-gap / both-error / server-down

## Ops under test

`st_contains st_within st_covers st_coveredby st_touches st_intersects
st_disjoint` (planar, PostGIS semantics); `st_crosses st_overlaps st_equals`
(once the RELATE TFs land — expect capability-gap until then);
`geog_distance` (WGS84 meters vs `ST_Distance(geography)`, 1e-4 rel tol).
`geog_dwithin` is `<=` on geog_distance — no separate oracle rows needed.

## Semantics contract

- `st_*` TFs are PLANAR (SDK `PROFILE_POSTGIS`), `geog_*` are WGS84 geodesic.
  A point planar-on a segment can be 84 m off the geodesic — both correct.
- NULL input -> NULL output. EMPTY input -> NULL output (bridge mask).
  Stored-COMPRESSED(32) empties lose the sentinel — engine-level limitation,
  they read back as tiny real polygons.
- `tf_cugeo_st_coveredby(a,b)` = ST_CoveredBy(a,b) = ST_Within(a,b).
- Invalid input is out of contract: `deg.*` fixtures are invalid per OGC
  SFS (collapsed ring, zero-width, zero-area, self-touching). OGC defines
  no semantics there and PostGIS's computed answers carry no authority
  (deg.point_ring: touches=TRUE while intersects=FALSE and
  disjoint=FALSE). Expected status `invalid` classifies `invalid-input`
  and is counted apart from the scored rows; refusal and computed answers
  are both acceptable outcomes.

## Running

    python3 gen_probes.py                    # emits probes_*.sql
    scp probes_all.sql capture_cugeo.py maraathi:/tmp/
    ssh tunnel 'python3 /tmp/capture_cugeo.py /tmp/probes_all.sql /tmp/cugeo_cap \
      /data/heavyai/install-cugeo-v4/bin/heavysql 17274'
    scp maraathi:/tmp/cugeo_cap/answers_cugeo.csv .
    python3 compare.py answers_cugeo_expected.csv answers_cugeo.csv

Regenerate oracle answers via utility-postgres MCP (PostGIS 3.6):
`SELECT id||'.'||op, ST_<Op>(ST_GeomFromText(a),ST_GeomFromText(b)) ...`
over a VALUES list of cases.jsonl WKTs.

## First full run (install-cugeo-v4, 2026-12-04): 341/506 green

- 301 match + 40 numeric-close; 147 capability-gap — 138 are the 3
  unshipped RELATE TFs (46 x st_crosses/overlaps/equals), 9 real SDK
  refusals: `deg.point_ring` (all ops) "invalid ring: too few [verts]" and
  `deg.selftouch.geog_distance` status 15 "requires further numerical
  refinement" — named refusal classes, correct behavior.
- 18 divergences, one coherent class: **boundary-epsilon snapping**.
  cuGeo classifies eps-offset points as ON the boundary: eps_in→
  touches+!contains, eps_out→intersects+touches, near_vertex_in→touches,
  tri.hyp_eps_in→disjoint(!inside), tri.on_hyp→**disjoint** for an
  exactly-on-hypotenuse point. PostGIS and the exact answer disagree —
  candidate SDK finding under cuGeo's exact-predicates doctrine
  (investigate: point-vs-edge exactness/tolerance in region_pairs).
- `hole.in_hole.geog_distance`: 110898.66 vs 110513.98 m (0.35%) —
  nearest-point-on-hole-edge discrepancy vs PostGIS geography; needs
  investigation (bridge WKB, hole handling, or SDK distance choice).
- `pip.eps_out.geog_distance` 0.000111 vs 0: consistent with the snapping
  class (sees it as on-boundary).

## Second full run (install-cugeo-v7, 2026-12-04): 403/624 green

Phase A of CUGEO_RELATE_MEGAPLAN landed: `tf_cugeo_st_equals` (Point/Point,
boolean-mode mask `T*F**FFF*`) and `tf_cugeo_st_relate` (matrix -> Text).
Six supplementary cases (`cases_extra.jsonl`) cover the admitted domain:
Point/Point, Point/MultiPoint (not instantiated — capability gap),
Line/Line and ring-rotated Poly/Poly (capability gap until Phase B).

- 357 match + 46 numeric-close; 197 capability-gap: crosses/overlaps TFs
  still unshipped, equals/relate on non-admitted family pairs (correct
  signature refusal), MultiPoint (not instantiated), deg.* refusals.
- `st_equals`: `pt.equal`->TRUE, `pt.distinct`->FALSE — matches PostGIS.
- `st_relate` on admitted pairs: exact matrices, e.g. `pt.equal`->`0FFFFFFF2`,
  `pt.distinct`->`FF0FFF0F2`; new outputs confirm the snapping class in
  matrix form — `tri.on_hyp` returns `FF2FF10F2` (disjoint) where the point
  is exactly on edge y=2x in binary64; `pip.eps_*` rows return `FF20F1FF2`
  (boundary snap) for both sides of the edge; `tri.hyp_eps_in` and
  `deg.zero_width` return `FF2FF10F2` exterior.
  Filed upstream as cugeo-geometry tracker issue #2 (type::bug, ready).
- `hole.in_hole.geog_distance` 0.35% deviation persists.
- Gotcha: relate needs `DERIVE_INTERSECTS_OPERAND` after WKB decode — the
  SDK wants "completed normalized storage" (status 5 without it). Text
  outputs need `set_output_item_values_total_number` before
  `set_output_row_size`. Column is named `relate`, not `result`.
- Deploy note: maraathi port 17274 + shared data dir now belong to other
  sessions; bridge instance runs on 17374/17376/17378/17379 with its own
  data dir /tmp/cugeo-bridge-data-v5.

## hole.in_hole.geog_distance reclassified (2026-12-04) — reference defect

PostGIS geography distance from `POINT(5 5)` to the hole's closed ring
returns 110898.66 m — larger than its own distance to the contained bottom
edge `LINESTRING(4 4,6 4)` = 110513.98 m. The ring contains that edge, so
the true minimum is 110513.98 — which is exactly what cuGeo returns
(110513.9783900112). PostGIS's circ-tree geography distance overshoots on
multi-segment rings enclosing the query point; expected updated to the exact
value (PostGIS's per-edge answer), flips divergence → match. Cross-checks:
(5,5)→(5,4) meridional = 110581.14 (both engines), edge distances
right/left 110898.66, top 110684.84 — PostGIS's ring answer matches its
side-edge answers, not the minimum.

## Third full run (install-cugeo-v9, 2026-12-05): 498/624 green

`st_crosses`/`st_overlaps` shipped over the admitted relate domain and
`st_equals` widened from P/P to the full domain — correct PostGIS answers
(crosses/overlaps are defined-FALSE on Point/Point and Point/polygonal;
equals(poly,pt) FALSE). Fixes ~95 signature-refusal gaps.

- **Crosses masks are operand-order-dependent**: `T*T******` for
  lower→higher dimension, `T**T*****` for higher→lower — a `poly,pt`
  instantiation passed the wrong mask as TRUE for inside points (caught by
  the suite on first run). `relate_crosses_mask<TL>()` dispatches on the
  left family. Equals and overlaps masks are symmetric — safe.
- `hole.in_hole.geog_distance` reclassified a REFERENCE DEFECT: PostGIS's
  circ-tree geography distance to a closed ring overshoots (110898 vs its
  own 110513 per-edge answer); cuGeo returns the true minimum. Expected
  updated to the exact value.
- Remaining 23 divergences = the boundary-epsilon snapping class only
  (cugeo issue #2). Remaining 103 capability-gaps: Line/poly-poly/
  MultiPoint relate-domain pairs (Phase B) + honest deg.* refusals.

## Fourth full run (install-cugeo-v10, 2026-12-05): 502/624 green

Phase B tier 1 integrated end-to-end: cugeo-geometry agent/1
(commit 31579b76) widened `selected-relate` admission to Point/LineString,
deployed as a private lib copy at `/data/heavyai/cugeo-wt1-lib/` via
`run-cugeo-bridge-wt1.sh` (CUGEO_CUDA_LIBRARY override — the shared SDK
lib is untouched). Bridge instantiations widened: Point↔Line positions in
all four relate TFs.

- `st_relate` on Line/Point returns PostGIS-exact matrices including the
  boundary-dim cells (on-interior `0F1FF0FF2`, on-endpoint `FF10F0FF2`,
  disjoint `FF1FF00F2`). `dist.point_slant` rows flipped gap → match.
- Zero new divergences: the 23 remaining are still the boundary-epsilon
  class only. PostGIS defines crosses FALSE for every Point/Line pair
  (a point has no "some but not all interior" against a line), so the
  operand-order masks stay correct on the new domain.
- Remaining 99 gaps: poly/poly relate (~36, cugeo issue #3), poly/line
  (~20, issue #5), line/line (issue #4), MultiPoint family (SDK excludes
  family 4 everywhere), deg.* honest refusals.

## Fifth full run (install-cugeo-v11, 2026-12-05): 546/624 green

Phase B tier 2 integrated: cugeo-geometry agent/3 (commit 4341e40d)
lands areal x areal relate (GEOS RelateNG RelateNode port). Deployed via
`/data/heavyai/cugeo-wt3-lib/` + `run-cugeo-bridge-wt1.sh` variant.
Bridge gained TL/TR=[GeoPolygon, GeoMultiPolygon] instantiations on all
four relate TFs plus kCugeoRelateCrossesNever (PostGIS defines no cross
for same-dim A x A — all-F mask; commit 12904d0a37).

- 500 match + 46 numeric-close. All pp.* rows green: every areal relate
  matrix PostGIS-exact incl. boundary-dim cells (edge_share FF2F11212,
  corner_touch FF2F01212, contained 212FF1FF2, ring-rotation equals
  2FFF1FFF2); equals/overlaps/crosses masks all correct.
- Divergences 23 -> 24 count is a recount artifact — the set is
  unchanged, all boundary-epsilon class (cugeo issue #2).
- Remaining 56 gaps: ls.* poly/line relate (~20, issue #5), MultiPoint
  family (~22, SDK excludes family 4), deg.* honest refusals (~13),
  null.* computed-empty (~1).
- Contention note: maraathi GPU co-tenancy (~3.8GiB free) makes
  region-pairs build-scratch OOM transiently mid-capture — polluted runs
  read as inflated capability-gaps. This capture ran clean in a quiet
  window; earlier partials kept as answers_cugeo_v11*.csv.

## Sixth full run (install-cugeo-v11 + fixture-fed probes, 2026-12-05):
## 569/624 green — the "boundary-epsilon defect" was a suite artifact

cugeo issue #2 closed with a surprising verdict (agent/2, commit
7b5a43b): the SDK has classified edge-adjacent points with the exact
integer predicate since the initial commit — the 24 divergences were
never an upstream defect. Root cause found downstream: **heavydb geo
literals materialize through COMPRESSED(32) geo storage** —
`ST_GeomFromText('POINT(2.5 5)')` yields `2.49999993597157 4.99999999767169`
(moves the point off the exact y=2x edge) and `POINT(5 1e-9)` yields
`y=0.0` (erases the epsilon offset entirely). PostGIS's oracle answers
were computed on true binary64; cuGeo correctly classified the quantized
coordinates it actually received.

Suite restructured to feed exact inputs:

- `gen_probes.py` now emits `fixtures/cugeo_fx_<atype>_<btype>.csv`
  (9 tables by operand-type pair) + `setup_fixtures.sql` — COPY of CSV
  preserves exact doubles into `GEOMETRY(...,4326) ENCODING NONE`
  columns (verified: `POINT(5 1e-9)` round-trips losslessly).
- Probes select their row: `CURSOR(SELECT a, b FROM
  cugeo_fx_polygon_point WHERE k='<case>')`.
- `capture_cugeo.py` runs setup_fixtures.sql before the probes.
- `null.*` cases keep literals — every op on an EMPTY operand is
  NULL/FALSE regardless of the other side's precision.
- `geog_distance` keeps literals — 1e-7-relative quantization noise is
  far inside the numeric-close tolerance at suite distances.

Result: divergences 24 -> 0. The single residual,
`deg.zero_width.st_relate`, is a GEOS-version reference difference —
our oracle PostGIS 3.6.4/GEOS 3.11.1 returns `FFF0FFFF2` for the
collapsed-polygon case while GEOS 3.14.1 (upstream's pin) returns
`FF20F1FF2`; cuGeo matches the newer reference and the expected row now
records that value. Remaining 56 capability-gaps: ls.* (~20, issue #5),
MultiPoint (~22, SDK excludes family 4), deg.* refusals (~14).

## Seventh full run (install-cugeo-v13, 2026-12-05): 585/624 green —
## line/polygonal relate + a found mask-semantics defect

Two changes stack here. cugeo issue #5 (agent/5, commit 3af785d) admitted
LineString/polygonal pairs to selected relate upstream; the bridge hpp
widened all four relate TFs to LxA and AxL and the crosses mask now reads
both operand families (left-line LowHigh, left-area HighLow, same-dim
never).

The v12 capture then exposed a real bridge defect:
`ls.line_crosses.st_overlaps` returned TRUE against PostGIS FALSE —
PostGIS st_overlaps requires equal dimensions, but the raw `T*T***T**`
mask matched the crossing matrix `1F20F1102`. Fix: `relate_overlaps_mask`
dispatches on both families; mixed-dim pairs take the never-mask
(kCugeoRelateCrossesNever renamed kCugeoRelateNever for reuse).

Result: 537 match + 47 numeric-close, zero divergences. Remaining 40
capability-gaps: MultiPoint rows (~22, cugeo issue #6), ls.cross.* (4,
line/line issue #4), deg.* refusals (~14).

## Unary surface suite (2026-12-12, build-derivecuda)

`gen_unary_probes.py` + `cases_unary.jsonl` cover the 14 unary TFs —
MEASURE_* (area, perimeter, length, npoints, xmin..ymax, geometrytype) and
DERIVE_* (centroid, envelope, convexhull, boundary, unaryunion). Per-family
fixture tables `cugeo_fx_u_<family>` (GEOMETRY cols are typed). Expected
answers are PostGIS 3.6 reference values embedded in the generator.

    python3 capture_cugeo.py /tmp/unary_suite/probes_unary.sql /tmp/unary_cap \
      <heavysql> 18674
    python3 compare.py answers_unary_expected.csv /tmp/unary_cap/answers_cugeo.csv

First run: **58 match / 26 formatting-divergence / 3 authored gaps**.
"Divergence" rows are all output-format equivalents: heavydb renders
`POINT (x y)` (space), derives wrap to `MULTI*` (output contract is
GeoMultiPolygon/GeoMultiLineString), vertex and ring order differ, decimal
formatting differs — every value is geometrically identical to PostGIS.

### SDK contract quirks discovered (keep!)

- DERIVE flags are per-op validated: `EMPTY_AS_NULL` is legal ONLY for
  CENTROID; every other derive op must pass `flags=0` (SDK rejects with
  "unknown geometry derivation flags or reserved field").
- MEASURE flags: `OMIT_RING_CLOSURES` only for NPOINTS; we pass 0.
- BOUNDARY output is WKB-stored → GeoArrow export is refused
  ("unsupported encoding or flags for WKB storage"). The TF exports WKT
  (root node IS the utf8 column — buffers {validity, offsets, payload})
  and parses on host.
- `st_convexhull` TL is polygonal-only — a line/point hull cannot fill
  the GeoMultiPolygon output contract.
- `st_envelope` not probed on POINT (degenerate → POINT, outside contract).
