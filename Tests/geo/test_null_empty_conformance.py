#!/usr/bin/env python3
"""Phase 3.2 — NULL/EMPTY conformance matrix for geospatial functions.

Contract (Phase 1.2 ruling, 2026-12-03):
  - NULL in -> NULL out for every geo function family. Not an error-model
    choice: plain SQL correctness. Before the toWkb null-input fix, a null
    polygon fed to ST_Buffer materialized as a ~7.6e-15-area degenerate
    geometry instead of NULL.
  - Genuine errors (invalid input, kernel failure) remain query-fatal —
    statuses aggregate to a query error (coverage in
    test_d15_isnull_constructor.py degenerate scans; not re-asserted here).
  - EMPTY is not conflated with NULL: EMPTY literals have no physical-column
    encoding, so the translator folds them to their PostGIS-fixed results
    at plan time (RelAlgTranslatorGeo.cpp is_empty_geo_literal — Phase 4.4):
    predicates FALSE except disjoint TRUE, distance NULL, ST_IsEmpty TRUE.
    EMPTY geometries produced at RUNTIME (e.g. ST_Intersection of disjoint
    polygons) use the GEOMETRYCOLLECTION EMPTY sentinel handled in toWkb.

Probe matrix: {null-input, valid-input} x {unary ctor, binary ctor, accessor,
scalar measure, predicate, distance} on both GEOMETRY(POLYGON) compressed
and uncompressed columns, plus a null POINT column (sentinel encoding).

Usage: python3 test_null_empty_conformance.py --port 16274 --heavysql <path>
"""
import argparse
import subprocess
import sys


def run_sql(hs, port, sql, db):
    r = subprocess.run(
        [hs, "-q", "-u", "admin", "-p", "HyperInteractive",
         "--port", str(port), db],
        input=sql + "\n", capture_output=True, text=True, timeout=60)
    out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
    lines = [l for l in out.splitlines() if "password" not in l.lower()]
    return "\n".join(lines).strip()


def server_alive(hs, port, db):
    try:
        return run_sql(hs, port, "SELECT 1;", db).strip().startswith("1")
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=16274)
    ap.add_argument("--heavysql", required=True)
    ap.add_argument("--db", default="heavyai")
    a = ap.parse_args()

    green = total = 0

    def probe(name, sql, expect, contains=True):
        nonlocal green, total
        total += 1
        r = run_sql(a.heavysql, a.port, sql, a.db)
        got = r.strip()
        ok = (expect in got) if contains else (got == expect)
        print(("PASS" if ok else "FAIL") + f": {name}  [{got[:70]}]")
        if ok:
            green += 1
        if not server_alive(a.heavysql, a.port, a.db):
            print("SERVER DEAD — aborting")
            sys.exit(2)

    lit = "ST_GeomFromText('POLYGON((0 0,2 0,2 2,0 2,0 0))', 4326)"

    for enc, enc_ddl in (("compressed", "ENCODING COMPRESSED(32)"),
                         ("uncompressed", "ENCODING NONE")):
        t = f"p32_{enc}"
        run_sql(a.heavysql, a.port, f"DROP TABLE IF EXISTS {t};", a.db)
        run_sql(a.heavysql, a.port,
                f"CREATE TABLE {t} (id INT, geom GEOMETRY(POLYGON,4326) {enc_ddl});",
                a.db)
        run_sql(a.heavysql, a.port,
                f"INSERT INTO {t} VALUES (1, 'POLYGON((0 0,1 0,1 1,0 1,0 0))'),"
                " (2, NULL);", a.db)

        # ---- NULL in -> NULL out: unary constructors ----
        for fn in ("ST_Buffer(geom, 0.1)", "ST_ConvexHull(geom)",
                   "ST_Centroid(geom)"):
            probe(f"{enc}-ctor-null-{fn.split('(')[0]}",
                  f"SELECT {fn} IS NULL FROM {t} WHERE id = 2;", "true")
        # ---- binary constructor ----
        probe(f"{enc}-ctor-null-intersection",
              f"SELECT ST_Intersection(geom, {lit}) IS NULL FROM {t} WHERE id = 2;",
              "true")
        # ---- scalar measures over NULL ----
        for fn in ("ST_Area(geom)", "ST_Perimeter(geom)",
                   "ST_Distance(geom, " + lit + ")"):
            probe(f"{enc}-scalar-null-{fn.split('(')[0]}",
                  f"SELECT {fn} IS NULL FROM {t} WHERE id = 2;", "true")
        # ---- predicates over NULL ----
        for fn in (f"ST_Intersects(geom, {lit})", f"ST_Contains(geom, {lit})",
                   f"ST_Within(geom, {lit})"):
            probe(f"{enc}-pred-null-{fn.split('(')[0]}",
                  f"SELECT {fn} IS NULL FROM {t} WHERE id = 2;", "true")
        # ---- valid input still produces non-null results ----
        probe(f"{enc}-valid-buffer-nonnull",
              f"SELECT ST_Buffer(geom, 0.1) IS NULL FROM {t} WHERE id = 1;", "false")
        probe(f"{enc}-valid-intersects",
              f"SELECT ST_Intersects(geom, {lit}) FROM {t} WHERE id = 1;", "true")
        # ---- filter semantics: NULL predicate filters the row (no crash) ----
        probe(f"{enc}-pred-null-filter",
              f"SELECT COUNT(*) FROM {t} WHERE ST_Intersects(geom, {lit});", "1")
        # ---- NULL geo through a native scalar op chained on a constructor ----
        probe(f"{enc}-chain-area-of-buffer-null",
              f"SELECT ST_Area(ST_Buffer(geom, 0.1)) IS NULL FROM {t} WHERE id = 2;",
              "true")
        # ---- direct projection of a null computed geometry ----
        probe(f"{enc}-project-null-buffer",
              f"SELECT ST_Buffer(geom, 0.1) FROM {t} WHERE id = 2;", "NULL")
        run_sql(a.heavysql, a.port, f"DROP TABLE IF EXISTS {t};", a.db)

    # ---- NULL POINT column (sentinel encoding, not null pointer) ----
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS p32_nullpt;", a.db)
    run_sql(a.heavysql, a.port,
            "CREATE TABLE p32_nullpt (id INT, pt GEOMETRY(POINT,4326) ENCODING COMPRESSED(32));",
            a.db)
    run_sql(a.heavysql, a.port,
            "INSERT INTO p32_nullpt VALUES (1, 'POINT(1 1)'), (2, NULL);", a.db)
    for fn in ("ST_X(pt)", "ST_Y(pt)", "ST_Distance(pt, " + lit + ")",
               "ST_Buffer(pt, 0.1)"):
        probe(f"nullpt-{fn.split('(')[0]}",
              f"SELECT {fn} IS NULL FROM p32_nullpt WHERE id = 2;", "true")
    probe("nullpt-pred-null",
          f"SELECT ST_Intersects(pt, {lit}) IS NULL FROM p32_nullpt WHERE id = 2;",
          "true")
    probe("nullpt-valid-nonnull",
          "SELECT ST_X(pt) IS NULL FROM p32_nullpt WHERE id = 1;", "false")
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS p32_nullpt;", a.db)

    # ---- EMPTY-constructible case: intersection of disjoint polygons ----
    # heavydb encodes empty intersection results as a multipolygon sentinel
    # (0.00000012345 pattern) which ST_IsEmpty / downstream ops must read as
    # EMPTY — not NULL, not garbage. (WKB.cpp GEOMETRYCOLLECTION EMPTY
    # encoding path.)
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS p32_empty;", a.db)
    run_sql(a.heavysql, a.port,
            "CREATE TABLE p32_empty (id INT, g1 GEOMETRY(POLYGON,4326), g2 GEOMETRY(POLYGON,4326));",
            a.db)
    run_sql(a.heavysql, a.port,
            "INSERT INTO p32_empty VALUES (1,"
            " 'POLYGON((0 0,1 0,1 1,0 1,0 0))',"
            " 'POLYGON((5 5,6 5,6 6,5 6,5 5))');", a.db)
    probe("empty-intersection-isempty",
          "SELECT ST_IsEmpty(ST_Intersection(g1, g2)) FROM p32_empty;", "true")
    probe("empty-intersection-notnull",
          "SELECT ST_Intersection(g1, g2) IS NULL FROM p32_empty;", "false")
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS p32_empty;", a.db)

    # ---- Phase 3.2b: boundary / hole / contains-coherence matrix ----
    # OGC/DE-9IM rulings (PostGIS oracle): boundary is not contained, but
    # intersects. contains ⟹ intersects in every semantics.
    HOLED = "'POLYGON((0 0,10 0,10 10,0 10,0 0),(4 4,6 4,6 6,4 6,4 4))'"
    SQ = "'POLYGON((0 0,10 0,10 10,0 10,0 0))'"
    # point on hole edge -> on boundary: contains F, intersects T, disjoint F
    for name, sql, expect in (
        ("hole-edge-contains",
         f"SELECT ST_Contains({HOLED},'POINT(4 5)');", "false"),
        ("hole-edge-intersects",
         f"SELECT ST_Intersects({HOLED},'POINT(4 5)');", "true"),
        ("hole-edge-disjoint",
         f"SELECT ST_Disjoint({HOLED},'POINT(4 5)');", "false"),
        ("hole-edge-within",
         f"SELECT ST_Within('POINT(4 5)',{HOLED});", "false"),
        ("hole-vertex-contains",
         f"SELECT ST_Contains({HOLED},'POINT(4 4)');", "false"),
        ("hole-vertex-intersects",
         f"SELECT ST_Intersects({HOLED},'POINT(4 4)');", "true"),
        ("shell-edge-contains",
         f"SELECT ST_Contains({SQ},'POINT(5 0)');", "false"),
        ("shell-edge-intersects",
         f"SELECT ST_Intersects({SQ},'POINT(5 0)');", "true"),
        ("shell-edge-disjoint",
         f"SELECT ST_Disjoint({SQ},'POINT(5 0)');", "false"),
        ("hole-interior-contains",
         f"SELECT ST_Contains({HOLED},'POINT(5 5)');", "false"),
        ("hole-interior-intersects",
         f"SELECT ST_Intersects({HOLED},'POINT(5 5)');", "false"),
        ("hole-interior-disjoint",
         f"SELECT ST_Disjoint({HOLED},'POINT(5 5)');", "true"),
        ("shell-ring-region-contains",
         f"SELECT ST_Contains({HOLED},'POINT(1 1)');", "true"),
        # identical / boundary-sharing polygons are contained (OGC)
        ("identical-poly-contains",
         f"SELECT ST_Contains({SQ},{SQ});", "true"),
        ("reversed-ring-contains",
         f"SELECT ST_Contains({SQ},"
         "'POLYGON((0 0,0 10,10 10,10 0,0 0))');", "true"),
        ("edge-sharing-inner-contains",
         f"SELECT ST_Contains({SQ},"
         "'POLYGON((0 0,10 0,10 5,0 5,0 0))');", "true"),
        ("strict-inner-contains",
         f"SELECT ST_Contains({SQ},"
         "'POLYGON((2 2,8 2,8 8,2 8,2 2))');", "true"),
        ("partial-outside-contains",
         f"SELECT ST_Contains({SQ},"
         "'POLYGON((5 5,15 5,15 15,5 15,5 5))');", "false"),
        ("outside-poly-contains",
         f"SELECT ST_Contains({SQ},"
         "'POLYGON((20 20,30 20,30 30,20 30,20 20))');", "false"),
        # holed container vs polygon B (hole-aware contains)
        ("holed-contains-inner-poly",
         f"SELECT ST_Contains({HOLED},"
         "'POLYGON((0 0,2 0,2 2,0 2,0 0))');", "true"),
        ("holed-contains-poly-in-hole",
         f"SELECT ST_Contains({HOLED},"
         "'POLYGON((4.5 4.5,5.5 4.5,5.5 5.5,4.5 5.5,4.5 4.5))');", "false"),
        ("holed-contains-poly-covering-hole",
         f"SELECT ST_Contains({HOLED},"
         "'POLYGON((3 3,7 3,7 7,3 7,3 3))');", "false"),
        # linestrings: interior-hit required for contains
        ("boundary-linestring-contains",
         f"SELECT ST_Contains({SQ},'LINESTRING(0 0,10 0)');", "false"),
        ("interior-linestring-contains",
         f"SELECT ST_Contains({SQ},'LINESTRING(0 0,5 5)');", "true"),
        ("chord-linestring-contains",
         f"SELECT ST_Contains({SQ},'LINESTRING(0 0,0 10)');", "false"),
        ("escaping-linestring-contains",
         f"SELECT ST_Contains({SQ},'LINESTRING(5 5,15 5)');", "false"),
        ("within-linestring",
         f"SELECT ST_Within('LINESTRING(0 0,5 5)',{SQ});", "true"),
        # perimeter counts all rings (PostGIS convention)
        ("perimeter-with-hole",
         f"SELECT ST_Perimeter({HOLED});", "48"),
        ("perimeter-no-hole",
         f"SELECT ST_Perimeter({SQ});", "40"),
        # distance to hole-edge point is 0 (on boundary)
        ("distance-hole-edge",
         f"SELECT ST_Distance({HOLED},'POINT(4 5)');", "0"),
    ):
        probe(name, sql, expect)

    # ---- Phase 4.1: sub-epsilon distances are exact (no snap-to-0) ----
    probe("epsilon-distance-exact",
          "SELECT ST_Distance('POINT(0 0)','POINT(0 0.000000001)');",
          "1e-09", contains=False)

    # ---- Phase 3.2c: near-boundary interior/exterior (post-epsilon-fix) ----
    # The unconditional on-segment check uses an EXACT cross==0 test, so
    # strictly-interior points near a horizontal edge are NOT snapped to
    # the boundary (a 3%-of-edge relative epsilon would swallow them).
    for name, sql, expect in (
        ("eps-in-contains",
         "SELECT ST_Contains('POLYGON((0 0,10 0,10 10,0 10,0 0))',"
         "'POINT(5 1e-9)');", "true"),
        ("eps-in-big-contains",
         "SELECT ST_Contains('POLYGON((0 0,10 0,10 10,0 10,0 0))',"
         "'POINT(5 1e-6)');", "true"),
        # a point 1e-9 outside a horizontal edge is exterior, not snapped
        ("eps-out-intersects",
         "SELECT ST_Intersects('POLYGON((0 0,10 0,10 10,0 10,0 0))',"
         "'POINT(5 -1e-9)');", "false"),
        ("eps-out-disjoint",
         "SELECT ST_Disjoint('POLYGON((0 0,10 0,10 10,0 10,0 0))',"
         "'POINT(5 -1e-9)');", "true"),
        # exactly-on-edge still detected (regression guard)
        ("on-edge-contains-exact",
         "SELECT ST_Contains('POLYGON((0 0,10 0,10 10,0 10,0 0))',"
         "'POINT(5 0)');", "false"),
        ("on-edge-intersects-exact",
         "SELECT ST_Intersects('POLYGON((0 0,10 0,10 10,0 10,0 0))',"
         "'POINT(5 0)');", "true"),
        # point 1e-9 INSIDE a slanted edge is interior (exact-sign
        # escalation, not the 3%-of-edge crossing-branch snap)
        ("tri-hyp-eps-in-contains",
         "SELECT ST_Contains('POLYGON((0 0,10 0,5 10,0 0))',"
         "'POINT(2.5 4.999999999)');", "true"),
        # point 1e-9 OUTSIDE a slanted edge: not on boundary
        ("tri-hyp-eps-out-intersects",
         "SELECT ST_Intersects('POLYGON((0 0,10 0,5 10,0 0))',"
         "'POINT(2.5 5.000000001)');", "false"),
        ("tri-hyp-eps-out-disjoint",
         "SELECT ST_Disjoint('POLYGON((0 0,10 0,5 10,0 0))',"
         "'POINT(2.5 5.000000001)');", "true"),
        # interior point adjacent to a vertex is still interior
        ("near-vertex-in-contains",
         "SELECT ST_Contains('POLYGON((0 0,10 0,10 10,0 10,0 0))',"
         "'POINT(1e-9 1e-9)');", "true"),
        # fully-degenerate ring classifies as empty (PostGIS parity)
        ("deg-ring-intersects",
         "SELECT ST_Intersects('POLYGON((0 0,0 0,0 0,0 0))','POINT(0 0)');",
         "false"),
        ("deg-ring-contains",
         "SELECT ST_Contains('POLYGON((0 0,0 0,0 0,0 0))','POINT(0 0)');",
         "false"),
    ):
        probe(name, sql, expect)

    # ---- Phase 4.4: EMPTY literals fold to PostGIS-fixed results ----
    # EMPTY has no physical-column encoding; the translator folds it to
    # constants at plan time (RelAlgTranslatorGeo.cpp is_empty_geo_literal):
    # contains/intersects/within/equals = FALSE, disjoint = TRUE,
    # distance = NULL, isempty = TRUE, dwithin = FALSE.
    EP = "ST_GeomFromText('POINT EMPTY')"
    EPOLY = "ST_GeomFromText('POLYGON EMPTY')"
    PT = "ST_GeomFromText('POINT(5 5)')"
    for name, sql, expect in (
        ("empty-pt-contains",
         f"SELECT ST_Contains({SQ}, {EP});", "false"),
        ("empty-pt-within",
         f"SELECT ST_Within({EP}, {SQ});", "false"),
        ("empty-pt-intersects",
         f"SELECT ST_Intersects({SQ}, {EP});", "false"),
        ("empty-pt-disjoint",
         f"SELECT ST_Disjoint({SQ}, {EP});", "true"),
        ("empty-pt-equals",
         f"SELECT ST_Equals({SQ}, {EP});", "false"),
        ("empty-pt-distance-null",
         f"SELECT ST_Distance({SQ}, {EP}) IS NULL;", "true"),
        ("empty-poly-contains",
         f"SELECT ST_Contains({EPOLY}, {PT});", "false"),
        ("empty-poly-within",
         f"SELECT ST_Within({PT}, {EPOLY});", "false"),
        ("empty-poly-intersects",
         f"SELECT ST_Intersects({EPOLY}, {PT});", "false"),
        ("empty-poly-disjoint",
         f"SELECT ST_Disjoint({EPOLY}, {PT});", "true"),
        ("empty-poly-equals",
         f"SELECT ST_Equals({EPOLY}, {PT});", "false"),
        ("empty-poly-distance-null",
         f"SELECT ST_Distance({EPOLY}, {PT}) IS NULL;", "true"),
        # unary + ternary folds
        ("empty-isempty-true",
         f"SELECT ST_IsEmpty({EP});", "true"),
        ("nonempty-isempty-false",
         f"SELECT ST_IsEmpty({PT});", "false"),
        ("empty-dwithin-false",
         f"SELECT ST_DWithin({SQ}, {EP}, 100.0);", "false"),
        ("empty-dfullywithin-false",
         f"SELECT ST_DFullyWithin({SQ}, {EP}, 100.0);", "false"),
        # GEOS predicate fold (touches/crosses/overlaps/covers/coveredby)
        ("empty-touches-false",
         f"SELECT ST_Touches({SQ}, {EP});", "false"),
        ("empty-covers-false",
         f"SELECT ST_Covers({SQ}, {EP});", "false"),
        ("empty-coveredby-false",
         f"SELECT ST_CoveredBy({EP}, {SQ});", "false"),
        # EMPTY in unhandled contexts keeps the controlled parse error
        ("empty-bare-literal-error",
         f"SELECT {EP};", "Could not read geometry"),
    ):
        probe(name, sql, expect)

    # ---- Phase 4.2 step-4: S2 covering classification (ST_CVR_*) ----
    # Polygon literal x point predicates dispatch to covering-classified
    # kernels: point cell inside -> TRUE, boundary cell -> exact refine,
    # absent -> FALSE. Verdicts must be identical to the uncovered path —
    # these probes exercise all three classes plus the arg-swap normalizers.
    # Points must declare 4326 explicitly — a bare 'POINT(..)' literal is
    # srid 0 and fails the (pre-existing) srid-equality check upstream.
    HP = ("ST_GeomFromText('POLYGON((0 0,8 0,8 8,0 8,0 0),"
          "(3 3,5 3,5 5,3 5,3 3))', 4326)")
    def pt(x, y):
        return f"ST_GeomFromText('POINT({x} {y})', 4326)"
    for name, sql, expect in (
        ("cvr-contains-interior",
         f"SELECT ST_Contains({HP}, {pt(1, 1)});", "true"),
        ("cvr-contains-hole",
         f"SELECT ST_Contains({HP}, {pt(4, 4)});", "false"),
        ("cvr-intersects-vertex",
         f"SELECT ST_Intersects({HP}, {pt(0, 0)});", "true"),
        ("cvr-contains-edge",
         f"SELECT ST_Contains({HP}, {pt(4, 0)});", "false"),
        ("cvr-intersects-edge",
         f"SELECT ST_Intersects({HP}, {pt(4, 0)});", "true"),
        ("cvr-disjoint-far",
         f"SELECT ST_Disjoint({HP}, {pt(20, 20)});", "true"),
        # literal at arg1 (symmetric intersects -> normalized to arg0)
        ("cvr-intersects-swapped",
         f"SELECT ST_Intersects({pt(1, 1)}, {HP});", "true"),
        # Within -> Contains rewrite keeps the covering (container is arg1)
        ("cvr-within-swap",
         f"SELECT ST_Within({pt(1, 1)}, {HP});", "true"),
    ):
        probe(name, sql, expect)
    # Column x literal path: classify rows through the covering, incl. a
    # compressed point column (kernel decompresses via get_point) and a
    # NULL row (filtered, not classified).
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS p32_cvr;", a.db)
    run_sql(a.heavysql, a.port,
            "CREATE TABLE p32_cvr (id INT, pt GEOMETRY(POINT,4326)"
            " ENCODING COMPRESSED(32));", a.db)
    run_sql(a.heavysql, a.port,
            "INSERT INTO p32_cvr VALUES (1,'POINT(1 1)'),(2,'POINT(4 4)'),"
            "(3,'POINT(0 0)'),(4,'POINT(20 20)'),(5,'POINT(4 0)'),(6,NULL);",
            a.db)
    probe("cvr-col-contains-count",
          f"SELECT COUNT(*) FROM p32_cvr WHERE ST_Contains({HP}, pt);", "1")
    probe("cvr-col-intersects-count",
          f"SELECT COUNT(*) FROM p32_cvr WHERE ST_Intersects({HP}, pt);", "3")
    probe("cvr-col-disjoint-count",
          f"SELECT COUNT(*) FROM p32_cvr WHERE ST_Disjoint(pt, {HP});", "2")
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS p32_cvr;", a.db)

    # WKT-constructor alias family (PostGIS/MySQL spellings): each registered
    # name must reach the identical literal path as ST_GeomFromText —
    # parse, srid overload, geog subtype, and predicate participation
    # (col x literal also exercises the CVR covering dispatch).
    for name, sql, expect in (
        ("wkt-pointfromtext",
         "SELECT ST_Contains(ST_PolygonFromText("
         "'POLYGON((0 0,10 0,10 10,0 10,0 0))',4326),"
         " ST_PointFromText('POINT(5 5)',4326));", "true"),
        # Type-specific aliases verified via ST_Equals parity with
        # ST_GeomFromText (line/multi-type predicate combos are a
        # pre-existing engine gap, not an alias issue).
        ("wkt-linefromtext",
         "SELECT ST_Equals(ST_LineFromText('LINESTRING(0 0,10 10)',4326),"
         " ST_GeomFromText('LINESTRING(0 0,10 10)',4326));", "true"),
        ("wkt-linestringfromtext",
         "SELECT ST_Equals(ST_LineStringFromText("
         "'LINESTRING(0 0,10 10)',4326),"
         " ST_GeomFromText('LINESTRING(0 0,10 10)',4326));", "true"),
        ("wkt-mpointfromtext",
         "SELECT ST_Equals(ST_MPointFromText('MULTIPOINT(1 1,5 5)',4326),"
         " ST_GeomFromText('MULTIPOINT(1 1,5 5)',4326));", "true"),
        ("wkt-mlinefromtext",
         "SELECT ST_Equals(ST_MLineFromText("
         "'MULTILINESTRING((0 0,10 10))',4326),"
         " ST_GeomFromText('MULTILINESTRING((0 0,10 10))',4326));", "true"),
        ("wkt-multilinestringfromtext",
         "SELECT ST_Equals(ST_MultiLineStringFromText("
         "'MULTILINESTRING((0 0,10 10))',4326),"
         " ST_GeomFromText('MULTILINESTRING((0 0,10 10))',4326));", "true"),
        ("wkt-mpolyfromtext",
         "SELECT ST_Contains(ST_MPolyFromText("
         "'MULTIPOLYGON(((0 0,10 0,10 10,0 10,0 0)))',4326),"
         " ST_PointFromText('POINT(5 5)',4326));", "true"),
        ("wkt-multipolygonfromtext",
         "SELECT ST_Contains(ST_MultiPolygonFromText("
         "'MULTIPOLYGON(((0 0,10 0,10 10,0 10,0 0)))',4326),"
         " ST_PointFromText('POINT(5 5)',4326));", "true"),
        ("wkt-geometryfromtext",
         "SELECT ST_Equals(ST_GeometryFromText('POINT(1 1)',4326),"
         " ST_GeomFromText('POINT(1 1)',4326));", "true"),
        ("wkt-wkttosql",
         "SELECT ST_Equals(ST_WKTToSQL('POINT(1 1)',4326),"
         " ST_GeomFromText('POINT(1 1)',4326));", "true"),
        # Geography spelling -> GEOGRAPHY subtype, implicit-4326 geodesic:
        # 0.01 deg lon ~ 1.11 km, so DWithin is true at 2000m and false at
        # 1000m (planar degrees would answer true for both).
        ("wkt-geographyfromtext-dwithin-far",
         "SELECT ST_DWithin(ST_GeographyFromText('POINT(0 0)'),"
         " ST_GeographyFromText('POINT(0 0.01)'), 2000);", "true"),
        ("wkt-geographyfromtext-dwithin-near",
         "SELECT ST_DWithin(ST_GeographyFromText('POINT(0 0)'),"
         " ST_GeographyFromText('POINT(0 0.01)'), 1000);", "false"),
        # srid-0 default arg form
        ("wkt-pointfromtext-nosrid",
         "SELECT ST_Intersects(ST_PointFromText('POINT(0 0)'),"
         " ST_PointFromText('POINT(0 0)'));", "true"),
        # collection ctors: registered, but GEOMETRYCOLLECTION WKT fails
        # the literal parser upstream (getGeoColumns) — document the
        # controlled parse error rather than a successful parse.
        ("wkt-geomcollfromtext",
         "SELECT ST_GeomCollFromText('GEOMETRYCOLLECTION(POINT(1 1))',4326)"
         " IS NOT NULL;", "Could not read geometry from text"),
        ("wkt-geometrycollectionfromtext",
         "SELECT ST_GeometryCollectionFromText("
         "'GEOMETRYCOLLECTION(POINT(1 1))',4326) IS NOT NULL;",
         "Could not read geometry from text"),
    ):
        probe(name, sql, expect)
    # col x literal through an alias name (covering-dispatch path)
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS p32_wkta;", a.db)
    run_sql(a.heavysql, a.port,
            "CREATE TABLE p32_wkta (id INT, pt GEOMETRY(POINT,4326)"
            " ENCODING COMPRESSED(32));", a.db)
    run_sql(a.heavysql, a.port,
            "INSERT INTO p32_wkta VALUES (1,'POINT(1 1)'),(2,'POINT(20 20)');",
            a.db)
    probe("wkt-col-intersects-count",
          "SELECT COUNT(*) FROM p32_wkta WHERE ST_Intersects("
          "ST_PolygonFromText('POLYGON((0 0,8 0,8 8,0 8,0 0))',4326), pt);",
          "1")
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS p32_wkta;", a.db)

    # GEOS unary/binary constructor delegations (GeoOp enum 32-37):
    # MakeValid/UnaryUnion/LineMerge/Polygonize ride Geos_Wkb_double with a
    # dummy scalar; Snap rides Geos_Wkb_Wkb; LineInterpolatePoint rides
    # Geos_Wkb_double. Verified through deterministic predicates/accessors
    # on the constructed results.
    for name, sql, expect in (
        # srid 0 -> planar exact arithmetic (4326 takes the geodesic path).
        # Bowtie polygon -> two triangles of area 25 each, total 50.
        ("geos-makevalid-area",
         "SELECT ST_Area(ST_MakeValid(ST_GeomFromText("
         "'POLYGON((0 0,10 10,10 0,0 10,0 0))')));", "50"),
        ("geos-unaryunion",
         "SELECT ST_Area(ST_UnaryUnion(ST_GeomFromText("
         "'POLYGON((0 0,4 0,4 4,0 4,0 0))')));", "16"),
        # Two contiguous linestrings merge to one of length 20.
        ("geos-linemerge",
         "SELECT ST_Length(ST_LineMerge(ST_GeomFromText("
         "'MULTILINESTRING((0 0,10 0),(10 0,10 10))')));", "20"),
        # Closed ring linework polygonizes to area 100 (GEOS returns a
        # GEOMETRYCOLLECTION; runtime coerces to declared MULTIPOLYGON).
        ("geos-polygonize",
         "SELECT ST_Area(ST_Polygonize(ST_GeomFromText("
         "'LINESTRING(0 0,10 0,10 10,0 10,0 0)')));", "100"),
        # ST_Snap deferred: PostGIS signature is 3-arg (input, reference,
        # tolerance) needing a new Geos_Wkb_Wkb_double runtime entry.
        ("geos-snap-notyet",
         "SELECT ST_Snap(ST_GeomFromText('POINT(0 0)',4326),"
         " ST_GeomFromText('POINT(1 1)',4326), 1.0) IS NULL;",
         "No match found"),
        # srid 0 on both sides: constructed results are uncompressed,
        # compressed-4326 literals need a compression tolerance Equals can't
        # derive across the pair.
        ("geos-lineinterpolatepoint",
         "SELECT ST_Equals(ST_LineInterpolatePoint("
         "ST_GeomFromText('LINESTRING(0 0,0 10)'), 0.5),"
         " ST_GeomFromText('POINT(0 5)'));", "true"),
        # Bare NULL literal in ctor position is the engine's existing
        # controlled parse error (matches ST_ConvexHull(NULL)); typed NULL
        # propagation goes through columns instead.
        ("geos-makevalid-null",
         "SELECT ST_MakeValid(NULL) IS NULL;",
         "Geo literals must be strings"),
        # ST_Force2D is an identity passthrough over 2D storage.
        ("f2d-literal",
         "SELECT ST_Equals(ST_Force2D(ST_GeomFromText('POINT(1 1)',4326)),"
         " ST_GeomFromText('POINT(1 1)',4326));", "true"),
        # ST_Multi literal fold: single -> multi, predicate parity vs an
        # equivalent multi literal.
        ("multi-point",
         "SELECT ST_Equals(ST_Multi(ST_GeomFromText('POINT(1 1)',4326)),"
         " ST_GeomFromText('MULTIPOINT(1 1)',4326));", "true"),
        ("multi-line",
         "SELECT ST_Equals(ST_Multi(ST_GeomFromText("
         "'LINESTRING(0 0,10 10)',4326)),"
         " ST_GeomFromText('MULTILINESTRING((0 0,10 10))',4326));", "true"),
        ("multi-poly",
         "SELECT ST_Equals(ST_Multi(ST_GeomFromText("
         "'POLYGON((0 0,10 0,10 10,0 0))',4326)),"
         " ST_GeomFromText('MULTIPOLYGON(((0 0,10 0,10 10,0 0)))',4326));",
         "true"),
        # Idempotent on already-multi input.
        ("multi-idempotent",
         "SELECT ST_Equals(ST_Multi(ST_GeomFromText("
         "'MULTIPOINT(1 1,5 5)',4326)),"
         " ST_GeomFromText('MULTIPOINT(1 1,5 5)',4326));", "true"),
    ):
        probe(name, sql, expect)
    # Force2D on a column arg: predicate parity with the bare column.
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS p32_f2d;", a.db)
    run_sql(a.heavysql, a.port,
            "CREATE TABLE p32_f2d (id INT, pt GEOMETRY(POINT,4326)"
            " ENCODING COMPRESSED(32));", a.db)
    run_sql(a.heavysql, a.port,
            "INSERT INTO p32_f2d VALUES (1,'POINT(1 1)'),(2,'POINT(20 20)');",
            a.db)
    probe("f2d-col-predicate-parity",
          "SELECT COUNT(*) FROM p32_f2d WHERE ST_Intersects("
          "ST_GeomFromText('POLYGON((0 0,8 0,8 8,0 8,0 0))',4326),"
          " ST_Force2D(pt));", "1")
    # LineInterpolatePoint column arg: fraction from SQL constant.
    probe("geos-lineinterp-col",
          "SELECT COUNT(*) FROM p32_f2d WHERE ST_X("
          "ST_LineInterpolatePoint("
          "ST_GeomFromText('LINESTRING(0 0,0 10)',4326), 0.0)) = 0;", "2")
    # Column-level multi-ification is out of MVP scope: controlled
    # error, not a wrong answer.
    probe("multi-column-controlled",
          "SELECT ST_Multi(pt) FROM p32_f2d;", "not yet supported")
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS p32_f2d;", a.db)

    # Collection accessors: ST_GeometryN (1-based member extract, NULL on
    # out-of-range) and ST_CollectionExtract (typed member gather into the
    # matching multi, 1-arg default polygon). GEOS GetGeometryN returns the
    # input itself at index 0 for non-collections, matching PostGIS.
    for name, sql, expect in (
        ("geon-mpoint-first",
         "SELECT ST_Equals(ST_GeometryN(ST_GeomFromText("
         "'MULTIPOINT(1 1,5 5)'),1), ST_GeomFromText('POINT(1 1)'));",
         "true"),
        ("geon-mpoly-second-area",
         "SELECT ST_Area(ST_GeometryN(ST_GeomFromText("
         "'MULTIPOLYGON(((0 0,4 0,4 4,0 4,0 0)),"
         "((10 10,12 10,12 12,10 12,10 10)))'),2));", "4"),
        ("geon-single-self",
         "SELECT ST_Equals(ST_GeometryN(ST_GeomFromText('POINT(7 7)'),1),"
         " ST_GeomFromText('POINT(7 7)'));", "true"),
        # Out-of-range surfaces as a controlled query error (PostGIS NULL
        # is unrepresentable: computed geo can't carry null, and POINT
        # EMPTY is rejected by result materialization).
        ("geon-outofrange-error",
         "SELECT ST_GeometryN(ST_GeomFromText('MULTIPOINT(1 1)'),5);",
         "GEOS or H3 error"),
        ("geon-zero-error",
         "SELECT ST_GeometryN(ST_GeomFromText('MULTIPOINT(1 1)'),0);",
         "GEOS or H3 error"),
        # Extraction: matching multi passes through, single wraps,
        # mismatch yields the empty multi (no members -> GeometryN NULL).
        ("colex-multi-passthrough",
         "SELECT ST_Equals(ST_CollectionExtract(ST_GeomFromText("
         "'MULTIPOINT(1 1,5 5)'),1),"
         " ST_GeomFromText('MULTIPOINT(1 1,5 5)'));", "true"),
        ("colex-single-wrap",
         "SELECT ST_Equals(ST_CollectionExtract(ST_GeomFromText("
         "'LINESTRING(0 0,10 10)'),2),"
         " ST_GeomFromText('MULTILINESTRING((0 0,10 10))'));", "true"),
        # Mismatch yields an empty multi; IsEmpty is the observable
        # (NumGeometries only accepts geo columns).
        ("colex-mismatch-empty",
         "SELECT ST_IsEmpty(ST_CollectionExtract("
         "ST_GeomFromText('MULTIPOINT(1 1)'),3));", "true"),
        # 1-arg form defaults to polygon extract.
        ("colex-default-polygon",
         "SELECT ST_Area(ST_CollectionExtract("
         "ST_GeomFromText('POLYGON((0 0,4 0,4 4,0 4,0 0))')));", "16"),
    ):
        probe(name, sql, expect)
    # Column path: MULTIPOINT member extraction through a predicate.
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS p32_geon;", a.db)
    run_sql(a.heavysql, a.port,
            "CREATE TABLE p32_geon (id INT, mp GEOMETRY(MULTIPOINT,0)"
            " ENCODING NONE);", a.db)
    run_sql(a.heavysql, a.port,
            "INSERT INTO p32_geon VALUES (1,'MULTIPOINT(1 1,20 20)'),"
            " (2,'MULTIPOINT(3 3)'),(3,NULL);", a.db)
    probe("geon-col-first-member",
          "SELECT COUNT(*) FROM p32_geon WHERE ST_Equals("
          "ST_GeometryN(mp,1), ST_GeomFromText('POINT(1 1)',0));", "1")
    # Out-of-range on a column row raises a query error for the whole
    # query — PostGIS would return NULL for that row and filter it, but
    # computed geo can't carry NULL (documented divergence).
    probe("geon-col-outofrange-error",
          "SELECT COUNT(*) FROM p32_geon WHERE ST_Equals("
          "ST_GeometryN(mp,2), ST_GeomFromText('POINT(20 20)',0));",
          "GEOS or H3 error")
    # IS NULL over computed geo constant-folds false (documented engine
    # contract) — even the NULL-input row yields no match.
    probe("geon-col-isnull-folds-false",
          "SELECT COUNT(*) FROM p32_geon WHERE ST_GeometryN(mp,1)"
          " IS NULL;", "0")
    # Bare projection of _double-ABI point/polygon results: fromWkb
    # honors the declared type (previously forced a polygon stand-in).
    probe("geon-projection-point",
          "SELECT ST_GeometryN(ST_GeomFromText('MULTIPOINT(1 1,5 5)'),1);",
          "POINT (1 1)")
    probe("geon-projection-poly",
          "SELECT ST_GeometryN(ST_GeomFromText('MULTIPOLYGON("
          "((0 0,4 0,4 4,0 4,0 0)),((10 10,12 10,12 12,10 12,10 10)))'),1);",
          "POLYGON")
    probe("lineinterp-projection-point",
          "SELECT ST_LineInterpolatePoint(ST_GeomFromText("
          "'LINESTRING(0 0,10 10)'),0.5);", "POINT (5 5)")
    probe("colex-projection-multi",
          "SELECT ST_CollectionExtract(ST_GeomFromText("
          "'MULTIPOINT(1 1,5 5)'),1);", "MULTIPOINT")
    probe("colex-col-wrap",
          "SELECT COUNT(*) FROM p32_geon WHERE ST_Equals("
          "ST_CollectionExtract(mp,1), mp);", "2")
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS p32_geon;", a.db)

    # ST_Azimuth(a,b): PostGIS contract — POINT-only, NULL on coincident
    # or NULL input, angle clockwise from +Y normalized to [0, 2*pi).
    # RA rewrite over ST_X/ST_Y: az = Atan2(dx, dy);
    # res = CASE WHEN coincident THEN NULL ELSE az - Floor(az/2pi)*2pi END.
    for name, sql, expect, exact in (
        ("az-north",
         "SELECT ST_Azimuth(ST_GeomFromText('POINT(0 0)'),"
         " ST_GeomFromText('POINT(0 10)')) = 0;", "true", True),
        ("az-east",
         "SELECT ST_Azimuth(ST_GeomFromText('POINT(0 0)'),"
         " ST_GeomFromText('POINT(10 0)'));", "1.5707963", False),
        ("az-south",
         "SELECT ST_Azimuth(ST_GeomFromText('POINT(0 0)'),"
         " ST_GeomFromText('POINT(0 -10)'));", "3.1415926", False),
        # West normalizes to +3*pi/2 (PostGIS prints 4.71), not -pi/2.
        ("az-west-normalized",
         "SELECT ST_Azimuth(ST_GeomFromText('POINT(0 0)'),"
         " ST_GeomFromText('POINT(-10 0)'));", "4.7123889", False),
        # PostGIS doc example: (25,45)->(75,100) = 42.27368900609371 deg.
        ("az-doc-example",
         "SELECT ST_Azimuth(ST_GeomFromText('POINT(25 45)'),"
         " ST_GeomFromText('POINT(75 100)'));", "0.737815", False),
        ("az-coincident-null",
         "SELECT ST_Azimuth(ST_GeomFromText('POINT(5 5)'),"
         " ST_GeomFromText('POINT(5 5)'));", "NULL", True),
        # Computed-POINT operands (constructor results) work as inputs:
        # (0,10) -> (10,20) is NE = pi/4.
        ("az-computed-arg",
         "SELECT ST_Azimuth(ST_LineInterpolatePoint("
         "ST_GeomFromText('LINESTRING(0 0,0 10)'),1.0),"
         " ST_GeomFromText('POINT(10 20)'));", "0.7853981", False),
        ("az-nonpoint-error",
         "SELECT ST_Azimuth(ST_GeomFromText('LINESTRING(0 0,1 1)'),"
         " ST_GeomFromText('POINT(1 1)'));", "only valid for point inputs", False),
        ("az-mixed-srid-error",
         "SELECT ST_Azimuth(ST_GeomFromText('POINT(0 0)',4326),"
         " ST_GeomFromText('POINT(0 10)',0));", "different SRIDs", False),
        ("az-geog-controlled",
         "SELECT ST_Azimuth(ST_GeogFromText('POINT(0 0)'),"
         " ST_GeogFromText('POINT(0 10)'));", "not yet supported", False),
        ("az-empty-null",
         "SELECT ST_Azimuth(ST_GeomFromText('POINT(0 0)'),"
         " ST_GeomFromText('POINT EMPTY'));", "NULL", True),
    ):
        probe(name, sql, expect, contains=not exact)
    # Column path: per-row azimuth, coincident/NULL rows yield NULL.
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS p32_az;", a.db)
    run_sql(a.heavysql, a.port,
            "CREATE TABLE p32_az (id INT, a GEOMETRY(POINT,0),"
            " b GEOMETRY(POINT,0) ENCODING NONE);", a.db)
    run_sql(a.heavysql, a.port,
            "INSERT INTO p32_az VALUES (1,'POINT(0 0)','POINT(0 10)'),"
            " (2,'POINT(4 4)','POINT(4 4)'),(3,'POINT(1 1)',NULL),"
            " (4,'POINT(0 0)','POINT(10 0)');", a.db)
    probe("az-col-north-zero",
          "SELECT COUNT(*) FROM p32_az WHERE ST_Azimuth(a,b) = 0;", "1")
    probe("az-col-null-count",
          "SELECT COUNT(*) FROM p32_az WHERE ST_Azimuth(a,b) IS NULL;", "2")
    probe("az-col-east",
          "SELECT COUNT(*) FROM p32_az WHERE "
          "ABS(ST_Azimuth(a,b) - 1.5707963267948966) < 0.000001;", "1")
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS p32_az;", a.db)

    # ST_Reverse(geom): PostGIS contract — returns the geometry with
    # vertex order reversed, same type. Unary _double op via GEOSReverse.
    # Vertex-order-observable checks via ST_StartPoint/ST_EndPoint/ST_X.
    # Accessor-of-computed-LINESTRING (ST_StartPoint/PointN over a ctor
    # result) crashes the server — pre-existing shared gap in the
    # accessor arg-decomposition path (ST_LineMerge affected identically).
    # Discriminate vertex order via WKT text instead.
    probe("rev-startpoint-flip",
          "SELECT ST_AsText(ST_Reverse("
          "ST_GeomFromText('LINESTRING(0 0,10 0,10 5)')));",
          "LINESTRING (10 5,10 0,0 0)", False)
    probe("rev-endpoint-flip",
          "SELECT ST_AsText(ST_Reverse("
          "ST_GeomFromText('LINESTRING(1 1,2 2,3 3)')));",
          "LINESTRING (3 3,2 2,1 1)", False)
    probe("rev-point-identity",
          "SELECT ST_Equals(ST_Reverse(ST_GeomFromText('POINT(3 4)')),"
          " ST_GeomFromText('POINT(3 4)'));", "true", False)
    probe("rev-bare-projection",
          "SELECT ST_Reverse(ST_GeomFromText('LINESTRING(1 1,2 2)'));",
          "LINESTRING")
    # Column path incl. a NULL row — null input materializes empty-ish
    # (documented convention), filtered by downstream predicates.
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS p32_rev;", a.db)
    run_sql(a.heavysql, a.port,
            "CREATE TABLE p32_rev (id INT, l GEOMETRY(LINESTRING,0)"
            " ENCODING NONE);", a.db)
    run_sql(a.heavysql, a.port,
            "INSERT INTO p32_rev VALUES (1,'LINESTRING(0 0,5 5)'),"
            " (2,'LINESTRING(1 1,9 9)'),(3,NULL);", a.db)
    # Null-row safety via the predicate path (covered again directly by the
    # crash-* probes below now that the filter-position crash is fixed).
    probe("rev-col-flip-count",
          "SELECT COUNT(*) FROM p32_rev WHERE ST_Equals("
          "ST_Reverse(l), ST_GeomFromText('LINESTRING(5 5,0 0)',0));", "1")
    probe("rev-col-null-safe",
          "SELECT COUNT(*) FROM p32_rev WHERE ST_Equals("
          "ST_Reverse(l), l);", "2")
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS p32_rev;", a.db)

    # ST_LineLocatePoint(line, pt): PostGIS contract — fraction of the
    # line's 2D length [0,1] nearest the point (GEOSProjectNormalized).
    for name, sql, expect, exact in (
        ("llp-mid",
         "SELECT ST_LineLocatePoint(ST_GeomFromText("
         "'LINESTRING(0 0,0 10)'),ST_GeomFromText('POINT(0 5)'));",
         "0.5", False),
        # Off-line point projects onto the line; distance ignored.
        ("llp-offline",
         "SELECT ST_LineLocatePoint(ST_GeomFromText("
         "'LINESTRING(0 0,0 10)'),ST_GeomFromText('POINT(100 5)'));",
         "0.5", False),
        ("llp-start-clamp",
         "SELECT ST_LineLocatePoint(ST_GeomFromText("
         "'LINESTRING(0 0,0 10)'),ST_GeomFromText('POINT(0 -5)'));",
         "0", False),
        ("llp-end",
         "SELECT ST_LineLocatePoint(ST_GeomFromText("
         "'LINESTRING(0 0,0 10)'),ST_GeomFromText('POINT(0 10)'));",
         "1", False),
        # Measured along the path: midpoint of an L is at vertex (10 0).
        ("llp-along-path",
         "SELECT ST_LineLocatePoint(ST_GeomFromText("
         "'LINESTRING(0 0,10 0,10 10)'),ST_GeomFromText('POINT(10 0)'));",
         "0.5", False),
        ("llp-wrong-types-error",
         "SELECT ST_LineLocatePoint(ST_GeomFromText('POINT(0 0)'),"
         " ST_GeomFromText('LINESTRING(0 0,1 1)'));",
         "LINESTRING and POINT", False),
        ("llp-mixed-srid-error",
         "SELECT ST_LineLocatePoint(ST_GeomFromText("
         "'LINESTRING(0 0,1 1)',4326),ST_GeomFromText('POINT(0 0)',0));",
         "different SRIDs", False),
        ("llp-empty-null",
         "SELECT ST_LineLocatePoint(ST_GeomFromText("
         "'LINESTRING(0 0,0 10)'),ST_GeomFromText('POINT EMPTY'));",
         "NULL", True),
    ):
        probe(name, sql, expect, contains=not exact)
    # Round-trip vs ST_LineInterpolatePoint: locate(interpolate(f)) = f.
    probe("llp-interp-roundtrip",
          "SELECT ST_LineLocatePoint(ST_GeomFromText("
          "'LINESTRING(0 0,0 10)'),ST_LineInterpolatePoint("
          "ST_GeomFromText('LINESTRING(0 0,0 10)'),0.3));",
          "0.3")
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS p32_llp;", a.db)
    run_sql(a.heavysql, a.port,
            "CREATE TABLE p32_llp (id INT, l GEOMETRY(LINESTRING,0)"
            " ENCODING NONE);", a.db)
    run_sql(a.heavysql, a.port,
            "INSERT INTO p32_llp VALUES (1,'LINESTRING(0 0,0 10)'),"
            " (2,'LINESTRING(0 0,10 0)'),(3,NULL);", a.db)
    # POINT(0 5) projects to midline on the vertical line (0.5) and to the
    # start of the horizontal line (0.0) — only row 1 matches.
    probe("llp-col-mid",
          "SELECT COUNT(*) FROM p32_llp WHERE "
          "ABS(ST_LineLocatePoint(l,ST_GeomFromText('POINT(0 5)')) - 0.5)"
          " < 0.000001;", "1")
    # Unlike computed geo (IS NULL folds false), the scalar result carries
    # a real SQL NULL for the null input row.
    probe("llp-col-null-safe",
          "SELECT COUNT(*) FROM p32_llp WHERE "
          "ST_LineLocatePoint(l,ST_GeomFromText('POINT(0 5)')) IS NULL;", "1")
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS p32_llp;", a.db)

    # Accessor-of-computed-geometry crash regression: the spatial_type
    # accessors mixed i64 computed result sizes with i32 constants (LLVM
    # verify FATAL), and several CHECK'd for column-shaped operands.
    probe("crash-startpoint-computed",
          "SELECT ST_AsText(ST_StartPoint(ST_Reverse("
          "ST_GeomFromText('LINESTRING(0 0,5 5,10 0)'))));",
          "POINT (10 0)", False)
    probe("crash-startpoint-linemerge",
          "SELECT ST_AsText(ST_StartPoint(ST_LineMerge("
          "ST_GeomFromText('LINESTRING(0 0,5 5)'))));",
          "POINT (0 0)", False)
    probe("crash-pointn-computed",
          "SELECT ST_AsText(ST_PointN(ST_Reverse("
          "ST_GeomFromText('LINESTRING(0 0,5 5,10 0)')),2));",
          "POINT (5 5)", False)
    probe("crash-npoints-computed",
          "SELECT ST_NPoints(ST_Reverse("
          "ST_GeomFromText('LINESTRING(0 0,5 5,10 0)')));",
          "3", False)
    # ST_AsText over a null computed result: was a compile-time SEGV in
    # filter position (extractvalue on the buffer-pointer PHI), plus a
    # missing null-arg check and an uninitialized null-buffer data ptr.
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS p32_crash2;", a.db)
    run_sql(a.heavysql, a.port,
            "CREATE TABLE p32_crash2 (id INT, l GEOMETRY(LINESTRING,0)"
            " ENCODING NONE);", a.db)
    run_sql(a.heavysql, a.port,
            "INSERT INTO p32_crash2 VALUES (1,'LINESTRING(0 0,5 5)'),"
            " (2,NULL);", a.db)
    probe("crash-astext-null-proj",
          "SELECT ST_AsText(ST_Reverse(l)) FROM p32_crash2 ORDER BY id;",
          "NULL")
    probe("crash-astext-null-isnull",
          "SELECT COUNT(*) FROM p32_crash2 WHERE "
          "ST_AsText(ST_Reverse(l)) IS NULL;", "1")
    probe("crash-astext-null-eq",
          "SELECT COUNT(*) FROM p32_crash2 WHERE "
          "ST_AsText(ST_Reverse(l)) = 'LINESTRING (5 5,0 0)';", "1")
    probe("crash-astext-col-eq",
          "SELECT COUNT(*) FROM p32_crash2 WHERE ST_AsText(l) = 'x';", "0")
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS p32_crash2;", a.db)

    # Binary ST_Collect(a, b): PostGIS pairwise form — same family -> flat
    # MULTI*; mixed family -> controlled error (no GEOMETRYCOLLECTION type).
    probe("collect2-points",
          "SELECT ST_AsText(ST_Collect(ST_GeomFromText('POINT(0 0)'),"
          " ST_GeomFromText('POINT(5 5)')));",
          "MULTIPOINT (0 0,5 5)", False)
    probe("collect2-lines",
          "SELECT ST_AsText(ST_Collect(ST_GeomFromText("
          "'LINESTRING(0 0,1 1)'),ST_GeomFromText('LINESTRING(2 2,3 3)')));",
          "MULTILINESTRING ((0 0,1 1),(2 2,3 3))", False)
    probe("collect2-polys",
          "SELECT ST_AsText(ST_Collect("
          "ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 1,0 0))'),"
          " ST_GeomFromText('POLYGON((2 2,3 2,3 3,2 3,2 2))')));",
          "MULTIPOLYGON (((0 0,1 0,1 1,0 1,0 0)),((2 2,3 2,3 3,2 3,2 2)))",
          False)
    probe("collect2-multi-flattens",
          "SELECT ST_AsText(ST_Collect(ST_GeomFromText("
          "'MULTIPOINT(0 0,1 1)'),ST_GeomFromText('POINT(2 2)')));",
          "MULTIPOINT (0 0,1 1,2 2)", False)
    probe("collect2-mixed-family-error",
          "SELECT ST_Collect(ST_GeomFromText('POINT(0 0)'),"
          " ST_GeomFromText('LINESTRING(0 0,1 1)'));",
          "same geometry family")
    probe("collect2-mixed-srid-error",
          "SELECT ST_Collect(ST_GeomFromText('POINT(0 0)',4326),"
          " ST_GeomFromText('POINT(0 0)',0));",
          "matching srids")
    # ST_GeomFromText rejects EMPTY WKT upstream of ST_Collect — the
    # null-operand path is covered by collect2-col-null-safe below.
    probe("collect2-empty-wkt-rejected",
          "SELECT ST_AsText(ST_Collect(ST_GeomFromText('POINT(0 0)'),"
          " ST_GeomFromText('POINT EMPTY')));",
          "Could not read geometry from text")
    # Column path: collect of column x literal over rows
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS p32_col2;", a.db)
    run_sql(a.heavysql, a.port,
            "CREATE TABLE p32_col2 (id INT, p GEOMETRY(POINT,0)"
            " ENCODING NONE);", a.db)
    run_sql(a.heavysql, a.port,
            "INSERT INTO p32_col2 VALUES (1,'POINT(0 0)'),"
            " (2,'POINT(1 1)'),(3,NULL);", a.db)
    probe("collect2-col-filter",
          "SELECT COUNT(*) FROM p32_col2 WHERE ST_Equals("
          "ST_Collect(p, ST_GeomFromText('POINT(9 9)')),"
          " ST_GeomFromText('MULTIPOINT(0 0,9 9)',0));", "1")
    probe("collect2-col-null-safe",
          "SELECT COUNT(*) FROM p32_col2 WHERE "
          "ST_Collect(p, ST_GeomFromText('POINT(9 9)')) IS NULL;", "1")
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS p32_col2;", a.db)

    # ST_Extent aggregate: Calcite rule rewrites to MIN(xmin)/MIN(ymin)/
    # MAX(xmax)/MAX(ymax) + runtime ST_MakeEnvelope (Geos_4d). Envelope is
    # an axis-aligned POLYGON (no BOX type in heavydb).
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS p32_extent;", a.db)
    run_sql(a.heavysql, a.port,
            "CREATE TABLE p32_extent (grp INT, p GEOMETRY(POINT,0)"
            " ENCODING NONE);", a.db)
    run_sql(a.heavysql, a.port,
            "INSERT INTO p32_extent VALUES (1,'POINT(0 0)'),(1,'POINT(3 3)'),"
            " (2,'POINT(10 10)'),(2,'POINT(11 11)'),(3,'POINT(5 5)'),"
            " (3,NULL),(4,NULL);", a.db)
    probe("extent-bare",
          "SELECT ST_AsText(ST_Extent(p)) FROM p32_extent;",
          "POLYGON ((0 0,11 0,11 11,0 11,0 0))", False)
    probe("extent-grouped-g1",
          "SELECT grp, ST_AsText(ST_Extent(p)) FROM p32_extent"
          " GROUP BY grp ORDER BY grp;",
          "1|POLYGON ((0 0,3 0,3 3,0 3,0 0))")
    probe("extent-grouped-g2",
          "SELECT grp, ST_AsText(ST_Extent(p)) FROM p32_extent"
          " GROUP BY grp ORDER BY grp;",
          "2|POLYGON ((10 10,11 10,11 11,10 11,10 10))")
    probe("extent-mixed-aggs",
          "SELECT grp, COUNT(*), ST_AsText(ST_Extent(p)) FROM p32_extent"
          " GROUP BY grp ORDER BY grp;",
          "1|2|POLYGON ((0 0,3 0,3 3,0 3,0 0))")
    probe("extent-filtered",
          "SELECT ST_AsText(ST_Extent(p)) FROM p32_extent WHERE grp=2;",
          "POLYGON ((10 10,11 10,11 11,10 11,10 10))", False)
    probe("extent-all-null-group",
          "SELECT ST_Extent(p) IS NULL FROM p32_extent WHERE grp=4;",
          "true")
    # POINT nulls store clean NULL_DOUBLE coords, so grp=3 (one point +
    # one NULL) yields the point's degenerate envelope.
    probe("extent-nullrow-skipped",
          "SELECT grp, ST_AsText(ST_Extent(p)) FROM p32_extent"
          " WHERE grp=3 GROUP BY grp;",
          "3|POLYGON ((5 5,5 5,5 5,5 5,5 5))", False)
    # Divergence (documented): a stored NULL POLYGON's coord array
    # carries {NULL_ARRAY_DOUBLE, NULL_DOUBLE} sentinels. ST_XMin reads
    # the x sentinel (4.45e-308 = NULL_ARRAY_DOUBLE), which is !=
    # NULL_DOUBLE so MIN doesn't skip it -> xmin of a group containing a
    # NULL polygon collapses to the sentinel. ST_YMin's sentinel IS
    # NULL_DOUBLE and is skipped correctly. ST_Extent inherits
    # MIN(ST_XMin()) semantics; PostGIS ideal: NULL rows ignored
    # entirely. Fix in the accessor, not the rewrite — flip expected to
    # "10" when accessor nulls propagate. POINT nulls do NOT leak.
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS p32_extent_py;", a.db)
    run_sql(a.heavysql, a.port,
            "CREATE TABLE p32_extent_py (grp INT,"
            " g GEOMETRY(POLYGON,0) ENCODING NONE);", a.db)
    run_sql(a.heavysql, a.port,
            "INSERT INTO p32_extent_py VALUES"
            " (1,'POLYGON((10 10,11 10,11 11,10 11,10 10))'),(1,NULL);", a.db)
    probe("extent-nullrow-xmin-divergence",
          "SELECT MIN(ST_XMin(g)) FROM p32_extent_py WHERE grp=1;",
          "4.450147717014403e-308", False)
    probe("extent-nullrow-ymin-ok",
          "SELECT MIN(ST_YMin(g)) FROM p32_extent_py WHERE grp=1;",
          "10", False)
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS p32_extent_py;", a.db)
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS p32_extent;", a.db)

    print(f"=== {green}/{total} green ===")
    sys.exit(0 if green == total else 1)


if __name__ == "__main__":
    main()
