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

    print(f"=== {green}/{total} green ===")
    sys.exit(0 if green == total else 1)


if __name__ == "__main__":
    main()
