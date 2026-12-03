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
  - EMPTY is not conflated with NULL: heavydb cannot parse EMPTY literals
    (Phase-0 capability gap), so the matrix documents the EMPTY cases that
    ARE constructible (e.g. ST_Intersection of disjoint polygons ->
    GEOMETRYCOLLECTION EMPTY sentinel encoding handled in toWkb).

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

    print(f"=== {green}/{total} green ===")
    sys.exit(0 if green == total else 1)


if __name__ == "__main__":
    main()
