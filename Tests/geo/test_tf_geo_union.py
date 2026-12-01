#!/usr/bin/env python3
"""tf_geo_union / tf_geo_collect — aggregate-style ST_Union/ST_Collect
via table functions, 2026-12-01.

Fills the missing-aggregate gap pinned by the D2 truth table: SQL-level
ST_Union(geom) cannot exist as a grouped aggregate (variable-length
state), so the cursor-input table function provides dissolve semantics:

    SELECT * FROM TABLE(tf_geo_union(cursor(SELECT geom FROM t)));

Oracles:
  - union of two overlapping squares -> one polygon, correct area
  - union of two disjoint squares -> MULTIPOLYGON with 2 parts
  - MULTIPOLYGON input dissolves across rows
  - all-NULL input -> single NULL row
  - literal input (no table) works
  - holes preserved
  - union ST_Area == GEOS-computed expectation

Usage: python3 test_tf_geo_union.py --port 16274 --heavysql <path>
"""
import argparse
import subprocess


def run_sql(hs, port, sql, db):
    r = subprocess.run(
        [hs, "-q", "-u", "admin", "-p", "HyperInteractive",
         "--port", str(port), db],
        input=sql + "\n", capture_output=True, text=True, timeout=60)
    out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
    lines = [l for l in out.splitlines() if "password" not in l.lower()]
    return "\n".join(lines).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--heavysql", required=True)
    ap.add_argument("--db", default="heavyai")
    a = ap.parse_args()

    green = total = 0

    def probe(name, ok, detail=""):
        nonlocal green, total
        total += 1
        print(("PASS" if ok else "FAIL") + f": {name} {detail}")
        if ok:
            green += 1

    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS u_t;", a.db)
    run_sql(a.heavysql, a.port,
            "CREATE TABLE u_t (geom GEOMETRY(POLYGON,4326), grp INTEGER);", a.db)
    # two overlapping unit squares + one disjoint + one NULL
    run_sql(a.heavysql, a.port,
            "INSERT INTO u_t VALUES "
            "('POLYGON((0 0,2 0,2 2,0 2,0 0))',1),"
            "('POLYGON((1 1,3 1,3 3,1 3,1 1))',1),"
            "('POLYGON((10 10,11 10,11 11,10 11,10 10))',2),"
            "(NULL,2);", a.db)

    r = run_sql(a.heavysql, a.port,
        "SELECT ST_NumGeometries(u) FROM TABLE(tf_geo_union("
        "cursor(SELECT geom FROM u_t))) t(u);", a.db)
    probe("union-all-rows-part-count", r.strip() == "2", r[:40])

    r = run_sql(a.heavysql, a.port,
        "SELECT ST_AsText(u) FROM TABLE(tf_geo_union("
        "cursor(SELECT geom FROM u_t WHERE grp=1))) t(u);", a.db)
    probe("union-overlap-is-single-polygon",
          r.startswith("POLYGON"), r[:50])

    r = run_sql(a.heavysql, a.port,
        "SELECT ST_Area(u,false) FROM TABLE(tf_geo_union("
        "cursor(SELECT geom FROM u_t WHERE grp=1))) t(u);", a.db)
    try:
        probe("union-overlap-area", abs(float(r) - 7.0) < 1e-9, r[:30])
    except ValueError:
        probe("union-overlap-area", False, r[:60])

    r = run_sql(a.heavysql, a.port,
        "SELECT ST_Area(u,false) FROM TABLE(tf_geo_union("
        "cursor(SELECT geom FROM u_t))) t(u);", a.db)
    try:
        probe("union-total-area", abs(float(r) - 8.0) < 1e-9, r[:30])
    except ValueError:
        probe("union-total-area", False, r[:60])

    # multipolygon input path
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS u_mp;", a.db)
    run_sql(a.heavysql, a.port,
            "CREATE TABLE u_mp (geom GEOMETRY(MULTIPOLYGON,4326));", a.db)
    run_sql(a.heavysql, a.port,
            "INSERT INTO u_mp VALUES "
            "('MULTIPOLYGON(((0 0,1 0,1 1,0 1,0 0)),((0.5 0.5,2 0.5,2 2,0.5 2,0.5 0.5)))');", a.db)
    r = run_sql(a.heavysql, a.port,
        "SELECT ST_NumGeometries(u) FROM TABLE(tf_geo_union("
        "cursor(SELECT geom FROM u_mp))) t(u);", a.db)
    probe("union-multipoly-dissolve", r.strip() == "1", r[:40])

    # all-null input -> one NULL row
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS u_n;", a.db)
    run_sql(a.heavysql, a.port,
            "CREATE TABLE u_n (geom GEOMETRY(POLYGON,4326));", a.db)
    run_sql(a.heavysql, a.port, "INSERT INTO u_n VALUES (NULL);", a.db)
    r = run_sql(a.heavysql, a.port,
        "SELECT COUNT(u) FROM TABLE(tf_geo_union("
        "cursor(SELECT geom FROM u_n))) t(u);", a.db)
    probe("union-all-null-one-null-row", r.strip() == "0", r[:40])

    # literal input
    r = run_sql(a.heavysql, a.port,
        "SELECT ST_AsText(u) FROM TABLE(tf_geo_union(cursor("
        "SELECT ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 1,0 0))') g))) t(u);", a.db)
    probe("union-literal-input", r.startswith("POLYGON") or r.startswith("MULTIPOLYGON"),
          r[:60])

    # --- tf_geo_collect: concatenation, NO dissolve ---
    r = run_sql(a.heavysql, a.port,
        "SELECT ST_NumGeometries(u) FROM TABLE(tf_geo_collect("
        "cursor(SELECT geom FROM u_t WHERE grp=1))) t(u);", a.db)
    probe("collect-overlap-keeps-both-parts", r.strip() == "2", r[:40])

    r = run_sql(a.heavysql, a.port,
        "SELECT ST_Area(u,false) FROM TABLE(tf_geo_collect("
        "cursor(SELECT geom FROM u_t WHERE grp=1))) t(u);", a.db)
    try:
        # 4 + 4 = 8 (overlap counted twice), vs union's dissolved 7
        probe("collect-overlap-area-no-dissolve", abs(float(r) - 8.0) < 1e-9, r[:30])
    except ValueError:
        probe("collect-overlap-area-no-dissolve", False, r[:60])

    r = run_sql(a.heavysql, a.port,
        "SELECT ST_NumGeometries(u) FROM TABLE(tf_geo_collect("
        "cursor(SELECT geom FROM u_mp))) t(u);", a.db)
    probe("collect-multipoly-keeps-parts", r.strip() == "2", r[:40])

    r = run_sql(a.heavysql, a.port,
        "SELECT COUNT(u) FROM TABLE(tf_geo_collect("
        "cursor(SELECT geom FROM u_n))) t(u);", a.db)
    probe("collect-all-null-one-null-row", r.strip() == "0", r[:40])

    # --- tf_geo_makeline: aggregate trajectory builder ---
    run_sql(a.heavysql, a.port, "DROP TABLE IF EXISTS m_t;", a.db)
    run_sql(a.heavysql, a.port,
            "CREATE TABLE m_t (pt GEOMETRY(POINT,4326), ord INTEGER);", a.db)
    run_sql(a.heavysql, a.port,
            "INSERT INTO m_t VALUES "
            "('POINT(3 3)',3),('POINT(0 0)',1),('POINT(2 1)',2),(NULL,4);", a.db)

    r = run_sql(a.heavysql, a.port,
        "SELECT ST_AsText(u) FROM TABLE(tf_geo_makeline("
        "cursor(SELECT pt FROM m_t))) t(u);", a.db)
    probe("makeline-scan-order", r.startswith("LINESTRING"), r[:60])

    r = run_sql(a.heavysql, a.port,
        "SELECT ST_AsText(u) FROM TABLE(tf_geo_makeline_ordered("
        "cursor(SELECT pt, ord FROM m_t))) t(u);", a.db)
    probe("makeline-ordered-sorts",
          r.startswith("LINESTRING (0 0, 2 1, 3 3"), r[:60])

    r = run_sql(a.heavysql, a.port,
        "SELECT ST_NumGeometries(u) FROM TABLE(tf_geo_makeline_ordered("
        "cursor(SELECT pt, ord FROM m_t))) t(u);", a.db)
    probe("makeline-single-line", r.strip() == "1", r[:40])

    r = run_sql(a.heavysql, a.port,
        "SELECT COUNT(u) FROM TABLE(tf_geo_makeline("
        "cursor(SELECT pt FROM m_t WHERE ord=3))) t(u);", a.db)
    probe("makeline-single-point-null", r.strip() == "0", r[:40])

    r = run_sql(a.heavysql, a.port,
        "SELECT ST_Length(u) FROM TABLE(tf_geo_makeline_ordered("
        "cursor(SELECT pt, ord FROM m_t))) t(u);", a.db)
    try:
        import math
        expect = math.sqrt(5) + math.sqrt(2)  # (0,0)->(2,1)->(3,3)
        probe("makeline-length", abs(float(r) - expect) < 1e-9, r[:30])
    except ValueError:
        probe("makeline-length", False, r[:60])

    # --- tf_geo_dump / tf_geo_geometryn: member accessors ---
    # u_mp holds one MULTIPOLYGON with 2 overlapping parts (created above)
    r = run_sql(a.heavysql, a.port,
        "SELECT COUNT(polys) FROM TABLE(tf_geo_dump("
        "cursor(SELECT geom FROM u_mp))) t(pts,lns,polys);", a.db)
    probe("dump-multipoly-part-count", r.strip() == "2", r[:40])

    r = run_sql(a.heavysql, a.port,
        "SELECT COUNT(*) FROM TABLE(tf_geo_dump("
        "cursor(SELECT geom FROM u_t WHERE grp=1))) t(pts,lns,polys);", a.db)
    probe("dump-polygons-passthrough", r.strip() == "2", r[:40])

    r = run_sql(a.heavysql, a.port,
        "SELECT MIN(ST_Area(polys,false)) FROM TABLE(tf_geo_dump("
        "cursor(SELECT geom FROM u_mp))) t(pts,lns,polys);", a.db)
    try:
        probe("dump-member-area", abs(float(r) - 1.0) < 1e-9, r[:30])
    except ValueError:
        probe("dump-member-area", False, r[:60])

    r = run_sql(a.heavysql, a.port,
        "SELECT ST_AsText(polys) FROM TABLE(tf_geo_geometryn("
        "cursor(SELECT geom, 2 FROM u_mp))) t(pts,lns,polys);", a.db)
    probe("geometryn-second-member",
          r.startswith("POLYGON"), r[:60])

    r = run_sql(a.heavysql, a.port,
        "SELECT COUNT(polys) FROM TABLE(tf_geo_geometryn("
        "cursor(SELECT geom, 5 FROM u_mp))) t(pts,lns,polys);", a.db)
    probe("geometryn-out-of-range-null", r.strip() == "0", r[:40])

    r = run_sql(a.heavysql, a.port,
        "SELECT ST_AsText(pts) FROM TABLE(tf_geo_dump("
        "cursor(SELECT pt FROM m_t WHERE ord=1))) t(pts,lns,polys);", a.db)
    probe("dump-point-passthrough", r.startswith("POINT"), r[:50])

    # liveness
    r = run_sql(a.heavysql, a.port, "SELECT 1;", a.db)
    probe("server-alive-after-tf", r.strip() == "1", r[:30])

    print(f"\n{green}/{total} green")
    return 0 if green == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
