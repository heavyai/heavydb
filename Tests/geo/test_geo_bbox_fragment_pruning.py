#!/usr/bin/env python3
"""Differential regression harness for geo bbox fragment pruning.

The production invariant is differential, not oracle-inherited: results with
geo bbox fragment pruning enabled must be byte-identical to results with the
feature forced off. This harness creates small fragmented geo tables, runs row-
returning bbox-predicate probes (including negative/OR controls), and writes a
canonical JSON result file. Run once against a default server and once against a
server started with --enable-geo-bbox-fragment-pruning=false, then use
--compare OFF.json ON.json.

Usage:
  python3 test_geo_bbox_fragment_pruning.py --heavysql /path/heavysql --out on.json
  python3 test_geo_bbox_fragment_pruning.py --compare off.json on.json
"""
import argparse
import json
import subprocess
import sys
import time


WINDOW_WKT = "POLYGON((28 0,32 0,32 10,28 10,28 0))"
WINDOW_CTOR = "ST_GeomFromText('" + WINDOW_WKT + "', 4326)"
POINT_CTOR = "ST_GeomFromText('POINT(30 5)', 4326)"


def run_sql(hs, port, sql, db, timeout=30):
    r = subprocess.run(
        [hs, "-q", "-u", "admin", "-p", "HyperInteractive", "--port", str(port), db],
        input=sql + "\n", capture_output=True, text=True, timeout=timeout)
    out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
    lines = [l for l in out.splitlines() if "password" not in l.lower()]
    return "\n".join(lines).strip(), r.returncode


def server_alive(hs, port, db):
    try:
        r, _ = run_sql(hs, port, "SELECT 1;", db)
        return r.strip().startswith("1")
    except Exception:
        return False


def prune_log_hits(path):
    if not path:
        return 0
    try:
        with open(path, errors="replace") as f:
            return sum(1 for line in f if "Geo bbox pruning skipping fragment" in line)
    except OSError:
        return 0


def rows_from_output(out):
    rows = []
    for line in out.splitlines():
        line = line.strip()
        if not line or line == "No rows returned.":
            continue
        try:
            rows.append(int(line.split("|")[0].strip()))
        except ValueError:
            return None
    return rows


def point_wkt(x, y):
    return "POINT(%s %s)" % (x, y)


def polygon_wkt(x, y):
    return "POLYGON((%s %s,%s %s,%s %s,%s %s,%s %s))" % (
        x - 0.2, y - 0.2, x + 0.2, y - 0.2, x + 0.2, y + 0.2,
        x - 0.2, y + 0.2, x - 0.2, y - 0.2)


def linestring_wkt(x, y):
    return "LINESTRING(%s %s,%s %s)" % (x - 0.2, y - 0.2, x + 0.2, y + 0.2)


def setup(hs, port, db):
    for table in ("bboxprune_pt", "bboxprune_poly", "bboxprune_ls", "bboxprune_boundary"):
        run_sql(hs, port, "DROP TABLE IF EXISTS %s;" % table, db)
    stmts = [
        "CREATE TABLE bboxprune_pt (id INT, pt_none GEOMETRY(POINT, 4326) ENCODING NONE, "
        "pt_comp GEOMETRY(POINT, 4326) ENCODING COMPRESSED(32)) WITH (fragment_size=2);",
        "CREATE TABLE bboxprune_poly (id INT, poly GEOMETRY(POLYGON, 4326) ENCODING NONE, "
        "poly_comp GEOMETRY(POLYGON, 4326) ENCODING COMPRESSED(32)) WITH (fragment_size=2);",
        "CREATE TABLE bboxprune_ls (id INT, ls GEOMETRY(LINESTRING, 4326) ENCODING NONE) "
        "WITH (fragment_size=2);",
        "CREATE TABLE bboxprune_boundary (id INT, poly_none GEOMETRY(POLYGON, 4326) ENCODING NONE, "
        "poly_comp GEOMETRY(POLYGON, 4326) ENCODING COMPRESSED(32)) WITH (fragment_size=2);",
    ]
    for sql in stmts:
        out, rc = run_sql(hs, port, sql, db)
        if rc != 0 or "error" in out.lower() or "exception" in out.lower():
            raise RuntimeError("DDL failed: " + sql + " -> " + out)

    centers = [0, 10, 20, 30, 40, 50, 60, 70]
    for table, kind in (("bboxprune_pt", "pt"), ("bboxprune_poly", "poly"), ("bboxprune_ls", "ls")):
        row_id = 1
        for center in centers:
            for x in (center - 0.5, center + 0.5):
                y = 5.0
                if kind == "pt":
                    w = point_wkt(x, y)
                    sql = "INSERT INTO %s VALUES (%d, '%s', '%s');" % (table, row_id, w, w)
                elif kind == "poly":
                    w = polygon_wkt(x, y)
                    sql = "INSERT INTO %s VALUES (%d, '%s', '%s');" % (table, row_id, w, w)
                else:
                    w = linestring_wkt(x, y)
                    sql = "INSERT INTO %s VALUES (%d, '%s');" % (table, row_id, w)
                out, rc = run_sql(hs, port, sql, db)
                if rc != 0 or "error" in out.lower() or "exception" in out.lower():
                    raise RuntimeError("insert failed: " + sql + " -> " + out)
                row_id += 1
        # NULL geometry row in a final fragment. NULLs must neither be lost nor emitted.
        if kind == "pt":
            sql = "INSERT INTO %s VALUES (%d, NULL, NULL);" % (table, row_id)
        elif kind == "poly":
            sql = "INSERT INTO %s VALUES (%d, NULL, NULL);" % (table, row_id)
        else:
            sql = "INSERT INTO %s VALUES (%d, NULL);" % (table, row_id)
        run_sql(hs, port, sql, db)

    # Compression-boundary oracle trap: the uncompressed polygon is just outside the
    # query window, but positive-x GEOINT truncation shifts its compressed form down
    # into the window. Bounds arrays are written from pre-compression coordinates, so
    # pruning compressed bounds without a quantization pad falsely eliminates rows.
    boundary_poly = (
        "POLYGON((32.00000001 5,32.00000006 5,32.00000006 5.00000005,"
        "32.00000001 5.00000005,32.00000001 5))")
    for row_id in (1, 2):
        sql = "INSERT INTO bboxprune_boundary VALUES (%d, '%s', '%s');" % (
            row_id, boundary_poly, boundary_poly)
        out, rc = run_sql(hs, port, sql, db)
        if rc != 0 or "error" in out.lower() or "exception" in out.lower():
            raise RuntimeError("boundary insert failed: " + sql + " -> " + out)


def probes():
    p = []
    def add(name, sql):
        p.append((name, sql))

    for col in ("pt_none", "pt_comp"):
        add(col + "-intersects-forward",
            "SELECT id FROM bboxprune_pt WHERE ST_Intersects(%s, %s) ORDER BY id;" % (col, WINDOW_CTOR))
        add(col + "-intersects-reversed",
            "SELECT id FROM bboxprune_pt WHERE ST_Intersects(%s, %s) ORDER BY id;" % (WINDOW_CTOR, col))
        add(col + "-within",
            "SELECT id FROM bboxprune_pt WHERE ST_Within(%s, %s) ORDER BY id;" % (col, WINDOW_CTOR))
        add(col + "-contains-literal",
            "SELECT id FROM bboxprune_pt WHERE ST_Contains(%s, %s) ORDER BY id;" % (WINDOW_CTOR, col))
        add(col + "-dwithin",
            "SELECT id FROM bboxprune_pt WHERE ST_DWithin(%s, %s, 3.0) ORDER BY id;" % (col, POINT_CTOR))
        add(col + "-and-conjunct",
            "SELECT id FROM bboxprune_pt WHERE id >= 0 AND ST_Intersects(%s, %s) ORDER BY id;" % (col, WINDOW_CTOR))
        add(col + "-not-control",
            "SELECT id FROM bboxprune_pt WHERE NOT ST_Intersects(%s, %s) ORDER BY id;" % (col, WINDOW_CTOR))
        add(col + "-or-control",
            "SELECT id FROM bboxprune_pt WHERE id = -1 OR ST_Intersects(%s, %s) ORDER BY id;" % (col, WINDOW_CTOR))
        add(col + "-disjoint-control",
            "SELECT id FROM bboxprune_pt WHERE ST_Disjoint(%s, %s) ORDER BY id;" % (col, WINDOW_CTOR))

    for col in ("poly", "poly_comp"):
        add(col + "-intersects",
            "SELECT id FROM bboxprune_poly WHERE ST_Intersects(%s, %s) ORDER BY id;" % (col, WINDOW_CTOR))
        add(col + "-within",
            "SELECT id FROM bboxprune_poly WHERE ST_Within(%s, %s) ORDER BY id;" % (col, WINDOW_CTOR))
        add(col + "-contains-literal",
            "SELECT id FROM bboxprune_poly WHERE ST_Contains(%s, %s) ORDER BY id;" % (WINDOW_CTOR, col))
    add("ls-intersects",
        "SELECT id FROM bboxprune_ls WHERE ST_Intersects(ls, %s) ORDER BY id;" % WINDOW_CTOR)
    add("ls-or-control",
        "SELECT id FROM bboxprune_ls WHERE id = -1 OR ST_Intersects(ls, %s) ORDER BY id;" % WINDOW_CTOR)
    add("ls-disjoint-control",
        "SELECT id FROM bboxprune_ls WHERE ST_Disjoint(ls, %s) ORDER BY id;" % WINDOW_CTOR)
    for col in ("poly_none", "poly_comp"):
        add("boundary-" + col + "-intersects",
            "SELECT id FROM bboxprune_boundary WHERE ST_Intersects(%s, %s) ORDER BY id;" % (col, WINDOW_CTOR))
    return p


def collect(args):
    if not server_alive(args.heavysql, args.port, args.db):
        raise RuntimeError("server is not live before setup")
    initial_prune_hits = prune_log_hits(args.prune_log)
    setup(args.heavysql, args.port, args.db)
    results = {}
    failures = []
    for name, sql in probes():
        started = time.perf_counter()
        out, rc = run_sql(args.heavysql, args.port, sql, args.db)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        alive = server_alive(args.heavysql, args.port, args.db)
        rows = rows_from_output(out)
        results[name] = {"rows": rows, "raw": out, "rc": rc, "alive": alive,
                         "elapsed_ms": elapsed_ms}
        positive_expected = (
            name.endswith("intersects-forward") or name.endswith("intersects-reversed") or
            name.endswith("within") or name.endswith("contains-literal") or
            name.endswith("dwithin") or name.endswith("and-conjunct") or
            name in ("poly-intersects", "poly-within", "poly-contains-literal", "poly_comp-intersects", "poly_comp-within", "poly_comp-contains-literal", "ls-intersects"))
        if not alive or rc != 0 or rows is None or (positive_expected and rows != [7, 8]):
            failures.append(name)
        if not alive:
            raise RuntimeError("server died during probe " + name)
    prune_hits = prune_log_hits(args.prune_log) - initial_prune_hits
    payload = {"results": results, "failures": failures, "prune_log_hits": prune_hits}
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    print("wrote %s: %d probes, %d collection failures, %d prune log hits" %
          (args.out, len(results), len(failures), prune_hits))
    return 1 if failures else 0


def compare(args):
    with open(args.baseline) as f:
        off = json.load(f)
    with open(args.test) as f:
        on = json.load(f)
    names = sorted(set(off["results"]) | set(on["results"]))
    mismatches = []
    collection_failures = sorted(set(off.get("failures", [])) | set(on.get("failures", [])))
    for name in names:
        a = off["results"].get(name)
        b = on["results"].get(name)
        if a is None or b is None or a.get("rows") != b.get("rows") or a.get("rc") != b.get("rc"):
            mismatches.append(name)
    off_hits = off.get("prune_log_hits", 0)
    on_hits = on.get("prune_log_hits", 0)
    print("differential: %d probes, %d mismatches, %d collection failures" %
          (len(names), len(mismatches), len(collection_failures)))
    print("pruning-evidence: off_hits=%d on_hits=%d" % (off_hits, on_hits))
    evidence_failure = args.require_pruning_evidence and not (off_hits == 0 and on_hits > 0)
    for name in mismatches[:20]:
        print("MISMATCH", name, "off=", off["results"].get(name), "on=", on["results"].get(name))
    for name in collection_failures[:20]:
        print("COLLECTION_FAILURE", name)
    if mismatches or collection_failures or evidence_failure:
        return 1
    positive = [n for n in names if n.endswith(("intersects-forward", "within", "poly-intersects", "ls-intersects"))]
    if positive:
        off_ms = sum(off["results"][n].get("elapsed_ms", 0.0) for n in positive if n in off["results"])
        on_ms = sum(on["results"][n].get("elapsed_ms", 0.0) for n in positive if n in on["results"])
        print("timing-advisory: selected positive probes off_ms=%.1f on_ms=%.1f" % (off_ms, on_ms))
    print("PASS: pruning on/off results identical")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=16274)
    ap.add_argument("--heavysql")
    ap.add_argument("--db", default="heavyai")
    ap.add_argument("--out")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--baseline")
    ap.add_argument("--test")
    ap.add_argument("--prune-log", default="/tmp/hdbtest-data/log/heavydb.INFO")
    ap.add_argument("--require-pruning-evidence", action="store_true")
    args = ap.parse_args()
    if args.compare:
        if not args.baseline or not args.test:
            ap.error("--compare requires --baseline OFF.json --test ON.json")
        return compare(args)
    if not args.heavysql or not args.out:
        ap.error("collection requires --heavysql and --out")
    return collect(args)


if __name__ == "__main__":
    sys.exit(main())
