#!/usr/bin/env python3
"""D9 malformed render_vega regression harness, 2026-12-01.

Historical defect: malformed render_vega specs could SIGABRT heavydb via
raw CHECK() aborts in the render parse path (proven: data elements with
inline \"values\" crashed VegaParser.cpp:200 CHECK(data_table_json)).

This harness renders a battery of specs through renderprobe (thrift
RenderVega) and asserts:
  - the known-good baseline still renders a PNG
  - every malformed spec returns a controlled error (TDBException),
    never kills the server — liveness re-probed after EVERY spec

The table is self-created (d9_t, two DOUBLE columns) so the harness is
host-agnostic. Pre-D9-fix binary: the inline-values spec SIGABRTs the
server (harness goes RED + every later probe fails on connect).

Usage:
  python3 test_d9_render_vega_malformed.py \
      --backend http://localhost:6478/thrift \
      --heavysql /path/to/heavysql --port 6474 \
      --renderprobe /tmp/renderprobe
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

GOOD_SQL = "SELECT x AS x, y AS y FROM d9_t"
BASE_SCALES = [
    {"name": "x", "type": "linear", "domain": [0, 100], "range": "width"},
    {"name": "y", "type": "linear", "domain": [0, 100], "range": "height"},
]
BASE_POINTS_MARK = {
    "type": "points",
    "from": {"data": "d"},
    "properties": {
        "x": {"scale": "x", "field": "x"},
        "y": {"scale": "y", "field": "y"},
        "size": 2,
        "fillColor": "#38d6bd",
        "strokeColor": "#38d6bd",
        "strokeWidth": 0,
        "shape": "circle",
    },
}


def spec(**over):
    s = {
        "width": 480,
        "height": 270,
        "data": [{"name": "d", "sql": GOOD_SQL}],
        "scales": BASE_SCALES,
        "marks": [BASE_POINTS_MARK],
    }
    s.update(over)
    return s


# name -> (spec_obj_or_raw_string, expect) where expect in
#   {"render", "error"}  — every spec must leave the server alive either way
CASES = [
    ("baseline-good", spec(), "render"),
    # the proven SIGABRT: embedded (non-SQL) data source
    ("inline-values-crash", spec(data=[
        {"name": "d", "values": [{"x": 10, "y": 10}, {"x": 20, "y": 20}]}]), "error"),
    ("bad-mark-type", spec(marks=[{**BASE_POINTS_MARK, "type": "poly"}]), "error"),
    ("polys-over-scalar", spec(marks=[{
        "type": "polys", "from": {"data": "d"},
        "properties": {"x": {"scale": "x", "field": "x"},
                       "y": {"scale": "y", "field": "y"},
                       "fillColor": "#38d6bd"}}]), "error"),
    ("missing-data-ref", spec(marks=[{
        **BASE_POINTS_MARK, "from": {"data": "nope"}}]), "error"),
    ("bad-sql-table", spec(data=[
        {"name": "d", "sql": "SELECT x, y FROM no_such_table"}]), "error"),
    ("zero-dims", spec(width=0, height=0), "error"),
    ("huge-dims", spec(width=100000, height=100000), "error"),
    # scale-domain malformed shapes
    ("range-not-array", spec(scales=[
        {"name": "c", "type": "quantize", "domain": [0, 10],
         "range": "notanarray"},
        *BASE_SCALES]), "error"),
    # data format edge cases
    ("line-format-unknown", spec(data=[
        {"name": "d", "format": {"type": "bogus"}, "sql": GOOD_SQL}]), "error"),
    # raw broken JSON
    ("json-syntax-broken", '{"width": 480, "data": [', "error"),
    # no data elements at all
    ("no-data", {"width": 480, "height": 270, "scales": BASE_SCALES,
                 "marks": [BASE_POINTS_MARK]}, "error"),
]


def run_heavysql(hs, port, db, sql):
    r = subprocess.run(
        [hs, "-q", "-u", "admin", "-p", "HyperInteractive",
         "--port", str(port), db],
        input=sql + "\n", capture_output=True, text=True, timeout=30)
    return (r.stdout + r.stderr).strip()


def server_alive(hs, port, db):
    try:
        out = run_heavysql(hs, port, db, "SELECT 1;")
        return out.strip().endswith("1") or "1" in out.split()
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, help="thrift http endpoint")
    ap.add_argument("--heavysql", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--renderprobe", required=True)
    ap.add_argument("--db", default="heavyai")
    a = ap.parse_args()

    # self-contained probe table
    run_heavysql(a.heavysql, a.port, a.db, "DROP TABLE IF EXISTS d9_t;")
    run_heavysql(a.heavysql, a.port, a.db,
                 "CREATE TABLE d9_t (x DOUBLE, y DOUBLE);")
    run_heavysql(a.heavysql, a.port, a.db,
                 "INSERT INTO d9_t VALUES (10, 10), (50, 50), (90, 90);")

    results = []
    dead = False
    with tempfile.TemporaryDirectory() as td:
        for name, spec_obj, expect in CASES:
            spec_path = os.path.join(td, name + ".json")
            out_path = os.path.join(td, name + ".png")
            with open(spec_path, "w") as f:
                f.write(spec_obj if isinstance(spec_obj, str)
                        else json.dumps(spec_obj))
            try:
                r = subprocess.run(
                    [a.renderprobe, "-backend", a.backend,
                     spec_path, out_path],
                    capture_output=True, text=True, timeout=90)
                blob = (r.stdout + r.stderr)
            except subprocess.TimeoutExpired:
                blob = "TIMEOUT"

            rendered = os.path.exists(out_path) and os.path.getsize(out_path) > 0
            got_error = ("TDBException" in blob or "ErrorMsg" in blob
                         or "panic" in blob)
            alive = server_alive(a.heavysql, a.port, a.db)
            if not alive:
                dead = True

            if expect == "render":
                ok = rendered and alive
            else:
                ok = got_error and alive
            detail = ""
            for line in blob.splitlines():
                if "ErrorMsg" in line or "wrote" in line:
                    detail = line.strip()[:110]
                    break
            results.append((name, ok, alive, detail or blob.strip()[:110]))

    fails = 0
    for name, ok, alive, detail in results:
        status = "PASS" if ok else "FAIL"
        if not ok:
            fails += 1
        tag = "" if alive else "  *** SERVER DEAD ***"
        print(f"{status}: {name:<28} {detail}{tag}")
    print("\n" + "=" * 50)
    print(f"TOTAL: {len(results) - fails}/{len(results)} green"
          + ("  — SERVER KILLED" if dead else ""))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
