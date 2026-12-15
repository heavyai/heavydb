#!/usr/bin/env python3
"""Generate cuGeo-bridge probe SQL — one SELECT per (case, op), key '<case>.<op>'.

Input fidelity: geo literals pass through heavydb's COMPRESSED(32) geo path
and lose binary64 precision (POINT(2.5 5) -> 2.49999993597157...), which
silently moves points off boundaries and erases sub-epsilon offsets —
the oracle compares PostGIS on exact doubles, so literal-fed probes
misclassify exact-on-edge and eps-adjacent rows. Cases with two real WKT
operands are therefore staged in fixture tables: COPY of CSV preserves
exact doubles into GEOMETRY(...) ENCODING NONE columns, and each probe
selects its row by key:

  SELECT '<k>' AS k, t."relate" AS v
  FROM TABLE(tf_cugeo_st_relate(
      CURSOR(SELECT a, b FROM cugeo_fx_polygon_point WHERE k='<id>'))) t;

null.* cases keep the literal shape: HeavyDB cannot parse '<TYPE> EMPTY'
WKT, so the empty side is a computed empty (ST_Intersection of two
disjoint unit squares). Every op on an EMPTY operand is NULL/FALSE
regardless of the other side's precision, so compression is harmless.

Usage: python3 gen_probes.py [outdir]
Writes probes_<op>.sql + probes_all.sql, fixtures/*.csv and
setup_fixtures.sql (capture_cugeo.py runs setup first; the fixture path
prefix assumes the suite is deployed at /tmp/cugeo-oracle on the host).
"""

import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = [
    os.path.join(HERE, "..", "boundary_oracle", "cases.jsonl"),
    os.path.join(HERE, "cases_extra.jsonl"),
]

# tf name -> output column
OPS = {
    "st_contains": "result", "st_within": "result", "st_covers": "result",
    "st_coveredby": "result", "st_touches": "result", "st_intersects": "intersects",
    "st_disjoint": "result", "st_crosses": "result", "st_overlaps": "result",
    "st_equals": "result", "st_relate": "relate",
    "geog_distance": "distance_m",
}

EMPTY = ("ST_Intersection(ST_GeomFromText("
         "'POLYGON((0 0,1 0,1 1,0 1,0 0))',4326),"
         "ST_GeomFromText('POLYGON((10 10,11 10,11 11,10 11,10 10))',4326))")

REMOTE_SUITE = "/tmp/cugeo-oracle"


def geom(wkt):
    if "EMPTY" in wkt.upper():
        return EMPTY
    return "ST_GeomFromText('%s',4326)" % wkt.replace("'", "''")


def wkt_type(wkt):
    return wkt.split("(")[0].strip().upper()


def is_literal_case(c):
    return "EMPTY" in c["a_wkt"].upper() or "EMPTY" in c["b_wkt"].upper()


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else HERE
    fxdir = os.path.join(outdir, "fixtures")
    os.makedirs(fxdir, exist_ok=True)
    cases = []
    for path in CASES:
        cases.extend(json.loads(l) for l in open(path) if l.strip())
    cases = [c for c in cases if c.get("b_wkt")]

    # Group table-fed cases by operand-type pair -> one fixture table each.
    pair_cases = {}
    for c in cases:
        if is_literal_case(c):
            continue
        pair = (wkt_type(c["a_wkt"]), wkt_type(c["b_wkt"]))
        pair_cases.setdefault(pair, []).append(c)

    def table(pair):
        return "cugeo_fx_%s_%s" % (pair[0].lower(), pair[1].lower())

    for pair, rows in pair_cases.items():
        with open(os.path.join(fxdir, "%s.csv" % table(pair)), "w",
                  newline="") as f:
            w = csv.writer(f)
            w.writerow(["k", "a", "b"])
            for c in rows:
                w.writerow([c["id"], c["a_wkt"], c["b_wkt"]])

    setup = []
    for pair in sorted(pair_cases):
        t = table(pair)
        setup.append("DROP TABLE IF EXISTS %s;" % t)
        setup.append(
            "CREATE TABLE %s (k TEXT ENCODING DICT(32), "
            "a GEOMETRY(%s,4326) ENCODING NONE, "
            "b GEOMETRY(%s,4326) ENCODING NONE);"
            % (t, pair[0], pair[1]))
        setup.append(
            "COPY %s FROM '%s/fixtures/%s.csv' WITH (header='true');"
            % (t, REMOTE_SUITE, t))
    open(os.path.join(outdir, "setup_fixtures.sql"), "w").write(
        "\n".join(setup) + "\n")

    all_probes = []
    for op, outcol in OPS.items():
        probes = []
        for c in cases:
            key = "%s.%s" % (c["id"], op)
            if is_literal_case(c):
                sql = ("SELECT '%s' AS k, t.\"%s\" AS v FROM TABLE(tf_cugeo_%s("
                       "CURSOR(SELECT %s, %s))) t;"
                       % (key, outcol, op, geom(c["a_wkt"]), geom(c["b_wkt"])))
            else:
                pair = (wkt_type(c["a_wkt"]), wkt_type(c["b_wkt"]))
                sql = ("SELECT '%s' AS k, t.\"%s\" AS v FROM TABLE(tf_cugeo_%s("
                       "CURSOR(SELECT a, b FROM %s WHERE k='%s'))) t;"
                       % (key, outcol, op, table(pair), c["id"]))
            probes.append(sql)
        path = os.path.join(outdir, "probes_%s.sql" % op)
        open(path, "w").write("\n".join(probes) + "\n")
        all_probes.extend(probes)
    open(os.path.join(outdir, "probes_all.sql"), "w").write(
        "\n".join(all_probes) + "\n")
    print("%d cases (%d literal) x %d ops = %d probes; %d fixture tables"
          % (len(cases), sum(1 for c in cases if is_literal_case(c)),
             len(OPS), len(all_probes), len(pair_cases)))


if __name__ == "__main__":
    main()
