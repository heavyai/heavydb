#!/usr/bin/env python3
"""gen_unary_probes.py — unary-surface oracle for the new tf_cugeo_* ops.

Emits per-family fixture CSVs (cugeo_fx_u_<family>), setup_unary.sql,
probes_unary.sql and answers_unary_expected.csv.

Expected values are PostGIS 3.6 reference answers computed on maraathi
(utility-postgres MCP) and embedded here as constants — see README.

Cases (id -> (family, wkt)):
  u.square    POLYGON 2x2                     u.triangle  MULTIPOLYGON tri
  u.hole      POLYGON with hole               u.line      LINESTRING
  u.lshape    POLYGON non-convex (hull != in) u.mline     MULTILINESTRING
  u.mpoint    MULTIPOINT                      u.point     POINT
"""

import csv
import json
import os

OUT = os.path.dirname(os.path.abspath(__file__))
CASES_FILE = os.path.join(OUT, "cases_unary.jsonl")
REMOTE_SUITE = "/data/heavyai/heavydb-internal-build/src/Tests/geo/cugeo_oracle"

# op -> (TF name, output column, families where the probe applies)
# Geo-measure TFs emit scalar columns; derive TFs emit `geom`.
OPS = {
    "st_area":         ("tf_cugeo_st_area", "area", {"polygon", "multipolygon"}),
    "st_perimeter":    ("tf_cugeo_st_perimeter", "perimeter", {"polygon", "multipolygon"}),
    "st_length":       ("tf_cugeo_st_length", "length", {"linestring", "multilinestring"}),
    "st_npoints":      ("tf_cugeo_st_npoints", "npoints", {"point", "multipoint", "linestring", "multilinestring", "polygon", "multipolygon"}),
    "st_xmin":         ("tf_cugeo_st_xmin", "xmin", {"point", "multipoint", "linestring", "multilinestring", "polygon", "multipolygon"}),
    "st_xmax":         ("tf_cugeo_st_xmax", "xmax", {"point", "multipoint", "linestring", "multilinestring", "polygon", "multipolygon"}),
    "st_ymin":         ("tf_cugeo_st_ymin", "ymin", {"point", "multipoint", "linestring", "multilinestring", "polygon", "multipolygon"}),
    "st_ymax":         ("tf_cugeo_st_ymax", "ymax", {"point", "multipoint", "linestring", "multilinestring", "polygon", "multipolygon"}),
    "st_geometrytype": ("tf_cugeo_st_geometrytype", "geometry_type", {"point", "multipoint", "linestring", "multilinestring", "polygon", "multipolygon"}),
    "st_centroid":     ("tf_cugeo_st_centroid", "geom", {"point", "multipoint", "linestring", "multilinestring", "polygon", "multipolygon"}),
    # envelope on a POINT degenerates to POINT — outside the GeoMultiPolygon
    # output contract, not probed (documented).
    "st_envelope":     ("tf_cugeo_st_envelope", "geom", {"multipoint", "linestring", "multilinestring", "polygon", "multipolygon"}),
    # convexhull TL is polygonal-only by design: a line/point hull is not a
    # polygon and cannot fill the GeoMultiPolygon output contract.
    "st_convexhull":   ("tf_cugeo_st_convexhull", "geom", {"polygon", "multipolygon"}),
    "st_boundary":     ("tf_cugeo_st_boundary", "geom", {"polygon", "multipolygon"}),
    "st_unaryunion":   ("tf_cugeo_st_unaryunion", "geom", {"polygon", "multipolygon"}),
}

# PostGIS 3.6 expected answers (numeric = ST_* planar, geom = ST_AsText).
EXPECTED = {
    "u.square":   {"st_area": "4", "st_perimeter": "8", "st_npoints": "5",
                   "st_geometrytype": "ST_Polygon", "st_xmin": "0", "st_xmax": "2",
                   "st_ymin": "0", "st_ymax": "2",
                   "st_centroid": "POINT(1 1)",
                   "st_boundary": "LINESTRING(0 0,2 0,2 2,0 2,0 0)",
                   "st_envelope": "POLYGON((0 0,0 2,2 2,2 0,0 0))",
                   "st_convexhull": "POLYGON((0 0,0 2,2 2,2 0,0 0))",
                   "st_unaryunion": "POLYGON((0 0,2 0,2 2,0 2,0 0))"},
    "u.hole":     {"st_area": "84", "st_perimeter": "56", "st_npoints": "10",
                   "st_geometrytype": "ST_Polygon", "st_xmin": "0", "st_xmax": "10",
                   "st_ymin": "0", "st_ymax": "10",
                   "st_centroid": "POINT(5 5)",
                   "st_boundary": "MULTILINESTRING((0 0,10 0,10 10,0 10,0 0),(3 3,7 3,7 7,3 7,3 3))",
                   "st_envelope": "POLYGON((0 0,0 10,10 10,10 0,0 0))",
                   "st_convexhull": "POLYGON((0 0,0 10,10 10,10 0,0 0))",
                   "st_unaryunion": "POLYGON((0 0,10 0,10 10,0 10,0 0),(3 3,7 3,7 7,3 7,3 3))"},
    "u.lshape":   {"st_area": "10", "st_perimeter": "22", "st_npoints": "9",
                   "st_geometrytype": "ST_Polygon", "st_xmin": "0", "st_xmax": "4",
                   "st_ymin": "0", "st_ymax": "4",
                   "st_centroid": "POINT(2 1.7)",
                   "st_boundary": "LINESTRING(0 0,4 0,4 4,3 4,3 1,1 1,1 4,0 4,0 0)",
                   "st_envelope": "POLYGON((0 0,0 4,4 4,4 0,0 0))",
                   "st_convexhull": "POLYGON((0 0,0 4,4 4,4 0,0 0))",
                   "st_unaryunion": "POLYGON((0 0,4 0,4 4,3 4,3 1,1 1,1 4,0 4,0 0))"},
    "u.triangle": {"st_area": "2", "st_perimeter": "6.82842712474619", "st_npoints": "4",
                   "st_geometrytype": "ST_MultiPolygon", "st_xmin": "0", "st_xmax": "2",
                   "st_ymin": "0", "st_ymax": "2",
                   "st_centroid": "POINT(0.666666666666667 0.666666666666667)",
                   "st_boundary": "LINESTRING(0 0,2 0,0 2,0 0)",
                   "st_envelope": "POLYGON((0 0,0 2,2 2,2 0,0 0))",
                   "st_convexhull": "POLYGON((0 0,0 2,2 0,0 0))",
                   "st_unaryunion": "MULTIPOLYGON(((0 0,2 0,0 2,0 0)))"},
    "u.line":     {"st_length": "2.82842712474619", "st_npoints": "2",
                   "st_geometrytype": "ST_LineString", "st_xmin": "1", "st_xmax": "3",
                   "st_ymin": "2", "st_ymax": "4",
                   "st_centroid": "POINT(2 3)",
                   "st_envelope": "POLYGON((1 2,1 4,3 4,3 2,1 2))",
                   "st_convexhull": "LINESTRING(1 2,3 4)"},
    "u.mline":    {"st_length": "4.242640687119286", "st_npoints": "4",
                   "st_geometrytype": "ST_MultiLineString", "st_xmin": "1", "st_xmax": "6",
                   "st_ymin": "2", "st_ymax": "6",
                   "st_centroid": "POINT(3.166666666666666 3.833333333333334)",
                   "st_envelope": "POLYGON((1 2,1 6,6 6,6 2,1 2))"},
    "u.mpoint":   {"st_npoints": "2", "st_geometrytype": "ST_MultiPoint",
                   "st_xmin": "1", "st_xmax": "3", "st_ymin": "2", "st_ymax": "4",
                   "st_centroid": "POINT(2 3)",
                   "st_envelope": "POLYGON((1 2,1 4,3 4,3 2,1 2))"},
    "u.point":    {"st_npoints": "1", "st_geometrytype": "ST_Point",
                   "st_xmin": "1", "st_xmax": "1", "st_ymin": "2", "st_ymax": "2",
                   "st_centroid": "POINT(1 2)"},
}


def main():
    cases = [json.loads(l) for l in open(CASES_FILE) if l.strip()]

    # one typed fixture table per family (heavydb GEOMETRY cols are typed)
    fam_cases = {}
    for c in cases:
        fam_cases.setdefault(c["family"], []).append(c)

    fxdir = os.path.join(OUT, "fixtures")
    setup = []
    for fam, rows in fam_cases.items():
        t = "cugeo_fx_u_%s" % fam
        with open(os.path.join(fxdir, "%s.csv" % t), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["k", "g"])
            for c in rows:
                w.writerow([c["id"], c["wkt"]])
        setup += [
            "DROP TABLE IF EXISTS %s;" % t,
            "CREATE TABLE %s (k TEXT ENCODING DICT(32), "
            "g GEOMETRY(%s,4326) ENCODING NONE);" % (t, fam.upper()),
            "COPY %s FROM '%s/fixtures/%s.csv' WITH (header='true');" % (t, REMOTE_SUITE, t),
        ]
    open(os.path.join(OUT, "setup_unary.sql"), "w").write("\n".join(setup) + "\n")

    probes = []
    expected = [["k", "status", "v"]]
    for op, (tf, col, fams) in OPS.items():
        for c in cases:
            if c["family"] not in fams:
                continue
            key = "%s.%s" % (c["id"], op)
            probes.append(
                "SELECT '%s' AS k, t.\"%s\" AS v FROM TABLE(%s("
                "CURSOR(SELECT g FROM cugeo_fx_u_%s WHERE k='%s'))) t;"
                % (key, col, tf, c["family"], c["id"]))
            exp = EXPECTED.get(c["id"], {}).get(op)
            expected.append([key, "ok" if exp is not None else "any", exp or ""])
    open(os.path.join(OUT, "probes_unary.sql"), "w").write("\n".join(probes) + "\n")
    with open(os.path.join(OUT, "answers_unary_expected.csv"), "w", newline="") as f:
        csv.writer(f).writerows(expected)
    print("%d unary cases x ops = %d probes; %d family fixture tables"
          % (len(cases), len(probes), len(fam_cases)))


if __name__ == "__main__":
    main()
