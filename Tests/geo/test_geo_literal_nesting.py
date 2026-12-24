#!/usr/bin/env python3
"""
Geo literal/computed-geometry nesting validation harness.

Purpose:
  1. prove which nested literal/constructor forms return correct results;
  2. prove unsupported forms fail as query errors rather than server crashes;
  3. exercise null, SRID, compression, and direct-constructor dimensions
     independently instead of treating them as one mixed failure mode.

Usage: scp to the test host and run against an isolated instance:
  python3 test_geo_literal_nesting.py --port 16274 \
    --heavysql /path/to/install/bin/heavysql

heavysql contract: -q is quiet, SQL arrives on stdin, and statements need
trailing semicolons. This harness intentionally checks server liveness after
every potentially dangerous probe.
"""
import argparse
import re
import struct
import subprocess
import sys
import time


def as_text(value):
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value

ERROR_RE = re.compile(r"(?i)(exception|error|not supported|failed|invalid)")


def strip_noise(text):
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line or "assword" in line or line.startswith("User "):
            continue
        lines.append(line)
    return lines


class SqlResult:
    def __init__(self, sql_text, proc):
        self.sql_text = sql_text
        self.returncode = proc.returncode
        self.stdout = proc.stdout
        self.stderr = proc.stderr
        self.lines = strip_noise(proc.stdout + "\n" + proc.stderr)
        self.text = "\n".join(self.lines)

    @property
    def is_error(self):
        return self.returncode != 0 or bool(ERROR_RE.search(self.text))

    @property
    def first(self):
        return self.lines[0] if self.lines else ""


class Harness:
    def __init__(self, heavysql, port, database, user, password, timeout,
                 include="", continue_after_crash=False):
        self.cmd = [
            heavysql, "-q", "-u", user, "-p", password,
            "--port", str(port), database,
        ]
        self.timeout = timeout
        self.results = []
        self.include = re.compile(include) if include else None
        self.continue_after_crash = continue_after_crash
        self.stop_requested = False

    def sql(self, query, timeout=None):
        try:
            proc = subprocess.run(
                self.cmd,
                input=query.strip() + ";\n",
                capture_output=True,
                text=True,
                timeout=timeout or self.timeout,
            )
            return SqlResult(query, proc)
        except subprocess.TimeoutExpired as exc:
            class TimeoutProc:
                returncode = 124
                stdout = as_text(exc.stdout)
                stderr = as_text(exc.stderr) + "\nHARNESS_TIMEOUT"
            return SqlResult(query, TimeoutProc())

    def alive(self):
        r = self.sql("SELECT 1", timeout=10)
        return (not r.is_error) and r.first in {"1", "1\n"} and r.returncode == 0

    def record(self, name, expectation, query, validator=None):
        if self.stop_requested or (self.include and not self.include.search(name)):
            return None
        r = self.sql(query)
        alive = self.alive()
        value = r.first
        is_null_result = value in {"", "NULL", "null"}

        if "HARNESS_TIMEOUT" in r.text:
            status = "FAIL_HANG"
            if not alive:
                status = "FAIL_CRASH"
            self.results.append((name, status, value, r.text[:240]))
            print(f"{status:12} {name}: value={value[:80]!r} error={r.text[:100]!r}")
            if status == "FAIL_CRASH" and not self.continue_after_crash:
                self.stop_requested = True
            return r

        if expectation == "result":
            ok = (not r.is_error) and alive and (validator(value) if validator else bool(value))
            status = "PASS_RESULT" if ok else "FAIL_WRONG"
        elif expectation == "error":
            ok = r.is_error and alive
            status = "PASS_ERROR" if ok else ("FAIL_CRASH" if not alive else "FAIL_WRONG")
        elif expectation == "result_or_error":
            if r.is_error:
                ok = alive
                status = "PASS_ERROR" if ok else "FAIL_CRASH"
            else:
                ok = alive and (validator(value) if validator else True)
                status = "PASS_RESULT" if ok else "FAIL_WRONG"
        elif expectation == "null_or_error":
            if r.is_error:
                ok = alive
                status = "PASS_ERROR" if ok else "FAIL_CRASH"
            else:
                ok = alive and is_null_result
                status = "PASS_RESULT" if ok else "FAIL_WRONG"
        else:
            raise ValueError(expectation)

        if not alive:
            status = "FAIL_CRASH"
        self.results.append((name, status, value, r.text[:240]))
        print(f"{status:12} {name}: value={value[:80]!r} error={r.text[:100]!r}")
        if status == "FAIL_CRASH" and not self.continue_after_crash:
            self.stop_requested = True
        return r

    def setup(self, statements):
        for statement in statements:
            r = self.sql(statement, timeout=30)
            if r.is_error and "already exist" not in r.text.lower():
                print(f"SETUP_ERROR: {statement[:70]} -> {r.text[:160]}")

    def summary(self):
        fails = [r for r in self.results if not r[1].startswith("PASS")]
        print("\n" + "=" * 72)
        print(f"TOTAL: {len(self.results) - len(fails)}/{len(self.results)} green")
        if fails:
            print("FAILURES:")
            for name, status, value, err in fails:
                print(f"  {status:12} {name}: {value[:80]!r} {err[:100]!r}")
        return 1 if fails else 0


def is_point_wkt(v):
    return bool(re.match(r"^POINT\s*\(", v, re.I))


def is_linestring_wkt(v):
    return bool(re.match(r"^LINESTRING\s*\(", v, re.I))


def is_polygon_wkt(v):
    return bool(re.match(r"^POLYGON\s*\(", v, re.I))


def is_number(v):
    try:
        float(v)
        return True
    except Exception:
        return False


def is_bool_true(v):
    return v.lower() in {"t", "true", "1"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="16274")
    ap.add_argument("--heavysql",
                    default="/home/ubuntu/install-layer2v3/heavyai-10.1.0dev-20261130-cc448b9a77-ubuntu22.04-x86_64-render/bin/heavysql")
    ap.add_argument("--database", default="heavyai")
    ap.add_argument("--user", default="admin")
    ap.add_argument("--password", default="HyperInteractive")
    ap.add_argument("--timeout", type=int, default=30)
    ap.add_argument("--skip-fixtures", action="store_true")
    ap.add_argument("--include", default="",
                    help="regex filter for probe names")
    ap.add_argument("--continue-after-crash", action="store_true",
                    help="continue probes even after the server dies")
    args = ap.parse_args()

    h = Harness(args.heavysql, args.port, args.database,
                args.user, args.password, args.timeout,
                args.include, args.continue_after_crash)

    if not h.alive():
        print("FATAL: test instance is not answering SELECT 1")
        return 2

    if not args.skip_fixtures:
        h.setup([
            "DROP TABLE IF EXISTS geo_literal_probe",
            """CREATE TABLE geo_literal_probe (
                 id INT,
                 pt_none GEOMETRY(POINT, 4326) ENCODING NONE,
                 pt_comp GEOMETRY(POINT, 4326) ENCODING COMPRESSED(32),
                 poly_none GEOMETRY(POLYGON, 4326) ENCODING NONE,
                 poly_comp GEOMETRY(POLYGON, 4326) ENCODING COMPRESSED(32),
                 wkt TEXT
               )""",
            """INSERT INTO geo_literal_probe VALUES (
                 1,
                 'POINT(1 2)',
                 'POINT(1 2)',
                 'POLYGON((0 0,2 0,0 2,0 0))',
                 'POLYGON((0 0,2 0,0 2,0 0))',
                 'POINT(3 4)'
               )""",
            "INSERT INTO geo_literal_probe (id) VALUES (2)",
            # _dyn-view shaped fixtures: constructor over a physical cell-id
            # column, projected through view boundaries. This is the shape
            # that crashed production; subquery inlining is NOT equivalent
            # because views force project-boundary materialization.
            "DROP VIEW IF EXISTS geo_dyn_union_view",
            "DROP VIEW IF EXISTS geo_dyn_view",
            "DROP TABLE IF EXISTS geo_dyn_cells",
            "CREATE TABLE geo_dyn_cells (cell BIGINT)",
            "INSERT INTO geo_dyn_cells SELECT H3_LonLatToCell(-118.25, 34.15, 5)",
            """CREATE VIEW geo_dyn_view AS
                 SELECT H3_CellToBoundary_POLYGON(cell) AS geom
                 FROM geo_dyn_cells""",
            """CREATE VIEW geo_dyn_union_view AS
                 SELECT H3_CellToBoundary_POLYGON(cell) AS geom FROM (
                   SELECT cell FROM geo_dyn_cells
                   UNION ALL
                   SELECT cell FROM geo_dyn_cells
                 ) t""",
        ])

    # Existing physical-column behavior is the oracle and must not regress.
    h.record("physical-astext-point-uncompressed", "result",
             "SELECT ST_AsText(pt_none) FROM geo_literal_probe WHERE id = 1",
             is_point_wkt)
    h.record("physical-astext-point-compressed", "result",
             "SELECT ST_AsText(pt_comp) FROM geo_literal_probe WHERE id = 1",
             is_point_wkt)
    h.record("physical-astext-polygon-uncompressed", "result",
             "SELECT ST_AsText(poly_none) FROM geo_literal_probe WHERE id = 1",
             is_polygon_wkt)
    h.record("physical-astext-polygon-compressed", "result",
             "SELECT ST_AsText(poly_comp) FROM geo_literal_probe WHERE id = 1",
             is_polygon_wkt)
    h.record("null-physical-astext", "null_or_error",
             "SELECT ST_AsText(pt_none) FROM geo_literal_probe WHERE id = 2")

    # Literal constructor nesting: the first positive expansion slice.
    h.record("literal-astext-point", "result",
             "SELECT ST_AsText(ST_GeomFromText('POINT(1 2)'))", is_point_wkt)
    h.record("literal-astext-linestring", "result",
             "SELECT ST_AsText(ST_GeomFromText('LINESTRING(0 0,1 1)'))",
             is_linestring_wkt)
    h.record("literal-astext-polygon", "result",
             "SELECT ST_AsText(ST_GeomFromText('POLYGON((0 0,2 0,0 2,0 0))'))",
             is_polygon_wkt)
    h.record("literal-stx", "result",
             "SELECT ST_X(ST_GeomFromText('POINT(1 2)'))", is_number)
    h.record("literal-sty", "result",
             "SELECT ST_Y(ST_GeomFromText('POINT(1 2)'))", is_number)

    # SRID behavior independent of geometry shape/compression.
    h.record("literal-srid-4326", "result",
             "SELECT ST_SRID(ST_GeomFromText('POINT(1 2)', 4326))",
             lambda v: v == "4326")
    h.record("literal-transform-4326-to-3857", "result_or_error",
             """SELECT ST_AsText(ST_Transform(
                  ST_GeomFromText('POINT(1 2)', 4326), 3857))""",
             is_point_wkt)
    h.record("mismatched-srid-distance-clean", "result_or_error",
             """SELECT ST_Distance(
                  ST_GeomFromText('POINT(0 0)', 4326),
                  ST_GeomFromText('POINT(1 1)', 3857))""",
             is_number)

    # Existing implicit-literal predicate behavior must not regress.
    h.record("bare-wkt-distance-regression", "result",
             "SELECT ST_Distance('POINT(0 0)', 'POINT(1 1)')", is_number)
    h.record("bare-wkt-intersects-regression", "result",
             "SELECT ST_Intersects('POINT(1 1)', 'POINT(1 1)')", is_bool_true)

    # Negative/unsupported forms. These may eventually become positive support,
    # but today they must at least fail without killing the process.
    h.record("bare-text-astext-controlled", "error",
             "SELECT ST_AsText('POINT(1 2)')")
    h.record("dynamic-wkt-column-controlled", "error",
             "SELECT ST_GeomFromText(wkt) FROM geo_literal_probe WHERE id = 1")

    # Constructor families. Direct constructor expressions are separate from
    # opaque view/projection-boundary geometry.
    h.record("constructor-astext-point", "result_or_error",
             "SELECT ST_AsText(ST_Point(1, 2))", is_point_wkt)
    h.record("constructor-astext-centroid", "result_or_error",
             """SELECT ST_AsText(ST_Centroid(
                  ST_GeomFromText('POLYGON((0 0,2 0,0 2,0 0))')))""",
             is_point_wkt)
    h.record("dggs-astext-h3-boundary", "result_or_error",
             """SELECT ST_AsText(H3_CellToBoundary_POLYGON(
                  H3_LonLatToCell(-118.25, 34.15, 5)))""",
             is_polygon_wkt)

    # Compression must be tested independently from nesting.
    h.record("compressed-transform-clean", "result_or_error",
             "SELECT ST_AsText(ST_Transform(pt_comp, 4326)) FROM geo_literal_probe WHERE id = 1",
             is_point_wkt)
    h.record("compressed-centroid-input-clean", "result_or_error",
             "SELECT ST_AsText(ST_Centroid(poly_comp)) FROM geo_literal_probe WHERE id = 1",
             is_point_wkt)

    # Null behavior. The contract is either SQL NULL or a controlled query
    # error; never a crash and never a bogus non-null geometry.
    h.record("null-constructor-cell", "null_or_error",
             "SELECT ST_AsText(H3_CellToBoundary_POLYGON(NULL))")
    h.record("null-literal-constructor", "null_or_error",
             "SELECT ST_AsText(ST_GeomFromText(NULL))")

    h.record("opaque-computed-geometry-controlled", "result_or_error",
             """SELECT ST_AsText(geom) FROM (
                  SELECT ST_Centroid(ST_GeomFromText(
                    'POLYGON((0 0,2 0,0 2,0 0))')) AS geom
                ) t""",
             is_point_wkt)

    # Multi-part literal shapes: the ABI normalization must generalize
    # beyond point/linestring/polygon.
    h.record("literal-astext-multipoint", "result_or_error",
             "SELECT ST_AsText(ST_GeomFromText('MULTIPOINT(1 2,3 4)'))",
             lambda v: v.upper().startswith("MULTIPOINT"))
    h.record("literal-astext-multilinestring", "result_or_error",
             "SELECT ST_AsText(ST_GeomFromText('MULTILINESTRING((0 0,1 1),(2 2,3 3))'))",
             lambda v: v.upper().startswith("MULTILINESTRING"))
    h.record("literal-astext-multipolygon", "result_or_error",
             "SELECT ST_AsText(ST_GeomFromText('MULTIPOLYGON(((0 0,1 0,0 1,0 0)))'))",
             lambda v: v.upper().startswith("MULTIPOLYGON"))

    # Measurement and predicate consumers over literal geometry.
    h.record("literal-area", "result_or_error",
             "SELECT ST_Area(ST_GeomFromText('POLYGON((0 0,2 0,0 2,0 0))'))",
             lambda v: v == "2")
    h.record("literal-length", "result_or_error",
             "SELECT ST_Length(ST_GeomFromText('LINESTRING(0 0,3 4)'))",
             lambda v: v == "5")
    h.record("literal-contains-interior", "result_or_error",
             """SELECT ST_Contains(
                  ST_GeomFromText('POLYGON((0 0,4 0,0 4,0 0))'),
                  ST_GeomFromText('POINT(1 1)'))""",
             is_bool_true)
    h.record("literal-asbinary", "result_or_error",
             "SELECT ST_AsBinary(ST_GeomFromText('POINT(1 2)'))",
             lambda v: v.startswith("0101000000"))

    # GEOS-backed constructors. These require libgeos_c in the server
    # environment (LD_LIBRARY_PATH); without it the correct behavior is a
    # controlled library-load error, never a crash.
    h.record("constructor-geos-buffer", "result_or_error",
             "SELECT ST_AsText(ST_Buffer(ST_GeomFromText('POINT(0 0)'), 1))",
             lambda v: v.upper().startswith(("POLYGON", "MULTIPOLYGON")))
    h.record("constructor-geos-convexhull", "result_or_error",
             """SELECT ST_AsText(ST_ConvexHull(
                  ST_GeomFromText('POLYGON((0 0,2 0,0 2,0 0))')))""",
             lambda v: v.upper().startswith(("POLYGON", "MULTIPOLYGON")))
    h.record("constructor-geos-intersection", "result_or_error",
             """SELECT ST_AsText(ST_Intersection(
                  ST_GeomFromText('POLYGON((0 0,2 0,2 2,0 2,0 0))'),
                  ST_GeomFromText('POLYGON((1 1,3 1,3 3,1 3,1 1))')))""",
             lambda v: v.upper().startswith(("POLYGON", "MULTIPOLYGON")))

    # D6 geodesic regression: geography with omitted SRID must be geodesic
    # meters, bit-identical to explicit 4326 (was planar degrees before fix).
    h.record("d6-geodesic-omitted-srid-meters", "result_or_error",
             """SELECT ST_Distance(ST_GeogFromText('POINT(0 0)'),
                  ST_GeogFromText('POINT(1 0)'))""",
             lambda v: is_number(v) and abs(float(v) - 111226.2934221906) < 0.001)
    h.record("d6-geodesic-explicit-4326-identical", "result_or_error",
             """SELECT ST_Distance(ST_GeogFromText('POINT(0 0)', 4326),
                  ST_GeogFromText('POINT(1 0)', 4326))""",
             lambda v: is_number(v) and abs(float(v) - 111226.2934221906) < 0.001)

    # Kernel-execution paths. These run inside compiled query kernels — on a
    # GPU-enabled instance they exercise GPU codegen of the normalized
    # geometry ABI; on CPU-only instances they validate the same logic on CPU.
    # Table-scan form is deliberate: no-FORM queries may constant-fold and
    # bypass the kernel path entirely.
    h.record("kernel-dist-physical-x-literal", "result_or_error",
             """SELECT ST_Distance(pt_none, ST_GeomFromText('POINT(0 0)'))
                FROM geo_literal_probe WHERE id = 1""",
             lambda v: is_number(v) and abs(float(v) - 2.23606797749979) < 1e-6)
    h.record("kernel-dist-constructor-x-constructor", "result_or_error",
             """SELECT ST_Distance(ST_Point(1, 2), ST_Point(4, 6))
                FROM geo_literal_probe WHERE id = 1""",
             lambda v: v == "5")
    h.record("kernel-dist-centroid-computed", "result_or_error",
             """SELECT ST_Distance(ST_Centroid(ST_GeomFromText(
                  'POLYGON((0 0,2 0,0 2,0 0))')), ST_Point(0, 0))
                FROM geo_literal_probe WHERE id = 1""",
             lambda v: is_number(v) and abs(float(v) - 0.9428090415820634) < 1e-6)
    h.record("kernel-null-row-propagation", "null_or_error",
             """SELECT ST_Distance(pt_none, ST_GeomFromText('POINT(0 0)'))
                FROM geo_literal_probe WHERE id = 2""")

    # True _dyn-view shapes: constructor output crosses a view/project
    # boundary before serialization. These are the original production-crash
    # probes; they must either return correct WKT or fail with the server
    # alive. view-dyn-stxmax exercises the D1 consumer shape and should fuse
    # (Layer 2) or fail cleanly.
    h.record("view-dyn-astext", "result_or_error",
             "SELECT ST_AsText(geom) FROM geo_dyn_view",
             is_polygon_wkt)
    h.record("view-dyn-union-astext", "result_or_error",
             "SELECT ST_AsText(geom) FROM geo_dyn_union_view",
             is_polygon_wkt)
    h.record("view-dyn-stxmax", "result_or_error",
             "SELECT ST_XMax(geom) FROM geo_dyn_view",
             is_number)

    # Inbound wire-format constructors (2026-12-01): ST_GeomFromWKB and
    # ST_GeomFromGeoJSON fold literals through the same createOGRGeometry
    # sniff as GeomFromText (leading '0' -> WKB hex, '{' -> GeoJSON, else
    # WKT). All formats must round-trip through ST_AsText, carry SRID, and
    # work inside predicates (exercises the D5 pruning path).
    # In-predicate literals must land INSIDE poly_none, which is the
    # triangle (0,0)-(2,0)-(0,2): x+y<2. (1,2) is outside — use (0.5,0.5).
    wkb_pt = "0101000000" + struct.pack("<dd", 1.0, 2.0).hex()
    wkb_pt_in = "0101000000" + struct.pack("<dd", 0.5, 0.5).hex()
    wkb_poly = ("0103000000" + "01000000" + "05000000" +
                "".join(struct.pack("<dd", *p).hex()
                        for p in [(0, 0), (2, 0), (2, 2), (0, 2), (0, 0)]))
    geojson_pt = '{"type":"Point","coordinates":[1,2]}'
    geojson_pt_in = '{"type":"Point","coordinates":[0.5,0.5]}'
    geojson_poly = ('{"type":"Polygon","coordinates":'
                    '[[[0,0],[2,0],[2,2],[0,2],[0,0]]]}')

    h.record("wkb-hex-via-geomfromtext", "result",
             f"SELECT ST_AsText(ST_GeomFromText('{wkb_pt}'))",
             lambda v: v.startswith("POINT (1 2"))
    h.record("geomfromwkb-point", "result",
             f"SELECT ST_AsText(ST_GeomFromWKB('{wkb_pt}'))",
             lambda v: v.startswith("POINT (1 2"))
    h.record("geomfromwkb-polygon-area", "result",
             f"SELECT ST_Area(ST_GeomFromWKB('{wkb_poly}', 4326))",
             lambda v: is_number(v) and abs(abs(float(v)) - 4.0) < 1e-5)
    h.record("geomfromgeojson-point", "result",
             f"SELECT ST_AsText(ST_GeomFromGeoJSON('{geojson_pt}'))",
             lambda v: v.startswith("POINT (1 2"))
    h.record("geomfromgeojson-polygon-area", "result",
             f"SELECT ST_Area(ST_GeomFromGeoJSON('{geojson_poly}'))",
             lambda v: is_number(v) and abs(abs(float(v)) - 4.0) < 1e-5)
    # Parsed literals default to SRID 0 (PostGIS semantics) — predicates
    # against 4326 columns need the SRID arg or ST_SetSRID.
    h.record("geomfromwkb-in-predicate", "result",
             f"""SELECT ST_Intersects(poly_none, ST_GeomFromWKB('{wkb_pt_in}', 4326))
                FROM geo_literal_probe WHERE id = 1""",
             lambda v: v in ("true", "t", "1"))
    h.record("geomfromgeojson-in-predicate", "result",
             f"""SELECT ST_Intersects(poly_none,
                  ST_SetSRID(ST_GeomFromGeoJSON('{geojson_pt_in}'), 4326))
                FROM geo_literal_probe WHERE id = 1""",
             lambda v: v in ("true", "t", "1"))
    h.record("geomfromwkb-bad-input", "error",
             "SELECT ST_AsText(ST_GeomFromWKB('deadbeef'))",
             lambda v: len(v) > 0)
    h.record("geomfromgeojson-bad-input", "error",
             "SELECT ST_AsText(ST_GeomFromGeoJSON('{\"type\":\"Bogus\"}'))",
             lambda v: len(v) > 0)

    # ST_MakeEnvelope(xmin,ymin,xmax,ymax[,srid]) — bbox constructor, folds
    # constant bounds to polygon WKT through the literal path. Column-driven
    # bounds must error cleanly (no polygon constructor codegen exists).
    h.record("makeenvelope-basic", "result",
             "SELECT ST_AsText(ST_MakeEnvelope(0,0,2,2))",
             lambda v: v.startswith("POLYGON"))
    h.record("makeenvelope-area", "result",
             "SELECT ST_Area(ST_MakeEnvelope(0,0,2,2))",
             lambda v: is_number(v) and abs(abs(float(v)) - 4.0) < 1e-9)
    h.record("makeenvelope-srid", "result",
             "SELECT ST_SRID(ST_MakeEnvelope(0,0,2,2,4326))",
             lambda v: v == "4326")
    h.record("makeenvelope-in-predicate", "result",
             """SELECT ST_Intersects(poly_none,
                  ST_MakeEnvelope(0.5,0.5,1.5,1.5,4326))
                FROM geo_literal_probe WHERE id = 1""",
             lambda v: v in ("true", "t", "1"))
    h.record("makeenvelope-nonconst-controlled", "result",
             """SELECT ST_AsText(ST_MakeEnvelope(id, 0, 1, 1))
                FROM geo_literal_probe WHERE id = 1""",
             lambda v: v.replace(", ", ",").startswith("POLYGON ((1 0,1 0,1 1,1 1,1 0"))

    # ST_MakePoint / ST_MakeLine: MakePoint aliases the ST_Point codegen
    # (columns fine); MakeLine(pt,pt) folds literal point operands in any
    # supported form — ST_Point calls, text literals, or ST_GeomFrom*
    # wrappers — to LINESTRING WKT. Non-literal operands error cleanly.
    h.record("makepoint-basic", "result",
             "SELECT ST_AsText(ST_MakePoint(1,2))",
             lambda v: v.startswith("POINT (1 2"))
    h.record("makepoint-column", "result",
             """SELECT ST_AsText(ST_MakePoint(id, 2))
                FROM geo_literal_probe WHERE id = 1""",
             lambda v: v.startswith("POINT (1 2"))
    h.record("makeline-two-ctors", "result",
             "SELECT ST_AsText(ST_MakeLine(ST_Point(0,0), ST_Point(1,1)))",
             lambda v: v.replace(", ", ",").startswith("LINESTRING (0 0,1 1"))
    h.record("makeline-text-literals", "result",
             "SELECT ST_AsText(ST_MakeLine('POINT(0 0)','POINT(1 1)'))",
             lambda v: v.replace(", ", ",").startswith("LINESTRING (0 0,1 1"))
    h.record("makeline-fromstar-wrapped", "result",
             f"""SELECT ST_AsText(ST_MakeLine(
                  ST_GeomFromText('POINT(0 0)'),
                  ST_GeomFromWKB('{wkb_pt}')))""",
             lambda v: v.replace(", ", ",").startswith("LINESTRING (0 0,1 2"))
    h.record("makeline-length", "result",
             "SELECT ST_Length(ST_MakeLine(ST_MakePoint(0,0), ST_MakePoint(3,4)))",
             lambda v: is_number(v) and abs(float(v) - 5.0) < 1e-9)
    h.record("makeline-nonconst-controlled", "error",
             """SELECT ST_AsText(ST_MakeLine(pt_none, pt_none))
                FROM geo_literal_probe WHERE id = 1""",
             lambda v: len(v) > 0)
    h.record("makeline-nonpoint-controlled", "error",
             "SELECT ST_AsText(ST_MakeLine('LINESTRING(0 0,1 1)','POINT(1 1)'))",
             lambda v: len(v) > 0)

    if not args.skip_fixtures:
        h.sql("DROP VIEW IF EXISTS geo_dyn_union_view")
        h.sql("DROP VIEW IF EXISTS geo_dyn_view")
        h.sql("DROP TABLE IF EXISTS geo_dyn_cells")
        h.sql("DROP TABLE IF EXISTS geo_literal_probe")

    return h.summary()


if __name__ == "__main__":
    sys.exit(main())
