# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the harness; none needs a server.

  python3 -m unittest discover -s Benchmarks/tests

Tests that need pyarrow/pandas/sqlglot (requirements-verify.txt) are skipped without them.
"""

import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness import importer, parquet_schema, runner  # noqa: E402
from harness.client import SqlError  # noqa: E402
from harness.sqltext import split_statements  # noqa: E402

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa = None

try:
    import pandas as pd
    from harness import verify
except ImportError:
    verify = None


class SplitStatements(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(split_statements("select 1; select 2"), ["select 1;", "select 2;"])

    def test_semicolon_and_dashes_in_literal(self):
        self.assertEqual(split_statements("select 'a;b--c'; select 2;"),
                         ["select 'a;b--c';", "select 2;"])

    def test_comments_dropped(self):
        got = split_statements("-- x; y\nselect 1 /* ; */ + 1;")
        self.assertEqual(len(got), 1)
        self.assertNotIn("--", got[0])
        self.assertNotIn("/*", got[0])

    def test_quoted_identifier(self):
        self.assertEqual(split_statements('select "a;b" from t;'), ['select "a;b" from t;'])

    def test_empty(self):
        self.assertEqual(split_statements("  -- nothing\n"), [])


class ImporterText(unittest.TestCase):
    def test_sql_str_doubles_quotes(self):
        self.assertEqual(importer.sql_str("/data/o'brien"), "/data/o''brien")

    def test_path_filter_matches_whole_path_and_skips_hidden(self):
        rx = re.compile(importer.path_filter_regex("lineitem*.parquet"))
        self.assertTrue(rx.fullmatch("/data/lineitem/lineitem-1.parquet"))
        self.assertFalse(rx.fullmatch("/data/lineitem/._lineitem-1.parquet"))
        self.assertFalse(rx.fullmatch("/data/lineitem/_tmp/x.parquet"))
        self.assertFalse(rx.fullmatch("/data/lineitem/lineitem-1.parquet.crc"))

    def test_glob_not_starting_with_star(self):
        rx = re.compile(importer.path_filter_regex("part.*.parquet"))
        self.assertTrue(rx.fullmatch("/d/part/part.0.parquet"))


@unittest.skipIf(pa is None, "pyarrow not installed")
class ParquetFooter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, name, table):
        path = Path(self.tmp.name) / name
        pq.write_table(table, path)
        return path

    def test_num_rows(self):
        path = self.write("a.parquet", pa.table({"x": list(range(1234))}))
        self.assertEqual(parquet_schema.read_num_rows(path), 1234)

    def test_types(self):
        import decimal
        t = pa.table({
            "i8": pa.array([1], pa.int8()), "i16": pa.array([1], pa.int16()),
            "i32": pa.array([1], pa.int32()), "i64": pa.array([1], pa.int64()),
            "u8": pa.array([1], pa.uint8()), "u16": pa.array([1], pa.uint16()),
            "u32": pa.array([1], pa.uint32()),
            "f": pa.array([1.0], pa.float32()), "d": pa.array([1.0], pa.float64()),
            "dec": pa.array([decimal.Decimal("1.50")], pa.decimal128(12, 2)),
            "s": pa.array(["a"]), "b": pa.array([True]),
        })
        types = parquet_schema.read_column_types(self.write("t.parquet", t))
        got = {k.lower(): str(v).upper() for k, v in dict(types).items()}
        self.assertEqual(got["i8"], "TINYINT")
        self.assertEqual(got["i16"], "SMALLINT")
        self.assertEqual(got["i64"], "BIGINT")
        # unsigned columns map to the narrowest signed type that loads exactly
        self.assertEqual(got["u8"], "SMALLINT")
        self.assertEqual(got["u16"], "INTEGER")
        self.assertEqual(got["u32"], "BIGINT")
        self.assertEqual(got["dec"], "DECIMAL(12,2)")
        self.assertEqual(got["d"], "DOUBLE")


class FakeRuntime:
    def check_alive(self):
        pass


class FakeClient:
    """Raises/returns per call, to drive runner.run_queries."""

    def __init__(self, behaviour):
        self.runtime, self.behaviour, self.timeouts = FakeRuntime(), behaviour, []

    def execute(self, sql, timeout=None, rows=False):
        self.timeouts.append(timeout)
        return self.behaviour(sql)


class Result:
    exec_ms = total_ms = 1.0
    rows, digest, table = 1, "d", None


class RunnerTimeout(unittest.TestCase):
    def run_q(self, behaviour, **kw):
        logs = []
        out = runner.run_queries(None, FakeClient(behaviour), [("q1", "a"), ("q2", "b"), ("q3", "c")],
                                 1, 0, log=logs.append, **kw)
        return out, logs

    def test_timeout_is_passed_through(self):
        client = FakeClient(lambda sql: Result())
        runner.run_queries(None, client, [("q1", "a")], 2, 1, log=lambda *_: None, timeout=30)
        self.assertEqual(client.timeouts, [30, 30, 30])

    def test_timeout_fails_the_query_and_skips_the_rest(self):
        def behaviour(sql):
            if sql == "b":
                raise subprocess.TimeoutExpired("heavysql", 5)
            return Result()
        out, _ = self.run_q(behaviour, timeout=5)
        self.assertEqual([r["status"] for r in out], ["ok", "error", "skipped"])
        self.assertIn("timed out after 5 s", out[1]["error"])

    def test_sql_error_with_live_server_continues(self):
        def behaviour(sql):
            if sql == "b":
                raise SqlError("bad")
            return Result()
        out, _ = self.run_q(behaviour)
        self.assertEqual([r["status"] for r in out], ["ok", "error", "ok"])


@unittest.skipIf(verify is None or pa is None, "pandas/pyarrow/sqlglot not installed")
class Verification(unittest.TestCase):
    SQL = "select a, b from t order by a"

    def frame(self, **cols):
        return pd.DataFrame(cols)

    def check(self, expected, rows, sql=None):
        import decimal  # noqa: F401
        decimals = verify.decimal_columns(expected)
        exp = verify.decimals_to_float(expected)
        from harness.result_comparison import compare_result_frames
        actual, types = verify.frame_from_rows(rows, exp, decimals)
        compare_result_frames(actual, exp, sql or self.SQL, types)

    def test_integer_and_string_exact(self):
        exp = self.frame(a=[1, 2], b=["x", "y"])
        self.check(exp, [["1", "x"], ["2", "y"]])
        with self.assertRaises(AssertionError):
            self.check(exp, [["1", "x"], ["2", "z"]])

    def test_decimal_gets_decimal_tolerance_double_does_not(self):
        import decimal
        rows = [["1", "25.5"], ["2", "26.5"]]  # every cell prints with one decimal
        # a Decimal reference: half a unit of the printed digit (0.05) is allowed
        dec = self.frame(a=[1, 2], b=[decimal.Decimal("25.54"), decimal.Decimal("26.50")])
        self.check(dec, rows)
        # the same numbers as a double reference: printing with one decimal is not a decimal
        dbl = self.frame(a=[1, 2], b=[25.54, 26.5])
        with self.assertRaises(AssertionError):
            self.check(dbl, rows)

    def test_row_count_mismatch(self):
        exp = self.frame(a=[1, 2], b=["x", "y"])
        with self.assertRaises(AssertionError):
            self.check(exp, [["1", "x"]])

    def test_empty_result_against_rows_fails(self):
        exp = self.frame(a=[1], b=["x"])
        v = verify.Verifier(tempfile.mkdtemp())
        exp.to_parquet(Path(v.dir) / "q99.parquet")
        self.assertEqual(v.check("q99", self.SQL, [])["status"], verify.FAILED)

    def test_xfail_downgrades_a_failure(self):
        exp = self.frame(a=[1], b=["x"])
        d = tempfile.mkdtemp()
        exp.to_parquet(Path(d) / "q99.parquet")
        v = verify.Verifier(d, {"q99": "known"})
        self.assertEqual(v.check("q99", self.SQL, [["2", "x"]])["status"], verify.XFAIL)
        self.assertEqual(v.check("q99", self.SQL, [["1", "x"]])["status"], verify.PASSED)

    def test_fixed_scale(self):
        self.assertEqual(verify._fixed_scale(["1.50", "2.25", None]), 2)
        self.assertIsNone(verify._fixed_scale(["1.5", "2.25"]))
        self.assertIsNone(verify._fixed_scale(["1", "2"]))


if __name__ == "__main__":
    unittest.main()
