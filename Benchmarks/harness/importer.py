# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Import a dataset (directory-per-table Parquet) into HeavyDB.

A table's source is a directory of one or more parquet files (file names are
not assumed) or a single file.  Modes:
  native   CREATE TABLE + COPY FROM (data is imported into HeavyDB storage)
  foreign  CREATE FOREIGN TABLE over the parquet path (no import step)
"""

import re
import time
from pathlib import Path

from .parquet_schema import read_column_types, read_num_rows


def sql_str(text):
    """Text for inside a single-quoted SQL literal."""
    return str(text).replace("'", "''")


def path_filter_regex(glob):
    """Glob (e.g. '*.parquet') -> regex for HeavyDB's regex_path_filter option, so stray
    non-data files in a table directory (logs, .jsonl, _SUCCESS) are ignored. The regex is
    matched against the whole path, so it covers the file name only and skips hidden or
    '_'-prefixed names (AppleDouble '._x.parquet', Spark '_temporary')."""
    name = "".join("[^/]*" if c == "*" else "[^/]" if c == "?" else re.escape(c) for c in glob)
    return ".*/(?![._])" + name + "$"


def _natural(p):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]


def table_files(root, table):
    p = Path(root) / table.path
    if p.is_file():
        return [p]
    files = sorted((f for f in p.glob(table.glob) if not f.name.startswith((".", "_"))), key=_natural)
    if not files:
        raise SystemExit("no files matching %s in %s" % (table.glob, p))
    return files


_CONV = re.compile(r'Conversion from Parquet type "(.+?)" to HeavyDB type "(.+?)" is not allowed'
                   r".*?Parquet column: (\w+)", re.S)
_PARQUET_TO_HEAVY = {"INT32": "INTEGER", "INT64": "BIGINT", "INT16": "SMALLINT", "INT8": "TINYINT",
                     "DOUBLE": "DOUBLE", "FLOAT": "FLOAT", "DATE": "DATE", "BOOLEAN": "BOOLEAN"}
_DECIMAL = re.compile(r"Decimal\(precision=(\d+), scale=(\d+)\)", re.I)


def heavy_type_for(parquet_type):
    m = _DECIMAL.search(parquet_type)
    if m:
        return "DECIMAL(%s,%s)" % m.groups()
    return _PARQUET_TO_HEAVY.get(parquet_type.strip().upper())


_COL_DEF = r"(\b%s\s+)(DECIMAL\s*\(\s*\d+\s*,\s*\d+\s*\)|\w+)"  # "<col> <type>" in a CREATE TABLE


def adjust_ddl(ddl, error):
    """Return (new_ddl, description) changing the offending column to the Parquet type,
    or None if the error is not a type-conversion error we can fix."""
    m = _CONV.search(str(error))
    if not m:
        return None
    parquet_type, old, col = m.groups()
    new = heavy_type_for(parquet_type)
    if not new:
        return None
    pat = re.compile(_COL_DEF % re.escape(col), re.I)
    if not pat.search(ddl):
        return None
    return pat.sub(lambda mo: mo.group(1) + new, ddl, count=1), "%s %s -> %s" % (col, old, new)


_DECIMAL_TYPE = re.compile(r"DECIMAL\((\d+),\s*(\d+)\)")
MAX_DECIMAL_PRECISION = 18  # HeavyDB's limit; COPY cannot narrow a wider Parquet decimal


def check_decimal_precision(table, file):
    """Fail early, with a clear message, for Parquet decimals HeavyDB cannot hold."""
    for col, typ in (read_column_types(file) or {}).items():
        m = _DECIMAL_TYPE.match(typ or "")
        if m and int(m.group(1)) > MAX_DECIMAL_PRECISION:
            raise SystemExit(
                "table %s: column %s is DECIMAL(%s,%s) in %s, but HeavyDB supports a precision of "
                "at most %d and cannot load a wider Parquet decimal into a narrower column. "
                "Rewrite the dataset with decimal(<=%d,s) or double columns."
                % (table, col, m.group(1), m.group(2), file.name,
                   MAX_DECIMAL_PRECISION, MAX_DECIMAL_PRECISION))


def ddl_columns(ddl):
    """Column names of a CREATE TABLE statement, in order (lower-case)."""
    depth, cur, items = 0, [], []
    for c in ddl[ddl.index("(") + 1:]:
        if c == "(":
            depth += 1
        elif c == ")":
            if depth == 0:
                break
            depth -= 1
        if c == "," and depth == 0:
            items.append("".join(cur))
            cur = []
        else:
            cur.append(c)
    items.append("".join(cur))
    return [i.split()[0].strip('"').lower() for i in items
            if i.split() and i.split()[0].upper() != "SHARD"]


def check_column_order(table, ddl, files):
    """COPY maps Parquet columns to table columns by position: fail if a file has the schema's
    columns in another order (files with different column names are loaded positionally)."""
    want = ddl_columns(ddl)
    for f in files:
        cols = read_column_types(f)
        have = [c.lower() for c in cols] if cols else []
        if have != want and sorted(have) == sorted(want):
            raise SystemExit(
                "table %s: %s has the schema's columns in a different order, but COPY maps "
                "columns by position.\n  file:   %s\n  schema: %s\nPass a --schema file with "
                "the columns in the file's order." % (table, f.name, ", ".join(have), ", ".join(want)))


def adapt_ddl_to_files(ddl, first_file):
    """Set numeric/date column types in ddl to the types stored in the Parquet file.

    Returns (new_ddl, ["col OLD -> NEW", ...]).  Text columns keep the benchmark's declared
    encoding; columns missing from the file or in unreadable files are left alone.
    """
    types = read_column_types(first_file)
    changes = []
    if not types:
        return ddl, changes
    for col, new in types.items():
        if not new:
            continue
        m = re.search(_COL_DEF % re.escape(col), ddl, re.I)
        if not m:
            continue
        old = re.sub(r"\s+", "", m.group(2)).upper()
        if old != new.upper():
            ddl = ddl[:m.start(2)] + new + ddl[m.end(2):]
            changes.append("%s %s -> %s" % (col, old, new))
    return ddl, changes


def import_dataset(bench, client, runtime, data_root, mode="native", log=print, adapt_types=True,
                   stats=None):
    """Create and load all tables; return {table: {seconds, files, bytes, rows, adjusted}}.

    HeavyDB does not convert Parquet column types on import.  When adapt_types is set,
    numeric/date column types in the benchmark schema are first set from the Parquet
    footer of the table's first file, and, as a fallback, a conversion error makes the importer change that column of the benchmark schema to
    the dataset's Parquet type and retry, so one schema.sql serves datasets that store
    keys as int32/int64 or money as double/decimal(p,s).  Adjustments are recorded in the report.
    The conversion-error fallback applies to native imports only: CREATE FOREIGN TABLE does not
    validate column types, so in foreign mode a mismatch only fails the queries that read the column.
    """
    schemas = bench.schema_statements()
    stats = {} if stats is None else stats  # filled in place, so a failure keeps the tables done so far
    for t in bench.tables:
        if t.name.lower() not in schemas:
            raise SystemExit("table %s has no CREATE TABLE in %s" % (t.name, bench.schema_file))
        files = table_files(data_root, t)
        check_column_order(t.name, schemas[t.name.lower()], files)
        check_decimal_precision(t.name, files[0])
        src = Path(data_root) / t.path
        ddl_native, adjusted = schemas[t.name.lower()], []
        if adapt_types:  # take column types from the data itself
            ddl_native, adjusted = adapt_ddl_to_files(ddl_native, files[0])
        for _ in range(64):
            client.execute("DROP TABLE IF EXISTS %s;" % t.name)
            t0 = time.perf_counter()  # only the attempt that succeeds counts as the import time
            try:
                rows = _load(client, runtime, t, src, files, ddl_native, mode)
                break
            except Exception as e:
                fix = adjust_ddl(ddl_native, e) if adapt_types else None
                if not fix:
                    if "Conversion from Parquet type" in str(e):
                        raise SystemExit("%s\n\nThe dataset's Parquet column types differ from the "
                                         "benchmark schema and could not be adapted; pass a matching "
                                         "--schema file." % e)
                    raise
                ddl_native, change = fix
                adjusted.append(change)
        else:
            raise SystemExit("too many schema adjustments for table %s" % t.name)
        if rows is not None and not client.runtime.dry_run:
            _check_row_count(t.name, rows, files)
        stats[t.name] = {"seconds": time.perf_counter() - t0, "files": len(files),
                         "bytes": sum(f.stat().st_size for f in files), "rows": rows,
                         "adjusted": adjusted}
        log("  %-10s %2d file(s) %8.1f MB %12s rows  %7.2fs%s" % (
            t.name, len(files), stats[t.name]["bytes"] / 1e6,
            "-" if rows is None else format(rows, ","), stats[t.name]["seconds"],
            ("  [column types adapted: %s]" % "; ".join(adjusted)) if adjusted else ""))
    return stats


def _load(client, runtime, t, src, files, ddl_native, mode):
    if mode == "foreign":
        ddl = re.sub(r"^CREATE\s+TABLE", "CREATE FOREIGN TABLE", ddl_native, flags=re.I)
        ddl = ddl.rstrip().rstrip(";")
        opts = "file_path='%s'" % sql_str(runtime.server_path(src))
        if src.is_dir():
            opts += ", regex_path_filter='%s'" % path_filter_regex(t.glob)
        ddl += " SERVER default_local_parquet WITH (%s);" % opts
        client.execute(ddl)
        return None
    client.execute(ddl_native)
    return _copy(client, runtime, t, src, files)


_COPY_RESULT = re.compile(r"Loaded:\s*(\d+)\s*recs,\s*Rejected:\s*(\d+)\s*recs")


class ImportRejected(RuntimeError):
    """COPY did not load exactly the rows the source holds (rejected rows, a loader failure,
    or files the harness did not expect)."""


def _check_row_count(table, loaded, files):
    """COPY must have loaded exactly the rows the matched files hold (footer num_rows)."""
    counts = [read_num_rows(f) for f in files]
    if None in counts:
        return  # a footer could not be read: nothing to compare with
    expected = sum(counts)
    if loaded != expected:
        raise ImportRejected(
            "COPY into %s loaded %d rows but the %d matched file(s) hold %d: the directory may "
            "contain subdirectories or other parquet files that COPY also reads"
            % (table, loaded, len(files), expected))


def _copy_checked(client, table, sql):
    """Run one COPY; return the rows loaded, raising ImportRejected on any rejected row."""
    if client.runtime.dry_run:
        client.execute(sql)
        return 0
    out = client.execute(sql).output
    if "Loader Failed due to" in out:
        raise ImportRejected("COPY into %s failed: %s" % (table, out.strip()))
    m = _COPY_RESULT.search(out)
    if not m:
        raise ImportRejected("COPY into %s: could not read the load result from:\n%s"
                             % (table, out.strip()))
    loaded, rejected = int(m.group(1)), int(m.group(2))
    if rejected:
        raise ImportRejected("COPY into %s rejected %d row(s) (loaded %d)" % (table, rejected, loaded))
    return loaded


def _copy(client, runtime, table, src, files):
    """COPY the table's parquet data; return the number of rows loaded."""
    opts = "WITH (source_type='parquet_file'%s)" % (
        ", regex_path_filter='%s'" % path_filter_regex(table.glob) if src.is_dir() else "")
    whole = "COPY %s FROM '%s' %s;" % (table.name, sql_str(runtime.server_path(src)), opts)
    if src.is_file():
        return _copy_checked(client, table.name, whole)
    try:  # whole directory in one COPY
        return _copy_checked(client, table.name, whole)
    except ImportRejected:
        raise  # data was rejected: do not paper over it with a file-by-file retry
    except Exception as e:  # fall back to appending file by file
        if "Conversion from Parquet type" in str(e):
            raise  # a schema problem, not a directory problem: let the caller adapt the schema
        print("    directory COPY failed (%s); importing file by file" % str(e).splitlines()[-1][:100])
        client.execute("TRUNCATE TABLE %s;" % table.name)
        return sum(_copy_checked(client, table.name,
                                 "COPY %s FROM '%s' WITH (source_type='parquet_file');"
                                 % (table.name, sql_str(runtime.server_path(f)))) for f in files)
