# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SQL client over HeavyDB's Thrift API (pyheavydb), an alternative to running heavysql.

Same interface as client.HeavySqlClient (execute() returning a Result, SqlError for a failed
statement), but over one connection to the server's port, which the runtime must expose on
localhost. Result rows are typed by the server and formatted here the way heavysql prints them,
so the digest and the verifier see the same kind of text. Needs the `heavyai` package.
"""

import datetime
import hashlib
import time

import heavyai
from heavydb.common.ttypes import TDatumType
from heavydb.thrift.ttypes import TDBException
from thrift.Thrift import TException

from .client import Result, SqlError
from .sqltext import split_statements

_EPOCH = datetime.datetime(1970, 1, 1)
_INTS = {TDatumType.TINYINT, TDatumType.SMALLINT, TDatumType.INT, TDatumType.BIGINT}
OUTPUT_ROWS = 1000  # rows kept as text in Result.output (enough for COPY's one-line result)


def _format_column(col, desc):
    """A Thrift column as a list of strings (None for NULL), formatted like heavysql."""
    t, scale = desc.col_type.type, desc.col_type.scale
    d = col.data
    if t in _INTS:
        vals = [str(v) for v in d.int_col]
    elif t == TDatumType.BOOL:
        vals = ["true" if v else "false" for v in d.int_col]
    elif t == TDatumType.DECIMAL:  # the server sends DECIMAL as a double
        vals = ["%.*f" % (scale, v) for v in d.real_col]
    elif t == TDatumType.FLOAT:
        vals = ["%.7g" % v for v in d.real_col]  # heavysql prints a FLOAT with 7 significant digits
    elif t == TDatumType.DOUBLE:
        vals = ["%.16g" % v for v in d.real_col]  # and a DOUBLE with 16
    elif t == TDatumType.STR:
        vals = list(d.str_col)
    elif t in (TDatumType.DATE, TDatumType.TIMESTAMP, TDatumType.TIME):
        if t == TDatumType.TIMESTAMP and desc.col_type.precision:
            raise SqlError("result column %s is TIMESTAMP(%d): sub-second precision is not "
                           "supported by --client thrift (use heavysql)"
                           % (desc.col_name, desc.col_type.precision))
        fmt = {TDatumType.DATE: "%Y-%m-%d", TDatumType.TIMESTAMP: "%Y-%m-%d %H:%M:%S",
               TDatumType.TIME: "%H:%M:%S"}[t]
        vals = [(_EPOCH + datetime.timedelta(seconds=v)).strftime(fmt) for v in d.int_col]
    else:
        raise SqlError("result column %s has an unsupported type (%s)" % (
            desc.col_name, TDatumType._VALUES_TO_NAMES.get(t, t)))
    # a NULL has a placeholder in the data arrays: use the null flags
    return [None if isnull else v for v, isnull in zip(vals, col.nulls)]


class ThriftClient:
    def __init__(self, runtime):
        self.runtime = runtime
        self._con = None

    def _connection(self):
        if self._con is None:
            rt = self.runtime
            self._con = heavyai.connect(user=rt.user, password=rt.password, host="localhost",
                                        port=rt.port, dbname=rt.db, protocol="binary")
        return self._con

    def close(self):
        con, self._con = self._con, None
        if con is not None:
            try:
                con.close()
            except Exception:  # the server may be gone already
                pass

    def server_version(self):
        try:
            return self._connection()._client.get_version()
        except Exception:
            return None

    def execute(self, sql, timeout=None, rows=False):
        """Run SQL and return the Result of the last statement (see HeavySqlClient.execute).

        timeout (seconds) becomes the socket timeout of the connection for this call; on expiry
        the call fails like a lost connection (RuntimeError), since the server's answer is lost.
        With rows=True the last statement's rows are in Result.table (strings, None for NULL).
        """
        stmts = split_statements(sql)
        if not stmts:
            raise SqlError("empty SQL statement")
        for stmt in stmts[:-1]:
            self._execute_one(stmt, timeout)
        return self._execute_one(stmts[-1], timeout, rows)

    def _set_timeout(self, con, timeout):
        """Socket timeout (None = none) under the buffered transport the heavyai package builds."""
        sock = getattr(con._client._iprot.trans, "_TBufferedTransport__trans", None)
        if hasattr(sock, "setTimeout"):
            sock.setTimeout(None if timeout is None else timeout * 1000)

    def _execute_one(self, sql, timeout=None, rows=False):
        if self.runtime.dry_run:
            print("DRY-RUN: thrift <<< %s" % sql.replace("\n", " ")[:120])
            return Result()
        con = self._connection()
        self._set_timeout(con, timeout)
        t0 = time.perf_counter()
        try:
            q = con._client.sql_execute(con._session, sql, True, None, -1, -1)
        except TDBException as e:
            raise SqlError("%s\n%s" % (sql[:300], e.error_msg))
        except (TException, OSError, EOFError) as e:  # connection lost, not a SQL error
            raise RuntimeError("lost the connection to the server: %s: %s" % (type(e).__name__, e))
        wall = (time.perf_counter() - t0) * 1000
        res = Result(wall_ms=wall, exec_ms=float(q.execution_time_ms), total_ms=float(q.total_time_ms))
        cols = q.row_set.columns or []
        cells = [_format_column(c, d) for c, d in zip(cols, q.row_set.row_desc)]
        table = [list(r) for r in zip(*cells)]
        res.rows = len(table)
        lines = ["|".join("NULL" if v is None else v for v in r) for r in table]
        res.digest = hashlib.sha256("\n".join(sorted(lines)).encode()).hexdigest()[:16]
        if len(lines) <= OUTPUT_ROWS:
            res.output = "\n".join(lines)
        if rows:
            res.table = table
        return res
