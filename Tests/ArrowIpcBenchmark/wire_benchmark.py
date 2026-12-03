#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Time sql_execute_df WIRE on a private CPU server. Emit one checked JSON line per RPC."""

import argparse
import hashlib
import json
import os
import time
import uuid
from contextlib import contextmanager

import pyarrow as pa
import pyarrow.compute as pc
from heavydb.common.ttypes import TDeviceType
from heavydb.thrift import Heavy
from heavydb.thrift.ttypes import TArrowTransport, TColumn, TColumnData, TExecuteMode
from thrift.protocol import TBinaryProtocol
from thrift.transport import TSocket, TTransport


DICT = pa.dictionary(pa.int32(), pa.string())
TYPES = {
    "id": pa.int32(),
    "a": DICT,
    "band": DICT,
    "b": DICT,
    "score": pa.int64(),
    "c": DICT,
    "even_flag": pa.bool_(),
    "d": DICT,
}
WIDTHS = {"narrow": ("id", "a"), "wide": tuple(TYPES)}


def fixture(n):
    ids = list(range(n + 1))
    return {
        "id": ids,
        "a": [f"a{i}" for i in ids],
        "band": [f"band{i % 7}" if i else "band-unused" for i in ids],
        "b": [f"b{i * 7}" for i in ids],
        "score": [i * 99991 - 3000000000 for i in ids],
        "c": [f"c{i * 11}" for i in ids],
        "even_flag": [i % 2 == 0 for i in ids],
        "d": [f"d{i * 13}" for i in ids],
    }


@contextmanager
def loaded_table(client, session, data):
    table = "arrow_wire_bench_" + uuid.uuid4().hex
    sql_types = {
        DICT: "TEXT ENCODING DICT(32)",
        pa.int32(): "INTEGER",
        pa.int64(): "BIGINT",
        pa.bool_(): "BOOLEAN",
    }
    definition = ", ".join(f"{k} {sql_types[t]}" for k, t in TYPES.items())

    def sql(statement):
        client.sql_execute(session, statement, False, "", -1, -1)

    # Never claim or remove a pre-existing table, even on a name collision.
    sql(f"CREATE TABLE {table} ({definition});")
    try:
        cols = []
        for k, values in data.items():
            if TYPES[k] == DICT:
                payload = TColumnData(str_col=values)
            else:
                payload = TColumnData(int_col=values)
            cols.append(TColumn(data=payload, nulls=[False] * len(values)))
        client.load_table_binary_columnar(session, table, cols, list(data))
        yield table
    finally:
        sql(f"DROP TABLE {table};")


def verify(payload, names, data, n):
    table = pa.ipc.open_stream(payload).read_all()
    table.validate(full=True)
    if table.column_names != list(names) or table.num_rows != n:
        raise ValueError(f"unexpected result shape: {table.column_names}, {table.num_rows}")
    order = pc.sort_indices(table.column("id"))
    digest = hashlib.sha256()
    sizes = {}
    for name in names:
        col = table.column(name)
        if col.type != TYPES[name] or col.null_count:
            raise ValueError(f"{name}: unexpected type {col.type} or NULL")
        if col.type == DICT:
            # Row zero was loaded but excluded. Only the bulk dictionary retains
            # its unused string, and only when the result has more than 10k rows.
            size = (8 if n > 10000 else 7) if name == "band" else n
            for chunk in col.chunks:
                dictionary = chunk.dictionary
                if len(dictionary) != size or dictionary.null_count:
                    raise ValueError(
                        f"{name}: expected {size} dictionary entries, "
                        f"got {len(dictionary)} (nulls={dictionary.null_count})"
                    )
                if name == "band":
                    has_unused = "band-unused" in dictionary.to_pylist()
                    if has_unused != (n > 10000):
                        raise ValueError("unexpected unused bulk value")
            sizes[name] = size
            col = col.cast(pa.string())
        values = pc.take(col, order).to_pylist()
        if values != data[name][1:]:
            raise ValueError(f"{name}: values differ after ordering by id")
        # Include actual decoded values, field names and wire types, never dictionary IDs.
        item = [name, "dict32_utf8" if TYPES[name] == DICT else str(col.type), values]
        digest.update(json.dumps(item, separators=(",", ":")).encode("ascii") + b"\n")
    return digest.hexdigest(), sizes


def visit(client, session, args):
    client.set_execution_mode(session, TExecuteMode.CPU)
    for n in args.sizes:
        data = fixture(n)
        with loaded_table(client, session, data) as table:
            for width in (reversed(WIDTHS) if args.reverse_width_order else WIDTHS):
                names = WIDTHS[width]
                query = f"SELECT {', '.join(names)} FROM {table} WHERE id > 0;"
                for phase, count in (("warmup", args.warmups), ("measure", args.repeats)):
                    for iteration in range(1, count + 1):
                        start = time.perf_counter_ns()
                        frame = client.sql_execute_df(
                            session, query, TDeviceType.CPU, 0, -1, TArrowTransport.WIRE
                        )
                        elapsed = time.perf_counter_ns() - start
                        digest, sizes = verify(frame.df_buffer, names, data, n)
                        sample = {
                            "label": args.label,
                            "width": width,
                            "n": n,
                            "phase": phase,
                            "iteration": iteration,
                            "ns": elapsed,
                            "rows": n,
                            "bytes": len(frame.df_buffer),
                            "hash": digest,
                            "dict_sizes": sizes,
                            "server_execution_ms": frame.execution_time_ms,
                            "server_arrow_ms": frame.arrow_conversion_time_ms,
                        }
                        print(json.dumps(sample), flush=True)
                        del frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--db", default="heavyai")
    parser.add_argument("--user", default="admin", help="password from HEAVYDB_PASSWORD")
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[8192, 10001, 65536],
        help="result sizes in visit order",
    )
    parser.add_argument("--reverse-width-order", action="store_true")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--label", default="")
    parser.add_argument(
        "--timeout-ms", type=int, default=120000,
        help="Thrift socket timeout in milliseconds (default: 120000)",
    )
    args = parser.parse_args()
    if min(args.sizes) < 7 or max(args.sizes) > 1000000:
        parser.error("require 7..1000000 rows per size")
    if args.warmups < 0 or args.repeats < 1 or args.timeout_ms <= 0:
        parser.error("require nonnegative warmups, positive repeats and positive timeout")
    socket = TSocket.TSocket(args.host, args.port)
    socket.setTimeout(args.timeout_ms)
    transport = TTransport.TBufferedTransport(socket)
    client = Heavy.Client(TBinaryProtocol.TBinaryProtocol(transport))
    transport.open()
    try:
        password = os.getenv("HEAVYDB_PASSWORD", "HyperInteractive")
        session = client.connect(args.user, password, args.db)
        try:
            visit(client, session, args)
        finally:
            client.disconnect(session)
    finally:
        transport.close()


if __name__ == "__main__":
    main()
