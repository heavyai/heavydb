#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate, load, and run a TPC-H workload against HeavyDB."""

import argparse
import hashlib
import json
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

TABLES = ("region", "nation", "supplier", "customer", "part", "partsupp", "orders", "lineitem")


def sql_string(value):
    return "'" + str(value).replace("'", "''") + "'"


def prepare(args):
    import duckdb

    output = args.dataset.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        scratch = Path(scratch)
        dataset = scratch / "dataset"
        queries = dataset / "queries"
        queries.mkdir(parents=True)
        with duckdb.connect(str(scratch / "tpch.duckdb")) as db:
            db.execute(f"SET threads = {args.threads}")
            if args.tpch_extension:
                db.execute("LOAD " + sql_string(args.tpch_extension.resolve()))
            else:
                db.execute("INSTALL tpch")
                db.execute("LOAD tpch")
            db.execute(f"CALL dbgen(sf={args.scale_factor})")
            for number, query in db.execute("SELECT * FROM tpch_queries()").fetchall():
                (queries / f"q{number:02d}.sql").write_text(query)
            schema = {}
            for table in TABLES:
                columns = db.execute(f"DESCRIBE {table}").fetchall()
                schema[table] = [
                    f"{name} " + ("TEXT" if kind == "VARCHAR" else kind)
                    + (" NOT NULL" if nullable == "NO" else "")
                    + (" ENCODING DICT(32)" if kind == "VARCHAR" else "")
                    for name, kind, nullable, *_ in columns
                ]
                # Keep queries, schema and data together for identical inputs on both builds.
                db.execute(
                    f"COPY {table} TO {sql_string(dataset / (table + '.parquet'))}"
                    " (FORMAT PARQUET, COMPRESSION SNAPPY)"
                )
        (dataset / "manifest.json").write_text(
            json.dumps({"scale_factor": args.scale_factor, "duckdb": duckdb.__version__,
                        "schema": schema}, indent=2) + "\n"
        )
        dataset.rename(output)
    print(output)


@contextmanager
def session(args):
    from heavydb.thrift import Heavy
    from heavydb.thrift.ttypes import TDBException
    from thrift.protocol import TBinaryProtocol
    from thrift.transport import TSocket, TTransport

    socket = TSocket.TSocket(args.host, args.port)
    socket.setTimeout(args.timeout * 1000)
    transport = TTransport.TBufferedTransport(socket)
    client = Heavy.Client(TBinaryProtocol.TBinaryProtocol(transport))
    transport.open()
    try:
        session_id = client.connect(args.user, os.environ["HEAVYDB_PASSWORD"], args.database)
        try:
            yield client, session_id
        except TDBException as error:
            # Thrift's immutable exception cannot be re-raised by contextlib.
            raise RuntimeError(error.error_msg) from error
        finally:
            client.disconnect(session_id)
    finally:
        transport.close()


def load(args):
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    server_dir = args.server_dataset if args.server_dataset else args.dataset.resolve()
    with session(args) as (client, session_id):
        for table in TABLES:
            fields = ", ".join(
                field.replace(" ENCODING DICT(32) NOT NULL", " NOT NULL ENCODING DICT(32)")
                for field in manifest["schema"][table]
            )
            client.sql_execute(session_id, f"CREATE TABLE {table} ({fields});", True, "", -1, -1)
            path = sql_string(server_dir / f"{table}.parquet")
            client.sql_execute(
                session_id, f"COPY {table} FROM {path} WITH (source_type='parquet_file');",
                True, "", -1, -1
            )
            print(f"Loaded {table}", flush=True)
        for sql_file in args.after_load_sql:
            client.sql_execute(session_id, sql_file.read_text(), True, "", -1, -1)


def run(args):
    from heavydb.thrift.ttypes import TDBException, TExecuteMode
    from thrift import TSerialization

    manifest = json.loads((args.dataset / "manifest.json").read_text())
    queries = {
        number: (args.dataset / "queries" / f"q{number:02d}.sql").read_text()
        for number in args.queries
    }
    failures = 0
    with args.results.open("x") as log, session(args) as (client, session_id):
        client.set_execution_mode(session_id, getattr(TExecuteMode, args.device.upper()))
        for repeat in range(1, args.repeats + 1):
            for number, query in queries.items():
                nonce = f"quent-tpch-q{number:02d}"
                record = {"scale_factor": manifest["scale_factor"], "device": args.device,
                          "repetition": repeat, "query": number}
                start = time.perf_counter_ns()
                try:
                    result = client.sql_execute(session_id, query, True, nonce, -1, -1)
                except TDBException as error:
                    client_ms = (time.perf_counter_ns() - start) / 1_000_000
                    record.update(status="error", error=str(error))
                    failures += 1
                else:
                    client_ms = (time.perf_counter_ns() - start) / 1_000_000
                    record.update(
                        status="ok", execution_ms=result.execution_time_ms,
                        server_ms=result.total_time_ms,
                        result_sha256=hashlib.sha256(
                            TSerialization.serialize(result.row_set)
                        ).hexdigest()
                    )
                record["client_ms"] = client_ms
                print(json.dumps(record), file=log, flush=True)
                print(f"Q{number:02d} rep {repeat}: {record['status']}", flush=True)
    return bool(failures)


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    generate = commands.add_parser("prepare")
    generate.set_defaults(action=prepare)
    generate.add_argument("dataset", type=Path)
    generate.add_argument("--scale-factor", type=int, choices=(1, 10, 100), required=True)
    generate.add_argument("--threads", type=positive, default=4)
    generate.add_argument("--tpch-extension", type=Path)

    connection = argparse.ArgumentParser(add_help=False)
    connection.add_argument("dataset", type=Path)
    connection.add_argument("--host", default="127.0.0.1")
    connection.add_argument("--port", type=positive, default=6274)
    connection.add_argument("--database", required=True)
    connection.add_argument("--user", default="admin")
    connection.add_argument("--timeout", type=positive, default=3600)

    loader = commands.add_parser("load", parents=[connection])
    loader.set_defaults(action=load)
    loader.add_argument("--server-dataset", type=Path)
    loader.add_argument("--after-load-sql", type=Path, action="append", default=[])

    runner = commands.add_parser("run", parents=[connection])
    runner.set_defaults(action=run)
    runner.add_argument("--queries", nargs="+", type=int, choices=range(1, 23),
                        default=list(range(1, 23)))
    runner.add_argument("--repeats", type=positive, default=1)
    runner.add_argument("--device", choices=("cpu", "gpu"), required=True)
    runner.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    return args.action(args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
