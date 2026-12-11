# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time


def run_smoke_test(initheavy, heavydb, heavysql):
    build_root = Path(heavydb).resolve().parent.parent
    for relative_path in ("ThirdParty/gdal/gdalvrt.xsd", "ThirdParty/proj/proj.db"):
        if not (build_root / relative_path).is_file():
            raise RuntimeError(f"Missing runtime data file {build_root / relative_path}")

    with tempfile.TemporaryDirectory(prefix="heavydb-smoke-") as directory:
        workdir = Path(directory)
        data = workdir / "database"
        data.mkdir()
        subprocess.run([initheavy, data], cwd=workdir, check=True, timeout=60)

        with socket.socket() as binary, socket.socket() as http, socket.socket() as calcite:
            for listener in (binary, http, calcite):
                listener.bind(("127.0.0.1", 0))
            port, http_port, calcite_port = (
                listener.getsockname()[1] for listener in (binary, http, calcite)
            )

        log_path = workdir / "server.log"
        with log_path.open("w") as log:
            server = subprocess.Popen(
                [heavydb, "--cpu-only", "--data", data, "--port", str(port),
                 "--http-port", str(http_port), "--calcite-port", str(calcite_port),
                 "--enable-http-binary-server=false"],
                cwd=workdir, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
            try:
                deadline = time.monotonic() + 60
                while server.poll() is None and time.monotonic() < deadline:
                    try:
                        with socket.create_connection(("127.0.0.1", port), timeout=1):
                            break
                    except OSError:
                        time.sleep(0.25)
                else:
                    raise RuntimeError("HeavyDB never opened its Thrift port")

                client = subprocess.run(
                    [heavysql, "heavyai", "--server", "127.0.0.1", "--port", str(port),
                     "--user", "admin", "--passwd", "HyperInteractive", "--quiet",
                     "--history", workdir / "history"],
                    input="CREATE TABLE smoke (x INTEGER);\n"
                          "INSERT INTO smoke VALUES (13);\n"
                          "INSERT INTO smoke VALUES (29);\n"
                          "SELECT SUM(x) FROM smoke;\n"
                          "SELECT CAST(APPROX_MEDIAN(x) AS BIGINT) FROM smoke;\n"
                          "SELECT OVERLAY('ABCDE' PLACING 'XY' FROM 4 FOR 10);\n"
                          "SELECT CASE WHEN COUNT(*) > 0 THEN 'geo sample loaded' "
                          "ELSE 'empty geo sample' END FROM heavyai_us_states;\n",
                    text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    cwd=workdir, check=True, timeout=30,
                )
                output_lines = client.stdout.splitlines()
                expected_lines = {"42", "21", "ABCXY", "geo sample loaded"}
                if not expected_lines.issubset(output_lines):
                    raise RuntimeError(f"Unexpected SQL results:\n{client.stdout}")
            except Exception:
                print(log_path.read_text(errors="replace"), file=sys.stderr)
                raise
            finally:
                if server.poll() is None:
                    server.terminate()
                    try:
                        server.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        pass
                # If startup failed, its Calcite child may still be in the group.
                try:
                    os.killpg(server.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                server.wait()


if __name__ == "__main__":
    run_smoke_test(*sys.argv[1:])
