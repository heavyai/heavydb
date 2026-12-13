#!/usr/bin/env python3
"""Capture cuGeo bridge answers — runs ON the host (scp the suite first).
One heavysql call per probe: per-probe errors are data, and a server crash
on one probe doesn't corrupt the rest (the crash is itself a finding).

Usage on host:
  python3 capture_cugeo.py probes_all.sql outdir <heavysql-path> <port>
Writes answers_cugeo.csv: key,status,value.
"""

import csv
import os
import subprocess
import sys


def run_sql(sql, heavysql, port):
    return subprocess.run(
        [heavysql, "-s", "localhost", "--port", str(port),
         "-u", "admin", "-p", "HyperInteractive", "--quiet"],
        input=sql + "\n", capture_output=True, text=True, timeout=60)


def norm(v):
    v = v.strip()
    if v in ("t", "true"):
        return "TRUE"
    if v in ("f", "false"):
        return "FALSE"
    return v


def main():
    probes = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    outdir, heavysql, port = sys.argv[2], sys.argv[3], int(sys.argv[4])
    os.makedirs(outdir, exist_ok=True)
    # Fixture setup: load exact-coordinate tables before probing when the
    # suite ships setup_fixtures.sql beside the probes file.
    setup_path = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])),
                              "setup_fixtures.sql")
    if os.path.exists(setup_path):
        for stmt in (l.strip() for l in open(setup_path) if l.strip()):
            p = run_sql(stmt, heavysql, port)
            if p.returncode != 0:
                print("SETUP FAILED: %s -> %s"
                      % (stmt[:80], p.stderr.strip()[-120:]), flush=True)
                return
        print("fixtures loaded", flush=True)
    rows, crashed = [], 0
    for i, sql in enumerate(probes):
        key = sql.split("'")[1]
        try:
            p = run_sql(sql, heavysql, port)
        except subprocess.TimeoutExpired:
            rows.append((key, "timeout", ""))
            continue
        if p.returncode != 0:
            if "Connection refused" in p.stderr or "connect" in p.stderr.lower():
                crashed += 1
                if crashed > 2:
                    rows.append((key, "server-down", ""))
                    break
            rows.append((key, "error", p.stderr.strip().split("\n")[-1][:160]))
            continue
        lines = [l for l in p.stdout.splitlines() if l.strip()]
        # heavysql --quiet prints the pipe-separated row(s): k|v
        if len(lines) == 1 and "|" in lines[0]:
            rows.append((key, "ok", norm(lines[0].split("|")[-1])))
        else:
            rows.append((key, "error", "badout:%s" % p.stdout.strip()[:160]))
        if i % 50 == 0:
            print("%d/%d" % (i, len(probes)), flush=True)
    with open(os.path.join(outdir, "answers_cugeo.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "status", "value"])
        w.writerows(rows)
    print("wrote %d rows (%d crashed probes)" % (len(rows), crashed))


if __name__ == "__main__":
    main()
