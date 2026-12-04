# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run benchmark queries: warmup + timed iterations, with summary statistics."""

import statistics
import subprocess

from .client import SqlError


def summarize(values):
    if not values:
        return {}
    return {"min": min(values), "median": statistics.median(values),
            "mean": statistics.fmean(values), "max": max(values)}


def run_queries(bench, client, queries, iterations, warmup, log=print, out=None, verifier=None,
                timeout=None):
    """Run the queries; results are appended to `out` (if given) so they survive an exception.

    With a verifier, the rows of the last timed iteration are checked against the reference
    and the outcome is recorded as rec["verification"]. timeout (seconds) limits each execution;
    a query that exceeds it is an error and the rest are skipped (the server may still be busy
    with it, so later timings would be wrong).
    """
    out = [] if out is None else out
    for i, (name, sql) in enumerate(queries):
        rec = {"query": name, "status": "ok"}
        gone = None  # set when the server/container is gone, so the rest cannot run
        try:
            first = None
            for _ in range(warmup):
                r = client.execute(sql, timeout=timeout)
                first = first or r
            execs, totals = [], []
            digest = rows = None
            for it in range(iterations):
                r = client.execute(sql, timeout=timeout, rows=bool(verifier) and it == iterations - 1)
                execs.append(r.exec_ms)
                totals.append(r.total_ms)
                digest, rows = r.digest, r.rows
            rec.update(rows=rows, digest=digest, exec_ms=summarize(execs), total_ms=summarize(totals),
                       exec_ms_all=execs, cold_total_ms=first.total_ms if first else None)
            line = "  %-8s rows=%-6s exec med %8.1f ms   total med %8.1f ms (min %.1f)" % (
                name, rows, rec["exec_ms"]["median"], rec["total_ms"]["median"], rec["total_ms"]["min"])
            if verifier and r.table is not None:  # a dry run executes nothing: nothing to verify
                v = rec["verification"] = verifier.check(name, sql, r.table)
                line += "  [%s]" % v["status"].upper()
                if v["message"]:
                    line += "\n           %s" % v["message"].replace("\n", "\n           ")
            log(line)
        except SqlError as e:
            rec.update(status="error", error=str(e)[:500])
            log("  %-8s FAILED: %s" % (name, str(e).splitlines()[-1][:120]))
            try:  # a dead server also shows up as a failed statement (e.g. a failed docker exec)
                client.runtime.check_alive()
            except RuntimeError as dead:
                gone = str(dead).splitlines()[0]
        except subprocess.TimeoutExpired:
            msg = "timed out after %s s" % timeout
            rec.update(status="error", error=msg)
            log("  %-8s FAILED: %s" % (name, msg))
            gone = "query %s %s" % (name, msg)
        except (RuntimeError, OSError) as e:
            rec.update(status="error", error=str(e)[:500])
            log("  %-8s FAILED (server unavailable): %s" % (name, str(e).splitlines()[-1][:120]))
            gone = str(e).splitlines()[0]
        out.append(rec)
        if gone:
            for n, _ in queries[i + 1:]:
                out.append({"query": n, "status": "skipped", "error": "server unavailable"})
            log("  server unavailable (%s): skipping %d remaining quer%s" % (
                gone[:100], len(queries) - i - 1, "y" if len(queries) - i - 1 == 1 else "ies"))
            break
    return out
