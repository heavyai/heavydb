#!/usr/bin/env python3
"""
preflight_instance.py — capability + freshness gate for a smoke heavydb instance.

DOCTRINE (hard rule, see AGENTS.md): GEOS and (on GPU hosts) CUDA are
required components, not options. A server running without libgeos is
BROKEN — ST_Buffer/ST_Equals and all GEOS-delegated ops silently degrade
or error. A stale calcite jar reports nonsense like "No match found" for
newly-registered functions. Run this BEFORE any conformance/corpus work
on an instance, and after every install/relaunch.

Checks:
  1. alive        — SELECT 1 answers
  2. geos         — ST_Equals round-trip (requires libgeos loaded)
  3. jar          — running calcite fat jar md5 == build-tree jar md5
  4. binary       — installed heavydb binary mtime == build-tree binary mtime,
                    and heavyai_git_hash.txt vs source HEAD (WARN only:
                    uncommitted WIP legitimately leaves the hash at the
                    last commit)
  5. gpu          — --expect-gpu only: instance log must not report
                    "Unable to instantiate CudaMgr" (FAIL) or must show a
                    detected-GPU line (PASS). Without the flag, reported
                    as INFO.

Usage (on the smoke host):
  python3 preflight_instance.py \
      --heavysql /home/ubuntu/install-p32-boundary/bin/heavysql \
      --port 26274 \
      [--build-bin /home/ubuntu/heavydb/build-render/bin] \
      [--src /home/ubuntu/heavydb-mflaxman-src] \
      [--log /tmp/p32-boundary.log] [--expect-gpu]
"""

import argparse
import glob
import hashlib
import os
import re
import subprocess
import sys


def run(cmd, timeout=30, input_text=None):
    r = subprocess.run(cmd, input=input_text, capture_output=True,
                       text=True, timeout=timeout)
    return ((r.stdout or "") + "\n" + (r.stderr or "")).strip()


def sql(hs, port, q, db):
    return run([hs, "-q", "-u", "admin", "-p", "HyperInteractive",
                "--port", str(port), db], input_text=q + "\n", timeout=60)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heavysql", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--db", default="heavyai")
    ap.add_argument("--build-bin",
                    default="/home/ubuntu/heavydb/build-render/bin")
    ap.add_argument("--src", default="/home/ubuntu/heavydb-mflaxman-src")
    ap.add_argument("--log", default=None, help="instance log path (gpu check)")
    ap.add_argument("--expect-gpu", action="store_true")
    a = ap.parse_args()

    fails, warns = [], []

    def emit(status, name, detail):
        tag = {"PASS": "PASS", "FAIL": "FAIL", "WARN": "WARN",
               "INFO": "INFO"}[status]
        print(f"{tag}: {name:<28} {detail}")
        if status == "FAIL":
            fails.append(name)
        elif status == "WARN":
            warns.append(name)

    # --- 1. alive ------------------------------------------------------
    r = sql(a.heavysql, a.port, "SELECT 1;", a.db)
    if r.strip().splitlines()[-1:][0].strip() != "1" if r.strip() else True:
        emit("FAIL", "alive", f"no answer to SELECT 1: {r[:80]!r}")
        print(f"=== PREFLIGHT DEAD — instance on :{a.port} is not serving ===")
        sys.exit(2)
    emit("PASS", "alive", f"port {a.port} db {a.db}")

    # --- 2. geos --------------------------------------------------------
    r = sql(a.heavysql, a.port,
            "SELECT ST_Equals(ST_GeomFromText('POINT(0 0)',4326),"
            " ST_GeomFromText('POINT(0 0)',4326));", a.db)
    if "Failed to load GEOS" in r:
        emit("FAIL", "geos",
             "libgeos not loaded — relaunch with --libgeos-so-filename "
             "/home/ubuntu/geoslibs/libgeos_c.so and "
             "LD_LIBRARY_PATH=...:/home/ubuntu/geoslibs")
    elif "true" not in r:
        emit("FAIL", "geos", f"unexpected answer: {r[:80]!r}")
    else:
        emit("PASS", "geos", "ST_Equals round-trip true")

    # --- 3. jar freshness + parser lineage -------------------------------
    # The server connects to a calcite JVM at its --calcite-port (default
    # 6279). Resolve WHICH jvm serves us by the listener on that port —
    # an orphaned JVM from a dead instance can hold it and silently serve
    # a foreign/stale jar (observed 2026-12-04). Also assert the serving
    # JVM's '-m <heavy-port>' lineage matches THIS instance.
    procs = run(["pgrep", "-af", f"bin/heavydb .*--port {a.port}"])
    calcite_port = "6279"
    bin_path = None
    for line in procs.splitlines():
        m = re.search(r"(/\S*/bin/heavydb)\b", line)
        if m:
            bin_path = m.group(1)
        m = re.search(r"--calcite-port[ =](\d+)", line)
        if m:
            calcite_port = m.group(1)
    procs = run(["pgrep", "-af", "jar-with-dependencies.jar"])
    jar_path, jar_lineage = None, None
    for line in procs.splitlines():
        m = re.search(r"-jar (\S*calcite\S*with-dependencies\.jar)", line)
        p = re.search(r"-p (\d+)", line)
        mm = re.search(r"-m (\d+)", line)
        if p and p.group(1) == calcite_port and m:
            jar_path = m.group(1)
            jar_lineage = mm.group(1) if mm else "?"
    build_jars = glob.glob(os.path.join(
        a.build_bin, "calcite-*-with-dependencies.jar"))
    if not jar_path:
        emit("FAIL", "jar-lineage",
             f"no calcite JVM listening on --calcite-port {calcite_port} — "
             "instance may be unparseable or served by a foreign JVM")
    elif jar_lineage != str(a.port):
        emit("FAIL", "jar-lineage",
             f"serving JVM lineage -m {jar_lineage} != port {a.port} — "
             "parsed by an ORPHANED/foreign instance's calcite")
    else:
        emit("PASS", "jar-lineage", f"JVM -m {a.port} on :{calcite_port}")
    if jar_path and build_jars:
        inst_md5, build_md5 = md5(jar_path), md5(build_jars[0])
        if inst_md5 == build_md5:
            emit("PASS", "jar-freshness", f"md5 match {inst_md5[:12]}")
        else:
            emit("FAIL", "jar-freshness",
                 f"STALE jar: instance {inst_md5[:12]} != build "
                 f"{build_md5[:12]} ({jar_path})")
    elif not build_jars:
        emit("WARN", "jar-freshness", f"no build jar under {a.build_bin}")

    # --- 4. binary freshness ---------------------------------------------
    # Reference binary: the tarball that was installed, located by the
    # install's heavyai_git_hash.txt (multiple sessions share the build
    # dir — a bare glob picks up foreign packages). Links embed a build-id
    # so only same-link artifacts md5-match.
    inst_dir = os.path.dirname(os.path.dirname(bin_path)) if bin_path else None
    hash_file = os.path.join(inst_dir, "heavyai_git_hash.txt") if inst_dir else None
    built = (open(hash_file).read().strip()
             if hash_file and os.path.exists(hash_file) else "?")
    ref_md5 = None
    if bin_path and built != "?":
        pkgs = glob.glob(os.path.join(
            os.path.dirname(a.build_bin), f"heavyai-*-{built}-*.tar.gz"))
        if pkgs:
            members = run(["tar", "-tzf", pkgs[0]], timeout=120)
            member = next((m for m in members.splitlines()
                           if m.rstrip("/").endswith("bin/heavydb")), None)
            if member:
                r = subprocess.run(["tar", "-xzOf", pkgs[0], member],
                                   capture_output=True, timeout=300)
                ref_md5 = hashlib.md5(r.stdout).hexdigest()
        if not ref_md5:
            staged = glob.glob(os.path.join(
                os.path.dirname(a.build_bin),
                f"_CPack_Packages/Linux/TGZ/*{built}*/bin/heavydb"))
            if staged:
                ref_md5 = md5(staged[0])
    if not bin_path:
        emit("WARN", "binary-freshness", "instance binary not found")
    elif not ref_md5:
        emit("WARN", "binary-freshness",
             f"no package matching built={built} to compare against")
    else:
        head = run(["git", "-C", a.src, "rev-parse", "--short=10", "HEAD"])
        if md5(bin_path) == ref_md5:
            emit("PASS", "binary-freshness",
                 f"md5 match; built={built} head={head}"
                 + (" (tree has WIP)" if built != head else ""))
        else:
            emit("FAIL", "binary-freshness",
                 f"STALE binary: {bin_path} != packaged built={built}")

    # --- 5. gpu ------------------------------------------------------------
    if a.log and os.path.exists(a.log):
        log = open(a.log, errors="replace").read()
        if "Unable to instantiate CudaMgr" in log:
            if a.expect_gpu:
                emit("FAIL", "gpu", "CudaMgr failed: no CUDA-capable device")
            else:
                emit("INFO", "gpu", "CPU-only instance (CudaMgr absent)")
        elif a.expect_gpu:
            emit("PASS", "gpu", "no CudaMgr failure in log")
        else:
            emit("INFO", "gpu", "CudaMgr up")
    elif a.expect_gpu:
        emit("WARN", "gpu", f"--log {a.log} not found; cannot verify")

    print(f"=== {len(fails)} fail / {len(warns)} warn ===")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
