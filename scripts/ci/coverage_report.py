#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-component code coverage report (Clang source-based coverage / llvm-cov).

Runs the selected ctest tests from a build configured with
-DENABLE_CODE_COVERAGE=ON (Clang), merges the raw profiles, and reports line,
function, region and branch coverage aggregated per top-level source component
(Shared, Catalog, QueryEngine, ...).

Usage (from a coverage build directory's Tests/ dir or anywhere):

  scripts/ci/coverage_report.py --build-dir build --source-root . \\
      --out-dir build/coverage -- --timeout 14400

Everything after `--` is passed to ctest to select the tests and set its options.
With no selection, every registered test runs except those in DEFAULT_EXCLUDE
below (a benchmark, a test that needs an S3 bucket and one that currently fails
on master). DEFAULT_EXCLUDE is always applied: it is joined with any -E you pass,
and --no-default-exclude turns it off. It is the only place the list is kept.
Use --no-run to re-aggregate profiles from an earlier run without re-running
the tests. Outputs, in --out-dir:

  coverage.md    per-component table (also printed)
  coverage.json  the same numbers, machine readable (for baselines / diffs)
  merged.profdata, profraw/   raw data (reusable with llvm-cov show/report)

Notes:
  * Only files under --source-root and outside the build dir, ThirdParty/,
    Tests/ and generated code are counted.
  * Subdirectories of a component fold into it (QueryEngine/Descriptors ->
    QueryEngine) unless --depth 2 is given.
  * llvm-cov/llvm-profdata are looked up next to the compiler (--llvm-bin-dir),
    then on PATH; override with --llvm-cov / --llvm-profdata.
  * The test executables that ctest runs (those inside the build dir) are read
    for coverage mappings. When a selected test is started through run_server.sh
    (ArrowIpcIntegrationTest and its variants), bin/heavydb is read too, since
    that test runs its code in the server, not in the test binary. Other child
    processes still write profiles, but code that exists only in their binary
    is not reported unless it is passed with --extra-object.
  * Exit status is 1 if any test failed or timed out (the report is still
    written first); --allow-test-failures makes that exit 0.
"""

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys

EXCLUDED_TOP_LEVEL = {"ThirdParty", "Tests", "build"}
# Not run by default: StoragePerfTest is a benchmark; S3SelectClientTest needs an
# S3/MinIO bucket that a plain checkout does not have; MultiInstanceTest fails
# one test (ImportTableTest.ThriftImport, "no such table: mapd_tables") when run
# by plain ctest in a freshly initialised build. The cause was not investigated:
# scripts/ci/run_ctest_gpu_lanes.py runs it specially (no catalog reset), so it
# may depend on how it is set up. Re-enable it once that is understood.
DEFAULT_EXCLUDE = "StoragePerfTest|S3SelectClientTest|MultiInstanceTest"


def effective_ctest_args(ctest_args, use_default_exclude):
    """The ctest arguments with DEFAULT_EXCLUDE applied.

    ctest honors a single -E, so an -E in ctest_args is extended with the
    default list instead of being given a second one.
    """
    if not use_default_exclude:
        return list(ctest_args)
    out, merged, i = [], False, 0
    while i < len(ctest_args):
        a = ctest_args[i]
        if a in ("-E", "--exclude-regex") and i + 1 < len(ctest_args):
            out += [a, f"{ctest_args[i + 1]}|{DEFAULT_EXCLUDE}"]
            merged = True
            i += 2
            continue
        if a.startswith("--exclude-regex="):
            out.append(f"{a}|{DEFAULT_EXCLUDE}")
            merged = True
        else:
            out.append(a)
        i += 1
    return out if merged else ["-E", DEFAULT_EXCLUDE] + out


def run_tool(cmd, **kw):
    """Run a tool capturing stdout; on failure print its stderr and exit."""
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        sys.stderr.write(r.stderr)
        sys.exit(f"error: {os.path.basename(cmd[0])} failed with exit status "
                 f"{r.returncode}: {' '.join(cmd[:3])} ...")
    return r.stdout


def find_tool(name, bin_dir):
    if bin_dir:
        cand = os.path.join(bin_dir, name)
        if os.path.exists(cand):
            return cand
    found = shutil.which(name)
    if not found:
        sys.exit(f"error: {name} not found (use --llvm-bin-dir or --{name})")
    return found


def ctest_binaries(build_dir, ctest_args):
    """Return (unique test executables, test names) selected by ctest_args."""
    out = run_tool(["ctest", "--show-only=json-v1"] + ctest_args, cwd=build_dir)
    tests = json.loads(out).get("tests", [])
    if not tests:
        sys.exit("error: ctest selected no tests; check the arguments after '--'")
    binaries = []
    names = [t["name"] for t in tests]
    build_real = os.path.realpath(build_dir)
    uses_server = False
    for t in tests:
        cmd = t.get("command") or []
        if not cmd:
            continue
        if any(os.path.basename(a) == "run_server.sh" for a in cmd):
            uses_server = True
        workdir = build_dir
        for prop in t.get("properties", []):
            if prop.get("name") == "WORKING_DIRECTORY":
                workdir = prop.get("value", workdir)
        cands = [cmd[0], os.path.join(workdir, cmd[0]),
                 os.path.join(build_dir, "Tests", cmd[0])]
        for c in cands:
            # Only binaries built here: a test registered as
            # `cmake -E env ... run_server.sh` has cmake as its command.
            if (os.path.isabs(c) and os.path.isfile(c) and os.access(c, os.X_OK)
                    and os.path.realpath(c).startswith(build_real + os.sep)):
                if c not in binaries:
                    binaries.append(c)
                break
    # Tests started through run_server.sh execute most of their code in the
    # server. Add it only for those: in a build tree that has bin/heavydb, a
    # narrow selection (e.g. unit tests) must not pull the whole product into
    # the denominators.
    server = os.path.join(build_dir, "bin", "heavydb")
    if (uses_server and os.path.isfile(server) and os.access(server, os.X_OK)
            and server not in binaries):
        binaries.append(server)
    if not binaries:
        sys.exit("error: could not resolve any test executables from ctest")
    return binaries, names


def component_of(path, source_root, build_dir, depth):
    rel = os.path.relpath(os.path.realpath(path), os.path.realpath(source_root))
    if rel.startswith(".."):
        return None
    if os.path.realpath(path).startswith(os.path.realpath(build_dir) + os.sep):
        return None
    parts = rel.split(os.sep)
    if parts[0] in EXCLUDED_TOP_LEVEL or len(parts) == 1:
        return None if parts[0] in EXCLUDED_TOP_LEVEL else "(root)"
    # Slice directories only: the last part is the file name.
    return os.sep.join(parts[:-1][:depth])


KINDS = ("lines", "functions", "regions", "branches")


def aggregate(export, source_root, build_dir, depth):
    comps = {}
    files = export["data"][0]["files"]
    for f in files:
        comp = component_of(f["filename"], source_root, build_dir, depth)
        if comp is None:
            continue
        c = comps.setdefault(comp, {"files": 0, **{k: [0, 0] for k in KINDS}})
        c["files"] += 1
        for k in KINDS:
            s = f["summary"].get(k, {})
            c[k][0] += s.get("covered", 0)
            c[k][1] += s.get("count", 0)
    if not comps:
        sample = [f["filename"] for f in files[:3]]
        sys.exit("error: no covered source files under --source-root "
                 f"{os.path.realpath(source_root)} ({len(files)} files in the "
                 f"coverage data, e.g. {sample}). Were the binaries built from "
                 "a different source path? Pass the --source-root they were "
                 "compiled in.")
    return comps


def pct(cov, tot):
    return 100.0 * cov / tot if tot else None


def fmt(cov, tot):
    p = pct(cov, tot)
    return "n/a" if p is None else f"{p:.1f}%"


def render(comps):
    rows = ["| Component | Files | Lines | Functions | Regions | Branches |",
            "|---|---:|---:|---:|---:|---:|"]
    total = {"files": 0, **{k: [0, 0] for k in KINDS}}
    for name in sorted(comps):
        c = comps[name]
        total["files"] += c["files"]
        for k in KINDS:
            total[k][0] += c[k][0]
            total[k][1] += c[k][1]
        rows.append(f"| {name} | {c['files']} | "
                    f"{fmt(*c['lines'])} ({c['lines'][0]}/{c['lines'][1]}) | "
                    f"{fmt(*c['functions'])} | {fmt(*c['regions'])} | "
                    f"{fmt(*c['branches'])} |")
    rows.append(f"| **Total** | {total['files']} | "
                f"{fmt(*total['lines'])} ({total['lines'][0]}/{total['lines'][1]}) | "
                f"{fmt(*total['functions'])} | {fmt(*total['regions'])} | "
                f"{fmt(*total['branches'])} |")
    return "\n".join(rows) + "\n", total


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--source-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--depth", type=int, default=1,
                    help="path components that name a component (default 1)")
    ap.add_argument("--no-run", action="store_true",
                    help="skip running ctest; reuse profraw/ in --out-dir")
    ap.add_argument("--per-test", action="store_true",
                    help="run each selected test separately and keep its profile "
                         "in profraw/<test>/, so per-test coverage can be derived "
                         "later (e.g. to find tests whose coverage is subsumed); "
                         "the report still aggregates all of them")
    ap.add_argument("--extra-profraw", action="append", default=[], metavar="DIR",
                    help="also merge .profraw files under DIR (repeatable), e.g. "
                         "the profraw/ of an earlier run, to combine runs: "
                         "--no-run --extra-profraw run1/profraw "
                         "--extra-profraw run2/profraw")
    ap.add_argument("--no-default-exclude", action="store_true",
                    help="do not add DEFAULT_EXCLUDE (the benchmark and the tests "
                         "that cannot pass on a plain checkout) to the ctest "
                         "selection")
    ap.add_argument("--allow-test-failures", action="store_true",
                    help="exit 0 even if some tests failed or timed out (they "
                         "are still listed in failed_tests.txt and coverage.json)")
    ap.add_argument("--skip-bad-profiles", action="store_true",
                    help="warn about and skip corrupt .profraw files instead of "
                         "aborting the merge (the default)")
    ap.add_argument("--llvm-bin-dir")
    ap.add_argument("--llvm-cov")
    ap.add_argument("--llvm-profdata")
    ap.add_argument("--extra-object", action="append", default=[],
                    help="additional instrumented binary to include (repeatable)")
    ap.add_argument("ctest_args", nargs="*", help="ctest selection (after --)")
    args = ap.parse_args()

    build_dir = os.path.abspath(args.build_dir)
    out_dir = os.path.abspath(args.out_dir)
    profraw_dir = os.path.join(out_dir, "profraw")
    ctest_args = effective_ctest_args(args.ctest_args, not args.no_default_exclude)
    llvm_cov = args.llvm_cov or find_tool("llvm-cov", args.llvm_bin_dir)
    llvm_profdata = args.llvm_profdata or find_tool("llvm-profdata", args.llvm_bin_dir)

    binaries, names = ctest_binaries(build_dir, ctest_args)
    binaries += args.extra_object

    os.makedirs(out_dir, exist_ok=True)
    failed = []
    if not args.no_run:
        shutil.rmtree(profraw_dir, ignore_errors=True)
        os.makedirs(profraw_dir)
        # A stale list from an earlier run must not survive a clean one.
        failed_file = os.path.join(out_dir, "failed_tests.txt")
        if os.path.exists(failed_file):
            os.remove(failed_file)
        if args.per_test:
            for i, name in enumerate(names, 1):
                tdir = os.path.join(profraw_dir, name)
                os.makedirs(tdir)
                env = dict(os.environ,
                           LLVM_PROFILE_FILE=os.path.join(tdir, "%p-%m.profraw"))
                print(f"[{i}/{len(names)}] ctest {name}", flush=True)
                rc = subprocess.run(
                    # Our -R goes last: ctest honors only the final -R, and the
                    # selection in ctest_args may carry its own.
                    ["ctest", "--output-on-failure"] + ctest_args
                    + ["-R", f"^{re.escape(name)}$"],
                    cwd=build_dir, env=env).returncode
                if rc != 0:
                    failed.append(name)
        else:
            env = dict(os.environ,
                       LLVM_PROFILE_FILE=os.path.join(profraw_dir, "%p-%m.profraw"))
            print(f"Running ctest {' '.join(ctest_args)} ...", flush=True)
            rc = subprocess.run(["ctest", "--output-on-failure"] + ctest_args,
                                cwd=build_dir, env=env).returncode
            if rc != 0:
                failed.append("(see ctest output)")
        if failed:
            print(f"warning: tests failed or timed out (their coverage may be "
                  f"missing): {', '.join(failed)}", file=sys.stderr)
            with open(os.path.join(out_dir, "failed_tests.txt"), "w") as f:
                f.write("\n".join(failed) + "\n")

    raws = glob.glob(os.path.join(profraw_dir, "**", "*.profraw"), recursive=True)
    for extra in args.extra_profraw:
        raws += glob.glob(os.path.join(extra, "**", "*.profraw"), recursive=True)
    if not raws:
        sys.exit(f"error: no .profraw files in {profraw_dir} (was the build "
                 "configured with -DENABLE_CODE_COVERAGE=ON and Clang?)")
    profdata = os.path.join(out_dir, "merged.profdata")
    merge = [llvm_profdata, "merge", "-sparse", "-o", profdata]
    if args.skip_bad_profiles:
        merge.append("--failure-mode=all")
    # Aborts by default: a corrupt profile means some coverage is missing, and a
    # silently smaller number is worse than a failed run (re-run with
    # --no-run --skip-bad-profiles to accept it).
    run_tool(merge + raws)

    cmd = [llvm_cov, "export", "-summary-only", f"-instr-profile={profdata}",
           binaries[0]]
    for b in binaries[1:]:
        cmd += ["-object", b]
    export = json.loads(run_tool(cmd))

    comps = aggregate(export, args.source_root, build_dir, args.depth)
    table, total = render(comps)
    with open(os.path.join(out_dir, "coverage.md"), "w") as f:
        f.write(table)
    with open(os.path.join(out_dir, "coverage.json"), "w") as f:
        json.dump({"ctest_args": ctest_args, "binaries": len(binaries),
                   "failed_tests": failed, "components": comps, "total": total},
                  f, indent=1, sort_keys=True)
    print(f"\nCoverage for ctest {' '.join(ctest_args)} "
          f"({len(binaries)} test binaries):\n")
    print(table)
    print(f"Written to {out_dir}/coverage.md and coverage.json")
    if failed and not args.allow_test_failures:
        print(f"error: {len(failed)} test run(s) failed; the report above is "
              "written but incomplete (use --allow-test-failures to exit 0)",
              file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
