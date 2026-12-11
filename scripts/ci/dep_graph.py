#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Component dependency graph and layering ratchet for HeavyDB.

Builds two component-level graphs (a component is a top-level source
directory; subdirectories of DataMgr and QueryEngine are folded into their
parent):

  cmake    link edges from add_library/add_executable/target_link_libraries
           (variables such as MAPD_LIBRARIES are resolved as a union over all
           set()/list(APPEND) calls; conditionals are ignored)
  include  #include edges: edge A->B carries the number of files in A that
           include at least one header owned by B

Tests/, ThirdParty/, java/, Immerse/, docs/ and build dirs are ignored.

The target layering lives in layering.json next to this script. An edge from
a lower layer to a higher layer is "upward"; an edge between components of
the same layer is allowed unless it is part of a cycle among same-layer
components. Upward and cyclic edges must be listed in layering_allowlist.json
as (from, to, kind). Counts are deliberately not part of the allowlist.

Usage:
  dep_graph.py                      human readable report
  dep_graph.py --json               machine readable report
  dep_graph.py --check              exit 1 if an upward/cyclic edge is not
                                    allowlisted; also lists stale entries
  dep_graph.py --update-allowlist   rewrite layering_allowlist.json from the
                                    current tree (review the diff!)

Layers (low to high; see layering.json):
  L0 Logger, Shared, mapd_thrift
  L1 SqliteConnector, CudaMgr, StringOps, Utils, Archive, RuntimeLibManager,
     NvidiaComputeCapability
  L2 StringDictionary, Geospatial, DataMgr, UdfCompiler
  L3 Catalog, Fragmenter, LockMgr, ImportExport
  L4 Analyzer, Calcite, Parser, MigrationMgr, TableArchiver
  L5 QueryEngine
  L6 ThriftHandler, QueryRunner, Execute/Render/Gfx components, executables
Splitting Shared and DataMgr into core/non-core parts is future work; until
then their upward edges (e.g. DataMgr -> Catalog) live in the allowlist.

Ratchet workflow: the allowlist may only shrink. When a refactor removes an
upward edge, --check reports the entry as stale; delete it (or rerun
--update-allowlist and review the diff). Adding an entry needs architectural
review. Because the allowlist has no counts, a new include along an already
allowlisted edge (e.g. another Shared -> QueryEngine include) is not caught.

CI: ctest runs this as DependencyLayeringCheck (label _sanity_) when python3
is found at configure time. Follow-up: add a lightweight workflow step that
runs `python3 scripts/ci/dep_graph.py --check` (no build needed).

Python 3 standard library only.
"""

import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DEFAULT_LAYERING = os.path.join(HERE, "layering.json")
DEFAULT_ALLOWLIST = os.path.join(HERE, "layering_allowlist.json")

EXCLUDED_TOP = {"Tests", "ThirdParty", "java", "Immerse", "docs"}
FOLDED = {"DataMgr", "QueryEngine"}
ROOT_COMPONENT = "(root)"
SOURCE_EXTS = {
    ".h", ".hpp", ".hh", ".cuh", ".inl", ".tpp",
    ".c", ".cc", ".cpp", ".cxx", ".cu", ".y", ".ypp", ".l",
}
INCLUDE_RE = re.compile(rb'^[ \t]*#[ \t]*include[ \t]*([<"])([^>"]+)[>"]')


def is_skipped_dir(rel_top, name):
    return name.startswith(".") or name.startswith("build") or name in (
        "__pycache__", "node_modules")


def component_of(rel_path):
    """Component for a repo-relative path, or None if excluded."""
    parts = rel_path.split("/")
    if len(parts) == 1:
        return ROOT_COMPONENT
    top = parts[0]
    if top in EXCLUDED_TOP or top.startswith(".") or top.startswith("build"):
        return None
    return top


def walk(root):
    """Yield repo-relative paths (posix) of all non-excluded files, sorted."""
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = os.path.relpath(dirpath, root)
        rel_dir = "" if rel_dir == "." else rel_dir.replace(os.sep, "/")
        top = rel_dir.split("/")[0] if rel_dir else ""
        dirnames[:] = sorted(
            d for d in dirnames
            if not is_skipped_dir(top, d)
            and not (not rel_dir and d in EXCLUDED_TOP))
        for f in sorted(filenames):
            out.append(f if not rel_dir else rel_dir + "/" + f)
    return out


# --------------------------------------------------------------------------
# CMake
# --------------------------------------------------------------------------

def parse_cmake_commands(text):
    """Return [(name, [args], line)] for each command, comments stripped."""
    cmds = []
    i, n, line = 0, len(text), 1
    while i < n:
        c = text[i]
        if c == "\n":
            line += 1
            i += 1
        elif c == "#":
            while i < n and text[i] != "\n":
                i += 1
        elif c.isalpha() or c == "_":
            j = i
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            k = j
            while k < n and text[k] in " \t":
                k += 1
            if k < n and text[k] == "(":
                start_line = line
                depth, k, args, cur, in_q = 1, k + 1, [], [], False
                quoted = False
                while k < n and depth > 0:
                    ch = text[k]
                    if ch == "\n":
                        line += 1
                    if in_q:
                        if ch == "\\" and k + 1 < n:
                            cur.append(text[k + 1])
                            k += 2
                            continue
                        if ch == '"':
                            in_q = False
                        else:
                            cur.append(ch)
                    elif ch == '"':
                        in_q, quoted = True, True
                    elif ch == "#":
                        while k < n and text[k] != "\n":
                            k += 1
                        continue
                    elif ch == "(":
                        depth += 1
                        cur.append(ch)
                    elif ch == ")":
                        depth -= 1
                        if depth > 0:
                            cur.append(ch)
                    elif ch in " \t\r\n":
                        if cur or quoted:
                            args.append("".join(cur))
                        cur, quoted = [], False
                    else:
                        cur.append(ch)
                    k += 1
                if cur or quoted:
                    args.append("".join(cur))
                cmds.append((text[i:j].lower(), args, start_line))
                i = k
            else:
                i = j
        else:
            i += 1
    return cmds


VAR_RE = re.compile(r"^\$\{([A-Za-z0-9_.+\-]+)\}$")
LINK_KEYWORDS = {"PUBLIC", "PRIVATE", "INTERFACE", "LINK_PUBLIC", "LINK_PRIVATE",
                 "debug", "optimized", "general"}


def expand(tok, variables, seen=()):
    """Expand a single argument into a list of plain tokens."""
    out = []
    for part in tok.split(";") if "${" not in tok else [tok]:
        m = VAR_RE.match(part)
        if m:
            name = m.group(1)
            if name in seen:
                continue
            for v in variables.get(name, []):
                out.extend(expand(v, variables, seen + (name,)))
        elif part and "${" not in part and "$<" not in part:
            out.append(part)
    return out


def cmake_graph(root, files):
    """Return (target_component, {(from_comp,to_comp): (file,line)})."""
    cmake_files = [f for f in files
                   if os.path.basename(f) == "CMakeLists.txt"
                   and component_of(f) not in (None, "SampleCode")]
    target_comp = {}
    parsed = {}
    for f in cmake_files:
        with open(os.path.join(root, f), encoding="utf-8", errors="replace") as fh:
            parsed[f] = parse_cmake_commands(fh.read())
        comp = component_of(f)
        for name, args, line in parsed[f]:
            if name in ("add_library", "add_executable") and args:
                if "IMPORTED" in args:
                    continue
                if comp == ROOT_COMPONENT and name == "add_library":
                    # Libraries defined in the top-level CMakeLists.txt are
                    # generated code (mapd_thrift), not the executables.
                    comp_t = args[0]
                else:
                    comp_t = comp
                if "ALIAS" in args[1:2] and len(args) > 2:
                    continue
                target_comp.setdefault(args[0], comp_t)
    # Variables: union of every set()/list(APPEND) assignment, since
    # conditionals are not evaluated.
    variables_union = {}
    for f in cmake_files:
        for name, args, line in parsed[f]:
            if name == "set" and len(args) >= 2:
                variables_union.setdefault(args[0], []).extend(args[1:])
            elif name == "list" and len(args) >= 3 and args[0].upper() == "APPEND":
                variables_union.setdefault(args[1], []).extend(args[2:])
    edges = {}
    for f in cmake_files:
        for name, args, line in parsed[f]:
            if name != "target_link_libraries" or len(args) < 2:
                continue
            src = args[0]
            if src not in target_comp:
                continue
            for a in args[1:]:
                for tok in expand(a, variables_union):
                    if tok in LINK_KEYWORDS or tok not in target_comp:
                        continue
                    a_c, b_c = target_comp[src], target_comp[tok]
                    if a_c != b_c:
                        edges.setdefault((a_c, b_c), (f, line))
    return target_comp, edges


# --------------------------------------------------------------------------
# Includes
# --------------------------------------------------------------------------

def include_graph(root, files):
    """Return {(from,to): {"count": n, "files": set, "example": (file,line)}}."""
    fileset = set(files)
    edges = {}
    for f in files:
        if os.path.splitext(f)[1].lower() not in SOURCE_EXTS:
            continue
        src_comp = component_of(f)
        if src_comp is None:
            continue
        fdir = os.path.dirname(f)
        with open(os.path.join(root, f), "rb") as fh:
            data = fh.read()
        seen_targets = {}
        for lineno, raw in enumerate(data.split(b"\n"), 1):
            if b"include" not in raw:
                continue
            m = INCLUDE_RE.match(raw)
            if not m:
                continue
            inc = m.group(2).decode("utf-8", "replace")
            cands = [os.path.normpath(os.path.join(fdir, inc)).replace(os.sep, "/"),
                     os.path.normpath(inc).replace(os.sep, "/")]
            hit = next((c for c in cands if c in fileset), None)
            if hit is None:
                continue
            dst = component_of(hit)
            if dst is None or dst == src_comp:
                continue
            seen_targets.setdefault(dst, lineno)
        for dst, lineno in seen_targets.items():
            e = edges.setdefault((src_comp, dst), {"count": 0, "example": None})
            e["count"] += 1
            if e["example"] is None:
                e["example"] = (f, lineno)
    return edges


# --------------------------------------------------------------------------
# Layering
# --------------------------------------------------------------------------

def load_layering(path):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    layer_of = {}
    for layer in data["layers"]:
        for comp in layer["components"]:
            layer_of[comp] = layer["level"]
    return data, layer_of


def sccs(nodes, adj):
    """Tarjan, iterative. Returns list of components (lists)."""
    index, low, on, stack, out = {}, {}, set(), [], []
    counter = [0]
    for s in sorted(nodes):
        if s in index:
            continue
        work = [(s, iter(sorted(adj.get(s, ()))))]
        index[s] = low[s] = counter[0]
        counter[0] += 1
        stack.append(s)
        on.add(s)
        while work:
            v, it = work[-1]
            adv = False
            for w in it:
                if w not in index:
                    index[w] = low[w] = counter[0]
                    counter[0] += 1
                    stack.append(w)
                    on.add(w)
                    work.append((w, iter(sorted(adj.get(w, ())))))
                    adv = True
                    break
                elif w in on:
                    low[v] = min(low[v], index[w])
            if adv:
                continue
            work.pop()
            if work:
                u = work[-1][0]
                low[u] = min(low[u], low[v])
            if low[v] == index[v]:
                comp = []
                while True:
                    w = stack.pop()
                    on.discard(w)
                    comp.append(w)
                    if w == v:
                        break
                out.append(sorted(comp))
    return out


def classify(edges, layer_of):
    """edges: iterable of (a,b). Returns {(a,b): 'upward'|'cycle'} for bad edges.

    Edges touching components without a layer are skipped (reported
    separately as unclassified)."""
    known = [(a, b) for a, b in edges if a in layer_of and b in layer_of]
    bad = {}
    for a, b in known:
        if layer_of[a] < layer_of[b]:
            bad[(a, b)] = "upward"
    same = [(a, b) for a, b in known if layer_of[a] == layer_of[b]]
    adj = {}
    for a, b in same:
        adj.setdefault(a, set()).add(b)
    nodes = set(adj) | {b for _, b in same}
    cyc = {}
    for comp in sccs(nodes, adj):
        if len(comp) > 1:
            for c in comp:
                cyc[c] = id(comp)
    for a, b in same:
        if a in cyc and b in cyc and cyc[a] == cyc[b]:
            bad[(a, b)] = "cycle"
    return bad


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def analyse(root, layering_path):
    files = walk(root)
    _, layer_of = load_layering(layering_path)
    target_comp, cm = cmake_graph(root, files)
    inc = include_graph(root, files)
    result = {"cmake": {}, "include": {}}
    for (a, b), (f, line) in cm.items():
        result["cmake"][(a, b)] = {"count": None, "example": (f, line)}
    for k, v in inc.items():
        result["include"][k] = v
    bad = {}
    for kind in ("cmake", "include"):
        for edge, typ in classify(result[kind].keys(), layer_of).items():
            bad[(edge[0], edge[1], kind)] = typ
    comps = set()
    for kind in result:
        for a, b in result[kind]:
            comps.update((a, b))
    unclassified = sorted(c for c in comps if c not in layer_of)
    return result, bad, layer_of, unclassified


def fmt_example(ex):
    return "%s:%d" % ex if ex else "-"


def print_human(result, bad, layer_of):
    for kind, title in (("cmake", "CMake link edges"),
                        ("include", "#include edges (files in FROM including a header of TO)")):
        print("== %s ==" % title)
        rows = sorted(result[kind].items())
        w = max([len(a) for (a, _), _ in rows] + [4])
        w2 = max([len(b) for (_, b), _ in rows] + [2])
        print("%-*s  %-*s  %6s  %s" % (w + 5, "FROM", w2 + 5, "TO", "FILES", "FLAG"))
        for (a, b), v in rows:
            la, lb = layer_of.get(a, "?"), layer_of.get(b, "?")
            flag = bad.get((a, b, kind), "")
            cnt = "" if v["count"] is None else str(v["count"])
            print("%-*s  %-*s  %6s  %s" % (
                w + 5, "%s(L%s)" % (a, la), w2 + 5, "%s(L%s)" % (b, lb),
                cnt, flag.upper()))
        print()
    print("%d upward/cyclic edges (%d cmake, %d include)" % (
        len(bad), sum(1 for k in bad if k[2] == "cmake"),
        sum(1 for k in bad if k[2] == "include")))


def print_json(result, bad, layer_of, unclassified):
    doc = {"layers": layer_of, "unclassified": unclassified}
    for kind in ("cmake", "include"):
        lst = []
        for (a, b), v in sorted(result[kind].items()):
            e = {"from": a, "to": b,
                 "example": "%s:%d" % v["example"] if v["example"] else None}
            if v["count"] is not None:
                e["files"] = v["count"]
            if (a, b, kind) in bad:
                e["violation"] = bad[(a, b, kind)]
            lst.append(e)
        doc[kind + "_edges"] = lst
    json.dump(doc, sys.stdout, indent=2, sort_keys=True)
    print()


def load_allowlist(path):
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return {(e["from"], e["to"], e["kind"]) for e in data["edges"]}


def write_allowlist(path, bad):
    doc = {
        "_comment": "Generated by scripts/ci/dep_graph.py --update-allowlist. "
                    "Upward (lower layer -> higher layer) and same-layer cyclic "
                    "edges that exist today. Only remove entries; do not add "
                    "new ones without architectural review.",
        "edges": [{"from": a, "to": b, "kind": k}
                  for (a, b, k) in sorted(bad)],
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2)
        fh.write("\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--layering", default=DEFAULT_LAYERING)
    ap.add_argument("--allowlist", default=DEFAULT_ALLOWLIST)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--update-allowlist", action="store_true")
    args = ap.parse_args()

    result, bad, layer_of, unclassified = analyse(args.root, args.layering)

    if args.update_allowlist:
        write_allowlist(args.allowlist, bad)
        print("wrote %d entries to %s" % (len(bad), args.allowlist))
        return 0

    if args.check:
        allowed = load_allowlist(args.allowlist)
        new = sorted(k for k in bad if k not in allowed)
        stale = sorted(allowed - set(bad))
        if unclassified:
            print("note: components missing from layering.json (their edges are "
                  "not checked): %s" % ", ".join(unclassified))
        for a, b, kind in stale:
            print("stale allowlist entry (no longer occurs, please remove): "
                  "%s -> %s [%s]" % (a, b, kind))
        if new:
            print("ERROR: %d new layering violation(s):" % len(new))
            for a, b, kind in new:
                ex = result[kind][(a, b)]["example"]
                print("  %s -> %s [%s, %s; L%s -> L%s] e.g. %s" % (
                    a, b, kind, bad[(a, b, kind)], layer_of[a], layer_of[b],
                    fmt_example(ex)))
            print("Fix the dependency, or (with architectural sign-off) run "
                  "scripts/ci/dep_graph.py --update-allowlist.")
            return 1
        print("layering check OK (%d allowlisted edges, %d stale)" % (
            len(allowed & set(bad)), len(stale)))
        return 0

    if args.json:
        print_json(result, bad, layer_of, unclassified)
    else:
        print_human(result, bad, layer_of)
        if unclassified:
            print("unclassified components: %s" % ", ".join(unclassified))
    return 0


if __name__ == "__main__":
    sys.exit(main())
