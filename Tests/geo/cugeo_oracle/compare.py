#!/usr/bin/env python3
"""Compare expected vs captured cuGeo bridge answers.

Classification per key (same contract as boundary_oracle/compare.py):
  match            — identical normalized values
  numeric-close    — both numeric, relative diff <= tol (geog_distance)
  divergence       — both answered, values differ
  capability-gap   — bridge errored, expected answered (or reverse)
  both-error       — neither answered
  invalid-input    — expected status `invalid`: the fixture is not valid
                     per OGC SFS, so the reference's answer carries no
                     authority; any engine outcome is accepted. Reported
                     apart from the scored rows.
  server-down      — instance died during capture

Usage: python3 compare.py answers_cugeo_expected.csv <capture>/answers_cugeo.csv [tol]
Default tolerance 1e-4 relative for geog_distance (compressed coords).
"""

import csv
import sys

NUM_OPS = ("geog_distance",)


def load(path):
    rows = {}
    for r in csv.DictReader(open(path)):
        v = r["value"]
        if v == "NULL":
            v = ""
        rows[r["key"]] = (r["status"], v)
    return rows


def isnum(v):
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def main():
    exp = load(sys.argv[1])
    got = load(sys.argv[2])
    tol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-4
    keys = sorted(set(exp) | set(got))
    cats = {}
    detail = []
    for k in keys:
        es, ev = exp.get(k, ("missing", ""))
        gs, gv = got.get(k, ("missing", ""))
        if gs == "server-down":
            c = "server-down"
        elif es == "invalid":
            c = "invalid-input"
        elif gs != "ok" and es == "ok":
            c = "capability-gap"
        elif es != "ok" and gs == "ok":
            c = "capability-gap"
        elif es != "ok" and gs != "ok":
            c = "both-error"
        elif ev == gv:
            c = "match"
        elif isnum(ev) and isnum(gv):
            a, b = float(ev), float(gv)
            c = "numeric-close" if abs(a - b) <= tol * max(1.0, abs(a)) else "divergence"
        else:
            c = "divergence"
        cats[c] = cats.get(c, 0) + 1
        if c not in ("match", "numeric-close", "both-error", "invalid-input"):
            detail.append((c, k, ev, gv, gs))
    print("== summary ==")
    for c, n in sorted(cats.items()):
        print("%-16s %d" % (c, n))
    if detail:
        print("== detail ==")
        for c, k, ev, gv, gs in detail:
            print("%-15s %-40s expected=%s got=%s [%s]" % (c, k, ev, gv, gs))
    sys.exit(1 if cats.get("divergence") or cats.get("server-down") else 0)


if __name__ == "__main__":
    main()
