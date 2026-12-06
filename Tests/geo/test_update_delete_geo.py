#!/usr/bin/env python3
"""Regression test: UPDATE/DELETE with geo-literal predicates (Phase 1.4 fix).

Verifies:
1. Server survives UPDATE/DELETE with ST_Intersects/ST_DWithin geo literals
   (previously server-fatal CHECK(false) at ConstantIR.cpp:75).
2. Rows affected exactly match SELECT semantics for the same predicate.
3. Non-geo updates still work, incl. dict-encoded string updates (the original
   reason hoist_literals is disabled in update compilation).
"""
import subprocess, sys

def run_sql(hs, port, sql, db="heavyai", timeout=30):
    r = subprocess.run(
        [hs, "-q", "-u", "admin", "-p", "HyperInteractive", "--port", str(port), db],
        input=sql + "\n", capture_output=True, text=True, timeout=timeout)
    out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
    lines = [l for l in out.splitlines() if "password" not in l.lower()]
    return "\n".join(lines).strip(), r.returncode

def alive(hs, port):
    try:
        out, _ = run_sql(hs, port, "SELECT 1;")
        return out.strip().startswith("1")
    except Exception:
        return False

def rows(hs, port, sql):
    out, rc = run_sql(hs, port, sql)
    res = []
    for line in out.splitlines():
        line = line.strip()
        if not line or line == "No rows returned.":
            continue
        try:
            res.append(int(line.split("|")[0].strip()))
        except ValueError:
            return None
    return res

def main():
    hs, port = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16274
    W = "ST_GeomFromText('POLYGON((28 0,32 0,32 10,28 10,28 0))',4326)"
    PT = "ST_GeomFromText('POINT(30 5)',4326)"
    failures = []

    def check(name, cond, detail=""):
        if cond:
            print("PASS", name)
        else:
            print("FAIL", name, detail)
            failures.append(name)
        if not alive(hs, port):
            print("FATAL: server dead after", name)
            sys.exit(2)

    run_sql(hs, port, "DROP TABLE IF EXISTS udgeo;")
    out, rc = run_sql(hs, port,
        "CREATE TABLE udgeo (id INT, name TEXT ENCODING DICT(32), "
        "pt GEOMETRY(POINT,4326) ENCODING NONE, "
        "ptc GEOMETRY(POINT,4326) ENCODING COMPRESSED(32)) WITH (fragment_size=2);")
    assert rc == 0, out
    centers = [0, 10, 20, 30, 40, 50, 60, 70]
    rid = 1
    for c in centers:
        for x in (c - 0.5, c + 0.5):
            w = "POINT(%s 5)" % x
            out, rc = run_sql(hs, port,
                "INSERT INTO udgeo VALUES (%d, 'n%d', '%s', '%s');" % (rid, rid, w, w))
            assert rc == 0, out
            rid += 1

    # Baseline: SELECT semantics for the window predicate
    sel_none = rows(hs, port, "SELECT id FROM udgeo WHERE ST_Intersects(pt, %s) ORDER BY id;" % W)
    check("select-baseline-rows", sel_none == [7, 8], str(sel_none))

    # 1. UPDATE with geo literal on uncompressed column
    out, rc = run_sql(hs, port, "UPDATE udgeo SET id = id + 1000 WHERE ST_Intersects(pt, %s);" % W)
    check("update-intersects-survives", alive(hs, port), out)
    updated = rows(hs, port, "SELECT id FROM udgeo WHERE id >= 1000 ORDER BY id;")
    check("update-intersects-rows", updated == [1007, 1008], str(updated))

    # 2. UPDATE with geo literal on compressed column
    out, rc = run_sql(hs, port, "UPDATE udgeo SET name = 'c' WHERE ST_Intersects(ptc, %s);" % W)
    check("update-compressed-survives", alive(hs, port), out)
    cnt = rows(hs, port, "SELECT COUNT(*) FROM udgeo WHERE name = 'c';")
    check("update-compressed-dict-string", cnt == [2], str(cnt))

    # 3. DELETE with geo literal
    out, rc = run_sql(hs, port, "DELETE FROM udgeo WHERE ST_DWithin(pt, %s, 3.0);" % PT)
    check("delete-dwithin-survives", alive(hs, port), out)
    remaining = rows(hs, port, "SELECT COUNT(*) FROM udgeo;")
    # dwithin 3.0 of POINT(30 5) matches centers at 29.5/30.5 (ids 7/8, now 1007/1008)
    check("delete-dwithin-rows", remaining == [14], str(remaining))

    # 4. Plain non-geo update regression
    out, rc = run_sql(hs, port, "UPDATE udgeo SET name = 'x' WHERE id = 1;")
    check("plain-update", alive(hs, port), out)
    cnt = rows(hs, port, "SELECT COUNT(*) FROM udgeo WHERE name = 'x';")
    check("plain-update-rows", cnt == [1], str(cnt))

    # 5. Reversed operand order
    out, rc = run_sql(hs, port, "UPDATE udgeo SET id = id + 10000 WHERE ST_Intersects(%s, pt);" % W)
    check("update-reversed-survives", alive(hs, port), out)

    run_sql(hs, port, "DROP TABLE IF EXISTS udgeo;")
    print("FAILURES:", len(failures), failures)
    sys.exit(1 if failures else 0)

main()
