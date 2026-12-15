#!/usr/bin/env python3
# Regression test: ORDER BY with keys not in the select list must produce
# the same row order as the equivalent visible-key query, at scales where
# parallel columnar conversion engages. Bug: racy fetch_add output positions
# in materializeAllColumnsThroughIteration destroyed logical row order.
import subprocess, sys, random

HS = sys.argv[1] if len(sys.argv) > 1 else "/home/ubuntu/install-geo-literal-20261203-031438/heavyai-10.1.0dev-20261203-bc3d54fd2d-ubuntu22.04-x86_64-cpu/bin/heavysql"
PORT = sys.argv[2] if len(sys.argv) > 2 else "16274"

def ddl(sql):
    r = subprocess.run([HS, "-u", "admin", "-p", "HyperInteractive", "--port", PORT, "heavyai"],
                       input=sql, capture_output=True, text=True)
    return (r.stdout + r.stderr)

def q(sql):
    r = subprocess.run([HS, "-q", "-u", "admin", "-p", "HyperInteractive", "--port", PORT, "heavyai"],
                       input=sql, capture_output=True, text=True)
    return r.stdout

def rows_of(out):
    return [l for l in out.splitlines() if "|" in l or l.strip().lstrip("-").isdigit()]

failures = []
def check(label, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + label + (" :: " + detail if detail and not cond else ""))
    if not cond:
        failures.append(label)

# liveness preflight: a dead port makes every == probe vacuously pass
alive = q("SELECT 1;").strip().splitlines()
if not alive or alive[-1].strip() != "1":
    print("INVALID RUN: server unreachable on port %s :: %r" % (PORT, alive))
    sys.exit(2)

# setup: deterministic shuffled data, 3 cols, fragment size forces multifrag
ddl("DROP TABLE IF EXISTS obhk;")
ddl("CREATE TABLE obhk (a INTEGER, b INTEGER, c INTEGER) WITH (FRAGMENT_SIZE=4000);")
random.seed(11)
rows = list(range(24000))
random.shuffle(rows)
with open("/tmp/obhk.csv", "w") as f:
    for i in rows:
        f.write("%d,%d,%d\n" % (i % 500, (i * 37) % 500, (i * 91) % 500))
ddl("COPY obhk FROM '/tmp/obhk.csv' WITH (header='false', source_type='delimited_file');")
n = q("SELECT COUNT(*) FROM obhk;").strip().splitlines()
check("setup rowcount", n and n[-1] == "24000", str(n))
if failures:
    print("INVALID RUN: setup failed — comparisons below would be vacuous")
    sys.exit(2)

# 1. hidden plain-column key matches visible-key order exactly
ref = rows_of(q("SELECT a, b, c FROM obhk ORDER BY c;"))
ref_ab = ["|".join(l.split("|")[:2]) for l in ref]
hid = rows_of(q("SELECT a, b FROM obhk ORDER BY c;"))
check("hidden-plain-key order matches visible", ref_ab and hid == ref_ab,
      "mismatches=%d of %d" % (sum(1 for x, y in zip(hid, ref_ab) if x != y), len(ref_ab)))

# 2. hidden expression key matches visible-expression order
ref2 = rows_of(q("SELECT a, b, a + b FROM obhk ORDER BY a + b;"))
ref2_ab = ["|".join(l.split("|")[:2]) for l in ref2]
hid2 = rows_of(q("SELECT a, b FROM obhk ORDER BY a + b;"))
check("hidden-expr-key order matches visible", ref2_ab and hid2 == ref2_ab,
      "mismatches=%d of %d" % (sum(1 for x, y in zip(hid2, ref2_ab) if x != y), len(ref2_ab)))

# 3. monotonicity of the hidden key itself (reconstruct from visible cols)
keys = []
for l in hid2:
    p = l.split("|")
    keys.append(int(p[0]) + int(p[1]))
viol = sum(1 for x, y in zip(keys, keys[1:]) if y < x)
check("hidden-expr key globally monotonic", viol == 0, "violations=%d" % viol)

# 4. determinism across repeated runs (race would be nondeterministic)
run1 = rows_of(q("SELECT a, b FROM obhk ORDER BY c;"))
run2 = rows_of(q("SELECT a, b FROM obhk ORDER BY c;"))
check("repeated hidden-key runs identical", run1 and run1 == run2)

# 5. desc ordering hidden key
refd = rows_of(q("SELECT a, b, c FROM obhk ORDER BY c DESC;"))
refd_ab = ["|".join(l.split("|")[:2]) for l in refd]
hidd = rows_of(q("SELECT a, b FROM obhk ORDER BY c DESC;"))
check("hidden-key DESC matches visible", refd_ab and hidd == refd_ab)

# 6. small-scale still correct (single-threaded path)
ref_s = rows_of(q("SELECT a, b, c FROM obhk ORDER BY c LIMIT 200;"))
hid_s = rows_of(q("SELECT a, b FROM obhk ORDER BY c LIMIT 200;"))
check("hidden-key LIMIT-200 matches visible", ref_s and hid_s == ["|".join(l.split("|")[:2]) for l in ref_s])

# 7. no regression: visible keys at scale
vis = rows_of(q("SELECT c FROM obhk ORDER BY c;"))
vals = [int(l) for l in vis if l.strip().lstrip("-").isdigit()]
viol = sum(1 for x, y in zip(vals, vals[1:]) if y < x)
check("visible-key monotonic at scale", viol == 0, "violations=%d" % viol)

print()
if failures:
    print("FAILURES: %d -> %s" % (len(failures), failures))
    sys.exit(1)
print("ALL CHECKS PASS")
