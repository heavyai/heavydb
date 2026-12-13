#!/usr/bin/env python3
# Regression test: COPY of a sorted delimited file must preserve file row
# order in the loaded fragments. Bug: the delimited driver splits the file
# into row-aligned buffers, parses each on its own async task, and each
# task commits its import buffers to the fragmenter independently — commit
# order is thread-completion order, so sorted input lands interleaved.
# Same defect class as the ColumnarResults (#953) and CTAS/ITAS (#955)
# write-position races, in a third location.
#
# Interleave pressure: buffer_size=4096 + threads=8 forces ~55 parse
# buffers for the 18k-row fixture; N is kept under the ~20k parallel-
# columnarization threshold so SELECT-without-ORDER-BY output IS the
# physical fragment order.
import subprocess, sys

HS = sys.argv[1] if len(sys.argv) > 1 else "/home/ubuntu/install-p32-boundary/bin/heavysql"
PORT = sys.argv[2] if len(sys.argv) > 2 else "26274"

N = 18000
# must be under the instance's --allowed-import-paths; the heavydb default
# is <data>/import. Argv[3] overrides.
CSV = sys.argv[3] if len(sys.argv) > 3 else "/tmp/p32-data/import/copy_order.csv"

def ddl(sql):
    r = subprocess.run([HS, "-u", "admin", "-p", "HyperInteractive", "--port", PORT, "heavyai"],
                       input=sql, capture_output=True, text=True)
    return (r.stdout + r.stderr)

def q(sql):
    r = subprocess.run([HS, "-q", "-u", "admin", "-p", "HyperInteractive", "--port", PORT, "heavyai"],
                       input=sql, capture_output=True, text=True)
    return r.stdout

failures = []
def check(label, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + label + (" :: " + detail if detail and not cond else ""))
    if not cond:
        failures.append(label)

# fixture: strictly increasing key + variable-width string payload (per-
# buffer parse cost varies -> thread-completion order diverges from file
# order), no header
with open(CSV, "w") as f:
    for i in range(N):
        f.write("%d,%d,%s\n" % (i, (i * 7919) % 100000, "x" * (20 + i % 160)))

ddl("DROP TABLE IF EXISTS copy_ord;")
ddl("CREATE TABLE copy_ord (k INTEGER, v INTEGER, s TEXT ENCODING NONE) WITH (FRAGMENT_SIZE=1000);")
ddl("COPY copy_ord FROM '%s' WITH (header='false', source_type='delimited_file', buffer_size=4096, threads=8);" % CSV)

n = q("SELECT COUNT(*) FROM copy_ord;").strip().splitlines()
check("rowcount", n and n[-1] == str(N), str(n))

# physical order: SELECT without ORDER BY returns fragments in order at
# this scale; a perfectly ordered import yields exactly 0..N-1.
got = [int(l.strip()) for l in q("SELECT k FROM copy_ord;").splitlines()
       if l.strip().lstrip("-").isdigit()]
check("row count matches fixture", len(got) == N, "got %d" % len(got))

descents = sum(1 for a, b in zip(got, got[1:]) if b < a)
check("no out-of-order rows (pairwise descents)", descents == 0,
      "%d descents (%.1f%%)" % (descents, 100.0 * descents / max(len(got) - 1, 1)))
check("exact file order", got == list(range(N)),
      "first deviation at idx %d" % next(
          (i for i, (a, b) in enumerate(zip(got, range(N))) if a != b), -1))

# uncompressed-stdin (decompressed) path shares the same driver; covered
# implicitly. threads=1 control: always ordered.
ddl("DROP TABLE IF EXISTS copy_ord_1t;")
ddl("CREATE TABLE copy_ord_1t (k INTEGER, v INTEGER, s TEXT ENCODING NONE) WITH (FRAGMENT_SIZE=1000);")
ddl("COPY copy_ord_1t FROM '%s' WITH (header='false', source_type='delimited_file', buffer_size=4096, threads=1);" % CSV)
g1 = [int(l.strip()) for l in q("SELECT k FROM copy_ord_1t;").splitlines()
      if l.strip().lstrip("-").isdigit()]
check("threads=1 control exact order", g1 == list(range(N)),
      "descents=%d" % sum(1 for a, b in zip(g1, g1[1:]) if b < a))

print("=== %d/%d checks green ===" % (5 - len(failures), 5))
sys.exit(1 if failures else 0)
