# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run from a build directory against a disposable heavydb test server.

Compare the first dimension scan at positive and zero planner budgets.
The rewrites-off run independently checks the same SQL result.
"""

import argparse
import subprocess
import uuid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="6274")
    parser.add_argument("--rewrites", action="store_true")
    parser.add_argument("--zero-budget", action="store_true")
    args = parser.parse_args()

    def sql(statement):
        result = subprocess.run(
            ["bin/heavysql", "-q", "-p", "HyperInteractive", "--port", args.port],
            input=statement + ";\n", text=True, capture_output=True, check=True
        )
        if result.stderr.strip():
            raise RuntimeError(result.stderr)
        return result.stdout.strip().splitlines()

    prefix = "lookup_" + uuid.uuid4().hex[:10]
    fact, dim = prefix + "f", prefix + "d"
    try:
        sql(f"CREATE TABLE {fact} (i INT NOT NULL, product INT NOT NULL)")
        sql(f"CREATE TABLE {dim} (id INT NOT NULL, brand TEXT ENCODING DICT(32), "
            "container TEXT ENCODING DICT(32), label TEXT ENCODING DICT(32), "
            "PRIMARY KEY(id))")
        sql(f"INSERT INTO {dim} VALUES (1,'blue','box','first'),(2,'red','box','other'),"
            "(3,'blue','bag','other'),(4,'blue','box','last'),(5,NULL,'box','other')")
        sql(f"INSERT INTO {fact} VALUES (1,1),(1,1),(2,4),(3,2),(4,3),(5,5),"
            "(100,1),(100,4),(100,2),(100,3),(100,5)")
        # A tiny lookup is already filtered by another rule. Cross the large
        # lookup threshold and budget six words per row against the driver.
        sql(f"INSERT INTO {dim} SELECT CAST(i AS INT),'green','empty','unused' "
            "FROM TABLE(generate_series(10,1000009)) t(i)")
        sql(f"INSERT INTO {fact} SELECT CAST(i AS INT), 9 "
            "FROM TABLE(generate_series(1, 6100000)) t(i)")
        if (sql(f"SELECT COUNT(*) FROM {fact}") != ["6100011"]
                or sql(f"SELECT COUNT(*) FROM {dim}") != ["1000005"]):
            raise AssertionError("missing fixture rows")
        query = (f"SELECT f.i,d.label FROM {fact} f,{dim} d "
                 "WHERE d.id=f.product AND d.brand='blue' AND d.container='box' "
                 f"AND f.i < (SELECT 0.2 * AVG(g.i) FROM {fact} g WHERE g.product=d.id)")
        plan = sql("EXPLAIN CALCITE " + query)
        print("\n".join(plan))
        # Inspect the first (payload-bearing) scan, not the aggregate's keyset.
        scan = next(i for i, line in enumerate(plan) if dim + "]]" in line)
        parent = plan[scan - 1]
        pushed = "LogicalFilter" in parent and "'blue'" in parent and "'box'" in parent
        if args.rewrites and pushed == args.zero_budget:
            raise AssertionError(plan)
        rows = sorted(sql(query))
        if rows != ["1|first", "1|first", "2|last"]:
            raise AssertionError(rows)
    finally:
        for table in (fact, dim):
            sql(f"DROP TABLE IF EXISTS {table}")


if __name__ == "__main__":
    main()
