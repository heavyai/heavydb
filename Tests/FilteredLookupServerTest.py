# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run from a build directory against a disposable heavydb test server.

Expect the move only with trusted constraints and experimental rewrites.
"""

import argparse
import subprocess
import uuid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="6274")
    parser.add_argument("--expect-move", action="store_true")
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
    fact, a, b, c, d, e, fk = (prefix + suffix for suffix in "fabcdek")
    try:
        sql(f"CREATE TABLE {fact} (i INT,a INT,b INT,c INT,d INT,e INT)")
        for dim in (a, b, c, d, e):
            sql(f"CREATE TABLE {dim} (id INT NOT NULL, tag INT, PRIMARY KEY(id))")
        sql(f"INSERT INTO {a} VALUES (1,11)")
        sql(f"INSERT INTO {b} VALUES (1,7),(2,4),(3,NULL),(4,7)")
        sql(f"INSERT INTO {c} VALUES (1,15),(2,25),(3,35)")
        sql(f"INSERT INTO {d} VALUES (1,41),(2,42)")
        sql(f"INSERT INTO {e} VALUES (1,51),(2,52)")
        sql(f"INSERT INTO {fact} VALUES "
            "(1,1,1,1,1,1),(1,1,1,1,1,1),(2,1,4,2,2,1),(3,1,1,3,1,1),"
            "(4,1,2,1,1,1),(5,1,3,1,1,1),(6,1,9,1,1,1),(7,1,NULL,1,1,1)")
        query = (f"SELECT f.i,a.tag,b.id,c.tag,d.tag,e.tag FROM {fact} f,{a} a,{b} b,"
                 f"{c} c,{d} d,{e} e WHERE f.a=a.id AND f.b=b.id AND f.c=c.id "
                 "AND f.d=d.id AND f.e=e.id AND b.tag=7 AND c.tag BETWEEN 15 AND 25")
        def check_plan(statement):
            plan = "\n".join(sql("EXPLAIN CALCITE " + statement))
            print(plan)
            if (plan.index(b + "]]") < plan.index(a + "]]")) != args.expect_move:
                raise AssertionError(plan)
            lines = [line.strip() for line in plan.splitlines()]
            scan = next(i for i, line in enumerate(lines) if b + "]]" in line)
            tag = 8 if "b.tag=8" in statement else 7
            if args.expect_move and lines[scan - 2:scan] != [
                "LogicalProject(id=[$0])", f"LogicalFilter(condition=[=($1, {tag})])"
            ]:
                raise AssertionError(plan)

        check_plan(query)
        rows = sorted(sql(query))
        if rows != ["1|11|1|15|41|51"] * 2 + ["2|11|4|25|42|51"]:
            raise AssertionError(rows)
        empty = query.replace("b.tag=7", "b.tag=8")
        check_plan(empty)
        rows = sql(empty)
        if rows != ["No rows returned."]:
            raise AssertionError(rows)
        # A trusted FK alone cannot eliminate the filtered parent.
        sql(f"CREATE TABLE {fk} (i INT,a INT,b INT NOT NULL,c INT,d INT,e INT, "
            f"CONSTRAINT {prefix}_fk FOREIGN KEY (b) REFERENCES {b} (id))")
        sql(f"INSERT INTO {fk} VALUES (1,1,1,1,1,1),(2,1,2,1,1,1),"
            "(3,1,1,3,1,1),(4,1,1,3,1,1),(5,1,1,3,1,1),"
            "(6,1,1,3,1,1),(7,1,1,3,1,1),(8,1,1,3,1,1)")
        for target in ("COUNT(*)", "DISTINCT f.i"):
            statement = f"SELECT {target} FROM " + query.split(" FROM ")[1].replace(fact, fk)
            check_plan(statement)
            rows = sql(statement)
            if rows != ["1"]:
                raise AssertionError(rows)
    finally:
        for table in (fk, fact, a, b, c, d, e):
            sql(f"DROP TABLE IF EXISTS {table}")


if __name__ == "__main__":
    main()
