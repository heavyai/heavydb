# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent SF1000 reference: run SQL over original Parquet, not packed inputs."""
if not __debug__:
    raise RuntimeError("oracle validation requires Python without -O")

import json
import sys
from decimal import Decimal
from pathlib import Path

import duckdb

parts = json.loads(Path(sys.argv[2]).read_text())
db = duckdb.connect()
db.execute("SET threads=12")
sql = """SELECT l_returnflag, l_linestatus, COUNT(*),
                SUM(l_extendedprice * (1 - l_discount) * (1 + l_tax))
         FROM read_parquet(?)
         WHERE l_shipdate <= DATE '1998-09-02'
         GROUP BY l_returnflag,l_linestatus ORDER BY 1,2"""
rows = db.execute(sql, [str(Path(sys.argv[1])/"*.parquet")]).fetchall()
expected = [
    (*key, sum(p["selected"][i] for p in parts),
     Decimal(sum(p["coefficients"][i] for p in parts)).scaleb(-6))
    for i,key in enumerate([("A","F"),("N","F"),("N","O"),("R","F")])
]
assert rows == expected, (rows, expected)
print(json.dumps(dict(duckdb=duckdb.__version__,rows=rows,sql=sql),default=str))
