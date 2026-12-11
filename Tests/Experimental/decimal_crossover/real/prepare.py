# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pack and independently verify the exact one-part SF1000 Q1 crossover input."""
if not __debug__:
    raise RuntimeError("input validation requires Python without -O")

import argparse
import hashlib
import json
import sys
from decimal import Decimal
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from decimal_block_sf import prepare


INPUTS = {
    "part00": (300005790, "70938687b5a97608e8549445e293d36ae816eef38ccdbb4c9ee1f64b6eb04162",
               {".price": "8d178be1c03aceefdf0e5c56b949dd9a7679d8c39db00a5aa983d8fee9f900f2",
                ".meta": "57e03446c1f09388a14f05145b800798b79d35fbb43c7d49dfb8018ec507c521"}),
    "part19": (300011427, "644bd09b310a7f0c64fd746befad079d9d0394137cfe7f8f56773b6e3417f4ba",
               {".price": "32e496eeb3951bddf98157ea14d3955c268ed5a6cb4e2f97826444316a781d67",
                ".meta": "bafb5ba44a7f357d18ad1296c02e3a0fa4563cc6276b6f6282cf3c5a5df27b1f"}),
}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("parquet", type=Path)
    ap.add_argument("new_output", type=Path)
    ap.add_argument("--holdout", action="store_true", help="verify part19 instead of part00")
    args = ap.parse_args()
    source, output = args.parquet.resolve(), args.new_output.resolve()
    if any(c.isspace() for c in str(output)):
        ap.error("the native manifest format requires a whitespace-free output path")
    part = "part19" if args.holdout else "part00"
    count, parquet_hash, hashes = INPUTS[part]
    if digest(source) != parquet_hash:
        ap.error(f"source is not the measured {part} Parquet file; no output written")
    output.mkdir()
    stem = output / part
    data = prepare((source, str(stem)))
    if data["rows"] != count or any(digest(stem.with_suffix(ext)) != h for ext, h in hashes.items()):
        raise ValueError("packed row count or column digest differs from the measured input")

    with duckdb.connect() as db:
        db.execute("SET threads=12")
        db.execute("SET memory_limit='4GB'")
        rows = db.execute("""
            SELECT l_returnflag, l_linestatus, COUNT(*),
                   SUM(l_extendedprice * (1 - l_discount) * (1 + l_tax))
            FROM read_parquet(?) WHERE l_shipdate <= DATE '1998-09-02'
            GROUP BY l_returnflag, l_linestatus ORDER BY 1, 2
        """, [str(source)]).fetchall()
    expected = [(a, b, n, Decimal(c).scaleb(-6)) for (a, b), n, c in zip(
        (("A", "F"), ("N", "F"), ("N", "O"), ("R", "F")),
        data["selected"], data["coefficients"], strict=True)]
    if rows != expected:
        raise ValueError(f"reference query disagrees with packed coefficients: {rows}")
    (output / "oracle.json").write_text(json.dumps(data, indent=2) + "\n")
    with (output / "manifest.txt").open("x") as manifest:
        print(stem, data["rows"], *data["coefficients"], file=manifest)


if __name__ == "__main__":
    main()
