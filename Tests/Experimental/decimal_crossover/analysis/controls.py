# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the separate real-data controls (not part of the primary crossover grid)."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("control", choices=("no_split", "holdout"))
    ap.add_argument("timings_csv", type=Path)
    ap.add_argument("output_csv", type=Path)
    args = ap.parse_args()
    full = args.control == "no_split"
    pairs = ([("wide128", "fixed64"), ("wide128", "runtime64"), ("runtime64", "fixed64")]
             if full else [("wide128", "block64")])
    modes = {m for pair in pairs for m in pair}
    cells = defaultdict(dict)
    with args.timings_csv.open(newline="") as inp:
        for row in csv.DictReader(inp):
            key = row["layout"], row["device"], int(row["cap"])
            sample = (int(row["pair"]), row["mode"])
            ms = float(row["ms"])
            if (not math.isfinite(ms) or ms <= 0 or sample in cells[key] or
                    row["oracle_ok"] != "1" or row["shape"] != ("q1_charge_part00" if full else "q1_charge_part19")):
                raise ValueError(f"invalid observation: {row}")
            cells[key][sample] = ms
    expected_grid = ({(l, d, c) for l in ("indexed", "static") for d, c in
                      (("CPU", 8192), ("GPU", 128))} if full else
                     {("indexed", "CPU", c) for c in (16, 32, 64, 92, 128, 8192)} |
                     {("static", "GPU", c) for c in (9, 64, 92, 128)})
    if cells.keys() != expected_grid:
        raise ValueError("incomplete control grid")
    rows = []
    visits = (("static", "GPU"), ("indexed", "CPU"), ("indexed", "GPU"), ("static", "CPU"))
    for layout, device, cap in sorted(cells, key=lambda k: (visits.index(k[:2]), k[2])):
        observations = cells[layout, device, cap]
        if observations.keys() != {(p, m) for p in range(12) for m in modes}:
            raise ValueError(f"unexpected modes or pairs in {layout}, {device}, {cap}")
        for num, den in pairs:
            a = [observations[i, num] for i in range(12)]
            b = [observations[i, den] for i in range(12)]
            ratios = [x / y for x, y in zip(a, b)]
            q1, mid, q3 = quantiles(ratios, method="inclusive")
            wins = sum(r > 1 for r in ratios)
            rows.append(dict(layout=layout, device=device, cap=cap, numerator=num,
                             denominator=den, pairs=12, median_num_ms=median(a),
                             median_den_ms=median(b), paired_median=mid, q1=q1, q3=q3,
                             wins=wins, meets_rule=mid >= 1.05 and wins / 12 >= 0.8))
    with args.output_csv.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
