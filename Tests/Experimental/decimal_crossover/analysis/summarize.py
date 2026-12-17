# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Summarize interleaved A/B timings; Python 3.9+, no third-party dependencies."""

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path


def read_pairs(path):
    pairs = defaultdict(dict)
    with path.open(newline="") as inp:
        for row in csv.DictReader(inp):
            cap = int(row["cap"])
            pair = (row.get("batch", ""), row["pair"])
            key = (row["layout"], row["shape"], row["device"].upper(), cap, pair)
            mode, ms = row["mode"], float(row["ms"])
            arm = int(row["arm"])
            if (cap < 1 or int(row["pair"]) < 0 or arm not in (0, 1) or
                    not math.isfinite(ms) or ms <= 0 or
                    mode not in ("wide128", "block64") or mode in pairs[key]):
                raise ValueError(f"invalid or duplicate timing in {path}: {row}")
            pairs[key][mode] = (ms, arm)
    if not pairs:
        raise ValueError(f"no timings in {path}")
    cells = defaultdict(dict)
    for (*cell, pair), arms in pairs.items():
        if len(arms) != 2:
            raise ValueError(f"unpaired timing in {path}: {cell}, {pair}")
        if arms["wide128"][1] == arms["block64"][1]:
            raise ValueError(f"invalid recorded arm ordering: {cell}, {pair}")
        cells[tuple(cell)][pair] = (arms["wide128"][0], arms["block64"][0],
                                    arms["wide128"][1])
    return cells


def summarize(dataset, cells):
    summaries = []
    grids = defaultdict(dict)
    for (layout, shape, device, cap), measurements in sorted(cells.items()):
        n = len(measurements)
        if n < 12:
            raise ValueError(f"expected at least twelve pairs: {layout}, {shape}, {cap}")
        grids[layout, shape, device][cap] = set(measurements)
        wide, blocked, wide_second = zip(*measurements.values())
        if sum(wide_second) * 2 != n:
            raise ValueError(f"unbalanced arm order: {layout}, {shape}, {device}, {cap}")
        ratios = [a/b for a, b in zip(wide, blocked)]
        q1, median, q3 = statistics.quantiles(ratios, n=4, method="inclusive")
        wins = sum(r > 1 for r in ratios)
        summaries.append(dict(dataset=dataset, layout=layout, shape=shape, device=device,
                              cap=cap, pairs=n, wide_ms=statistics.median(wide),
                              blocked_ms=statistics.median(blocked), median=median,
                              q1=q1, q3=q3, wins=wins,
                              win=median >= 1.05 and 5*wins >= 4*n))
    for grid, caps in grids.items():
        if any(pairs != next(iter(caps.values())) for pairs in caps.values()):
            raise ValueError(f"different pair IDs at different caps in {grid}")
    return summaries


def check_published_grid(rows):
    base_caps = {1, 2, 4, 8, 9, 16, 32, 64, 92, 128}
    expected = set()
    for dataset, shapes, n in [("synthetic", ["scalar", "keyed4"], 24),
                               ("sf1000-part00", ["q1_charge_part00"], 12)]:
        for device in ["GPU", "CPU"]:
            caps = base_caps.copy()
            if device == "CPU":
                caps.update([256, 512, 922, 2048, 8192])
                if dataset == "sf1000-part00":
                    caps.update([1024, 4096])
            expected.update((dataset, layout, shape, device, cap, n)
                            for layout in ["indexed", "static"] for shape in shapes
                            for cap in caps)
    got = {tuple(r[k] for k in ["dataset", "layout", "shape", "device", "cap", "pairs"])
           for r in rows}
    if got != expected:
        raise ValueError(f"grid mismatch: missing={expected-got}, unexpected={got-expected}")


def crossover(rows):
    by_grid = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in ("dataset", "layout", "shape", "device"))
        by_grid[key].append(row)
    thresholds = []
    for (dataset, layout, shape, device), group in sorted(by_grid.items()):
        group = sorted(group, key=lambda r: r["cap"])
        threshold = None
        for row in reversed(group):
            if not row["win"]:
                break
            threshold = row["cap"]
        thresholds.append(dict(dataset=dataset, layout=layout, shape=shape, device=device,
                               first_sustained_cap=threshold, largest_cap=group[-1]["cap"],
                               winning_caps=" ".join(str(r["cap"]) for r in group if r["win"])))
    return thresholds


def write(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".8g") if isinstance(v, float) else v
                             for k, v in row.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--synthetic", type=Path, required=True)
    p.add_argument("--real", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check-published-grid", action="store_true",
                   help="require all original benchmark configurations and pair counts")
    args = p.parse_args()
    cells = summarize("synthetic", read_pairs(args.synthetic))
    cells += summarize("sf1000-part00", read_pairs(args.real))
    if args.check_published_grid:
        check_published_grid(cells)
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "by-cap.csv", cells)
    write(args.out / "crossovers.csv", crossover(cells))


if __name__ == "__main__":
    main()
