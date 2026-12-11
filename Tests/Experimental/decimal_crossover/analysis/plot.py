# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plot primary same-layout comparisons from summarize.py's by-cap.csv."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("by_cap_csv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.by_cap_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), sharey=True,
                             layout="constrained")
    shapes = [("sf1000-part00", "q1_charge_part00", "Q1 charge (one real part)", "#1b6e66", "o"),
              ("synthetic", "keyed4", "Synthetic, four groups", "#984735", "s"),
              ("synthetic", "scalar", "Synthetic, scalar", "#41649c", "^")]
    for ax, (device, layout, title) in zip(axes, [
            ("CPU", "indexed", "CPU: 16 cores, indexed groups"),
            ("GPU", "static", "GPU: one H200, static group slots")]):
        for dataset, shape, label, color, marker in shapes:
            curve = sorted((r for r in rows if r["dataset"] == dataset and
                            r["shape"] == shape and r["layout"] == layout and
                            r["device"] == device), key=lambda r: int(r["cap"]))
            if not curve:
                raise ValueError(f"missing series: {device}, {layout}, {shape}")
            xs = [int(r["cap"]) for r in curve]
            ax.fill_between(xs, [float(r["q1"]) for r in curve],
                            [float(r["q3"]) for r in curve], color=color, alpha=.13)
            ax.plot(xs, [float(r["median"]) for r in curve], marker=marker,
                    color=color, label=label, lw=1.6, ms=4)
        ax.axhline(1, color="#303030", lw=.9, linestyle="--")
        ax.set(xscale="log", yscale="log", title=title,
               xlabel="Visited rows per narrow subtotal (log scale)")
        ax.set_xticks([1, 4, 16, 64, 256, 1024, 8192] if device == "CPU" else
                      [1, 4, 16, 64, 128])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.grid(axis="y", which="major", color="#c5c5c5", alpha=.5)
        ax.spines[["right","top"]].set_visible(False)
    ymin, ymax = axes[0].get_ylim()
    axes[0].set_yticks([x for x in [.03, .05, .1, .2, .3, .5, .75, 1, 1.25, 1.5, 2, 3, 4]
                        if ymin <= x <= ymax])
    axes[0].yaxis.set_major_formatter(ScalarFormatter())
    axes[0].set_ylabel("Wide time / blocked time (above 1 favors blocked)")
    axes[0].legend(fontsize=8, loc="lower right", frameon=False)
    fig.suptitle("Decimal SUM: when does widening less often pay off?", fontsize=15)
    fig.text(.01, -.025, "Lines: median of paired times. Shading: middle 50% of pairs. "
             "Resident reducer only; CPU and GPU panels use different layouts.", fontsize=9)
    fig.savefig(args.output, dpi=145, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
