# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reproduce the primary measured visits. Run only on CPUs and a GPU reserved for you."""
import argparse
import csv
import itertools
import json
import os
import random
import subprocess
from pathlib import Path


SYNTHETIC = (("indexed", 0, 100003), ("static", 0, 100019),
             ("static", 1, 200017), ("indexed", 1, 200029))
REAL = (("indexed", "CPU"), ("static", "GPU"), ("indexed", "GPU"), ("static", "CPU"))
CONTROLS = (("static", "GPU"), ("indexed", "CPU"), ("indexed", "GPU"), ("static", "CPU"))
GPU_CAPS = (1, 2, 4, 8, 9, 16, 32, 64, 92, 128)
CPU_CAPS = GPU_CAPS + (256, 512, 922, 1024, 2048, 4096, 8192)


def schedule(layout, device, suite="real"):
    caps = GPU_CAPS if device == "GPU" else CPU_CAPS
    seed = 10341211 + (suite != "real") + 100 * (device == "GPU") + 17 * (layout == "static")
    rng = random.Random(seed)
    if suite == "no_split":
        perms = list(itertools.permutations(range(3)))
        rng.shuffle(perms)
        visits = [(0, 1, 2), (2, 1, 0), *perms, *(p[::-1] for p in perms)]
        for i, order in enumerate(visits):
            yield (128 if device == "GPU" else 8192), i - 2, *order, seed
        return
    if suite == "holdout":
        caps = (9, 64, 92, 128) if device == "GPU" else (16, 32, 64, 92, 128, 8192)
    phase = {cap: rng.randrange(2) for cap in caps}
    for pair in range(-2, 12):
        order = list(caps)
        rng.shuffle(order)
        for cap in order:
            yield cap, pair, (pair + phase[cap]) % 2, seed


def write_schedule(path, layout, device, suite="real"):
    with path.open("x") as out:
        for row in schedule(layout, device, suite):
            print(*row, file=out)


def collect(output, names):
    """Preserve the actual sequence and labels; exclude only negative (warmup) pairs."""
    with (output / "timings.csv").open("x", newline="") as merged:
        writer = None
        for name in names:
            with (output / (name + ".csv")).open(newline="") as inp:
                reader = csv.DictReader(inp)
                if not writer:
                    writer = csv.DictWriter(merged, fieldnames=reader.fieldnames)
                    writer.writeheader()
                if reader.fieldnames != writer.fieldnames:
                    raise ValueError(f"inconsistent CSV schema: {name}")
                writer.writerows(row for row in reader if int(row["pair"]) >= 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("suite", choices=("real", "synthetic", "no_split", "holdout"))
    ap.add_argument("build", type=Path)
    ap.add_argument("new_output", type=Path)
    ap.add_argument("--gpu", help="one reserved CUDA device UUID or ordinal")
    ap.add_argument("--manifest", type=Path, help="verified one-part input (real only)")
    ap.add_argument("--device", choices=("CPU", "GPU", "both"), default="both",
                    help="real suite only; both is the measured order")
    ap.add_argument("--first-cpu", type=int, help="first of 16 consecutive physical cores")
    ap.add_argument("--node", type=int, help="NUMA memory node for those cores")
    args = ap.parse_args()
    real = args.suite != "synthetic"
    if real and not (args.manifest and args.manifest.is_file()):
        ap.error("real requires --manifest pointing to an existing packed input")
    if not real and (args.device != "both" or args.manifest):
        ap.error("the synthetic driver exercises both devices with generated inputs")
    if (not real or args.device != "CPU") and (not args.gpu or "," in args.gpu):
        ap.error("specify exactly one reserved --gpu")
    first = args.first_cpu if args.first_cpu is not None else (80 if real else 32)
    node = args.node if args.node is not None else (1 if real else 0)
    if not 0 <= first <= 2**31 - 16 or node < 0:
        ap.error("invalid core range or NUMA node")
    prefix = ["numactl", f"--physcpubind={first}-{first+15}", f"--membind={node}"]
    common = dict(OMP_NUM_THREADS="16", CUDA_DEVICE_ORDER="PCI_BUS_ID")
    if real:
        common.update(OMP_PROC_BIND="close", OMP_PLACES="cores", OMP_DYNAMIC="FALSE")
    else:
        places = ",".join("{%d}" % i for i in range(first, first + 16))
        common.update(OMP_PROC_BIND="true", OMP_PLACES=places, OMP_DYNAMIC="false",
                      OMP_WAIT_POLICY="PASSIVE")
    output = args.new_output.resolve()
    build = args.build.resolve()
    output.mkdir()
    jobs = []
    if real:
        visits = {"real": REAL, "no_split": CONTROLS, "holdout": CONTROLS[:2]}[args.suite]
        for layout, device in visits:
            if args.device not in (device, "both"):
                continue
            name = f"{layout}-{device}"
            plan = output / (name + ".schedule")
            write_schedule(plan, layout, device, args.suite)
            jobs.append((name, device == "GPU", [str(build / f"{args.suite}-{layout}"), device,
                                                 str(args.manifest.resolve()), str(plan)]))
    else:
        for layout, batch, seed in SYNTHETIC:
            jobs.append((f"{layout}-b{batch}", True, [str(build / f"synthetic-{layout}"),
                "--batch", str(batch), "--rows", str(1 << 24), "--pairs", "12",
                "--warmups", "2", "--data-seed", "32591", "--shuffle-seed", str(seed)]))
    for name, uses_gpu, argv in jobs:
        env = dict(common, CUDA_VISIBLE_DEVICES=args.gpu if uses_gpu else "")
        if real and not uses_gpu:
            env["DECIMAL_BENCH_FIRST_CPU"] = str(first)
        (output / (name + ".json")).write_text(json.dumps(
            {"argv": prefix + argv, "environment_overrides": env}, indent=2) + "\n")
        with (output / (name + ".csv")).open("x") as out, (output / (name + ".log")).open("x") as log:
            subprocess.run(prefix + argv, env={**os.environ, **env}, stdout=out,
                           stderr=log, check=True)
    collect(output, [name for name, _, _ in jobs])


if __name__ == "__main__":
    main()
