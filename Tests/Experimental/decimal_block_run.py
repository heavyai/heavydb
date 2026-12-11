# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build and time the two group layouts, in separate binaries, with identical flags.

Example: CUDA_VISIBLE_DEVICES=GPU-... python decimal_block_run.py manifest.txt results
         --ccbin /usr/bin/g++-11 --cpus 32-47 --synthetic-cpus 32-39
"""
if not __debug__:
    raise RuntimeError("sample validation requires Python without -O")

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import statistics as st
import subprocess as sp
from collections import defaultdict
from pathlib import Path

ap=argparse.ArgumentParser()
ap.add_argument("manifest",type=Path)
ap.add_argument("results",type=Path)
ap.add_argument("--ccbin",default="g++-11")
ap.add_argument("--nvcc",default="nvcc")
ap.add_argument("--cpus",required=True,help="inclusive range on one NUMA node")
ap.add_argument("--synthetic-cpus",required=True)
a=ap.parse_args()
a.results.mkdir(exist_ok=False)
src=Path(__file__).resolve().with_name("decimal_block_sum.cu")
info={"source_sha256":hashlib.sha256(src.read_bytes()).hexdigest(),
      "nvcc":sp.check_output([a.nvcc,"--version"],text=True),
      "host_compiler":sp.check_output([a.ccbin,"--version"],text=True).splitlines()[0],
      "gpu":os.environ["CUDA_VISIBLE_DEVICES"], "uname":platform.uname()._asdict(),
      "cpus":a.cpus, "synthetic_cpus":a.synthetic_cpus,"build":{}}
summary=[]
for regs in (False,True):
    layout="static" if regs else "indexed"
    exe=(a.results/("bench-"+layout)).resolve()
    args=[a.nvcc,"-O3","-std=c++17","-arch=sm_90","-ccbin="+a.ccbin,
          "-Xcompiler=-fopenmp,-march=native","-Xptxas=-v"]
    if regs:args+=["-DEXPERIMENT_REGISTER_GROUPS"]
    info["build"][layout]=args
    with (a.results/(layout+".build")).open("w") as f:
        sp.run([*args,src,"-o",exe],check=True,stdout=f,stderr=sp.STDOUT)
    for tag,pins,argv in (("synthetic",a.synthetic_cpus,["67108864","16"]),
                          ("sf1000",a.cpus,["--sf1000",str(a.manifest),"12"])):
        lo,hi=map(int,pins.split("-"))
        name=f"{tag}-{layout}"
        env=dict(os.environ,OMP_NUM_THREADS=str(hi-lo+1),OMP_PROC_BIND="close",OMP_PLACES="cores")
        raw=a.results/(name+".csv")
        with raw.open("w") as out,(a.results/(name+".log")).open("w") as log:
            sp.run(["taskset","-c",pins,exe,*argv],check=True,env=env,stdout=out,stderr=log)
        data=defaultdict(dict)
        for r in csv.DictReader(raw.open()):
            groups=data[(r["shape"],int(r["groups"]),r["device"])].setdefault(int(r["pair"]),{})
            assert r["mode"] not in groups
            groups[r["mode"]]=float(r["ms"])
        assert len(data)==(2 if tag=="sf1000" else 6)
        for (shape,g,device),pairs in data.items():
            assert len(pairs)==(12 if tag=="sf1000" else 16)
            ratio=[v["wide128"]/v["block64"] for v in pairs.values()]
            summary.append(dict(shape=shape,groups=g,device=device,layout=layout,
                 wide_ms=st.median(v["wide128"] for v in pairs.values()),
                 block_ms=st.median(v["block64"] for v in pairs.values()),
                 paired_speedup=st.median(ratio),
                 ratio_iqr=st.quantiles(ratio,method="inclusive")[::2]))
        print(name,"PASS",flush=True)
(a.results/"summary.json").write_text(json.dumps(summary,indent=2))
(a.results/"environment.json").write_text(json.dumps(info,indent=2))
