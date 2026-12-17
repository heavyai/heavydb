# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare narrow, verified Q1 inputs from actual dbgen Parquet on local storage."""
if not __debug__:
    raise RuntimeError("input validation requires Python without -O")

import argparse
from concurrent.futures import ProcessPoolExecutor
import datetime
import json
import os
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

GROUPS = {("A","F"):0,("N","F"):1,("N","O"):2,("R","F"):3}
CUTOFF = (datetime.date(1998,9,2)-datetime.date(1970,1,1)).days
NAMES = "l_extendedprice l_discount l_tax l_shipdate l_returnflag l_linestatus".split()


def prepare(job):
    src,stem=job
    pf=pq.ParquetFile(src)
    for name in NAMES[:3]:
        assert pf.schema_arrow.field(name).type==pa.decimal128(15,2)
    assert pf.schema_arrow.field("l_shipdate").type==pa.date32()
    sums=[0]*4
    hits=[0]*4
    n=0
    maxima=[0]*3
    with open(stem+".price","xb") as price,open(stem+".meta","xb") as meta:
        for b in pf.iter_batches(262144,columns=NAMES,use_threads=False):
            assert all(x.null_count==0 for x in b.columns)
            def coeff(a):
                x=np.frombuffer(a.buffers()[1],dtype="<i8",count=2*len(a),
                                offset=16*a.offset).reshape(-1,2)
                assert np.all(x[:,1]==0) and np.all(x[:,0]>=0)
                return x[:,0]
            p,d,t=map(coeff,b.columns[:3])
            for ix,arr in enumerate([p,d,t]): maxima[ix]=max(maxima[ix],int(arr.max()))
            assert maxima[0] <= 2**32-1 and maxima[1]<=10 and maxima[2]<=8
            def labels(a):
                z=pc.dictionary_encode(a)
                return z.dictionary.to_pylist(),z.indices.to_numpy()
            rf,r=labels(b.columns[4])
            ls,l=labels(b.columns[5])
            lookup=np.array([[GROUPS.get((x,y),255) for y in ls] for x in rf],dtype=np.uint8)
            g=lookup[r,l]
            assert np.all(g<4)
            dates=b.columns[3].view(pa.int32()).to_numpy()
            g[dates>CUTOFF]=4
            p.astype("<u4").tofile(price)
            (g.astype("<u2")|(d.astype("<u2")<<3)|(t.astype("<u2")<<7)).tofile(meta)
            # Oracle: exact int64 batch sums with a checked worst-case bound,
            # then Python arbitrary-precision merge; independent of CUDA/OMP.
            assert int(p.max())*100*108*len(p)<2**63
            charge=p*(100-d)*(100+t)
            for k in range(4):
                part=charge[g==k]
                sums[k]+=int(part.sum());hits[k]+=len(part)
            n+=len(p)
    assert n==pf.metadata.num_rows
    result=dict(source=str(src),stem=stem,rows=n,selected=hits,coefficients=sums,maxima=maxima)
    print(stem,n,flush=True)
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("parquet",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("--workers",type=int,default=6)
    args=ap.parse_args()
    args.output.mkdir(exist_ok=False)
    files=sorted(args.parquet.glob("*.parquet"))
    assert files
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        results=list(ex.map(prepare,[(p,str(args.output.resolve()/f"part{i:02}")) for i,p in enumerate(files)]))
    (args.output/"oracle.json").write_text(json.dumps(results,indent=2))
    with open(args.output/"manifest.txt","x") as f:
        for r in results:print(r["stem"],r["rows"],*r["coefficients"],file=f)
