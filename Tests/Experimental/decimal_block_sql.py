# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SQL controls for a disposable HeavyDB database, using its generated Thrift client.

Call run(client, session_id) on a new catalog started with scalable decimals ON.
The two-stage query is a SQL prototype, not a native planner implementation.
"""
if not __debug__:
    raise RuntimeError("SQL result validation requires Python without -O")

from decimal import Decimal as D
from time import perf_counter
import json

import pyarrow as pa
from heavydb.common.ttypes import TDeviceType
from heavydb.thrift.ttypes import TArrowTransport, TExecuteMode


def run(c, sid, n=262147, pairs=8):
    table = "blocksum_lab"
    c.sql_execute(sid, f"CREATE TABLE {table} (rid INT NOT NULL, g INT NOT NULL, "
                  "qty DECIMAL(15,2), price DECIMAL(15,2), disc DECIMAL(3,2), "
                  "tax DECIMAL(3,2), coeff BIGINT, tick DECIMAL(7,6) NOT NULL) "
                  "WITH (fragment_size=65536);", False, "", -1, -1)
    charge, quantity = [0,0,0,None], [0,0,0,None]
    for start in range(0,n,16384):
        cols=[[] for _ in range(8)]
        for i in range(start,min(n,start+16384)):
            g=i%4
            sign=-1 if g==1 or (g==2 and i>=n//2) else 1
            price=sign*(89500000000+i%10000000)
            d,t=i%11,i%9
            coef=price*(100-d)*(100+t)
            q=100*(1+i%50)
            valid=g!=3 and i%53!=0
            assert abs(coef)<10**15
            if valid:
                charge[g]+=coef
                quantity[g]+=q
            # This release's binary Arrow import ABI uses unscaled int64 even
            # for decimal columns. SELECT's Arrow output is actual decimal128.
            row=[i,g,q if valid else None,price if valid else None,
                 d,t,coef if valid else None,1]
            for dst,v in zip(cols,row): dst.append(v)
        types=[pa.int32(),pa.int32()]+[pa.int64()]*6
        batch=pa.record_batch([pa.array(a,type=t) for a,t in zip(cols,types)],
                              names="rid g qty price disc tax coeff tick".split())
        buf=pa.BufferOutputStream()
        with pa.ipc.new_stream(buf,batch.schema) as w: w.write_batch(batch)
        c.load_table_binary_arrow(sid,table,buf.getvalue().to_pybytes(),False)
    assert charge[0]>2**63 and charge[1]<-2**63 and -2**63<charge[2]<2**63
    queries={
        "quantity":f"SELECT g,SUM(qty) FROM {table} GROUP BY g",
        "q1_charge":f"SELECT g,SUM(price*(1-disc)*(1+tax)) FROM {table} GROUP BY g",
        "rowwide":f"SELECT g,SUM(CAST(coeff AS DECIMAL(15,0))*tick) FROM {table} GROUP BY g",
        "blocked":f"SELECT g,SUM(CAST(subtotal AS DECIMAL(18,0))*u) FROM "
                  f"(SELECT g,rid/512 AS tile,SUM(coeff) AS subtotal,MAX(tick) AS u "
                  f"FROM {table} GROUP BY g,rid/512) b GROUP BY g",
    }
    for mode in ("CPU","GPU"):
        c.set_execution_mode(sid,getattr(TExecuteMode,mode))
        def check(label,pair):
            sql=queries[label]
            start=perf_counter()
            f=c.sql_execute_df(sid,sql,TDeviceType.CPU,0,-1,TArrowTransport.WIRE)
            wall=1000*(perf_counter()-start)
            z=pa.ipc.open_stream(f.df_buffer).read_all()
            z.validate(full=True)
            assert pa.types.is_decimal(z.schema.types[1]),z.schema
            scale,expected=(2,quantity) if label=="quantity" else (6,charge)
            assert z.schema.types[1].scale==scale
            rows=sorted(zip(*(a.to_pylist() for a in z.columns)))
            assert rows==[(g,None if x is None else D(x).scaleb(-scale))
                          for g,x in enumerate(expected)],(label,z.schema,rows,expected)
            print(json.dumps(dict(device=mode,query=label,sql=sql,pair=pair,
                    rows=rows,schema=str(z.schema.types[1]),wall_ms=wall,
                    engine_ms=f.execution_time_ms),default=str),flush=True)
        check("quantity",-1)
        check("q1_charge",-1)
        for pair in range(-2,pairs):
            order=("rowwide","blocked") if pair%2==0 else ("blocked","rowwide")
            for label in order: check(label,pair)
