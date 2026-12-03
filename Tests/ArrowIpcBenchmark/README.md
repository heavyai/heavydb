# Arrow wire round-trip benchmark

`wire_benchmark.py` measures the latency of a CPU `sql_execute_df` RPC using Arrow
`WIRE` transport. The client starts its monotonic timer just before making the call
and stops it when Thrift returns the frame. The interval includes planning,
execution, conversion, serialization and loopback transfer; it excludes fixture
loading, Arrow decoding and validation. This is not a converter-only microbenchmark.

## Reproduce

Use a disposable database and an account allowed to create, load and drop tables.
The client creates a uniquely named table for each size and drops it after use.
It requires Python 3, PyArrow, the Python Thrift runtime, and Python bindings
generated from this repository's `heavy.thrift` with a matching Thrift compiler.
Start the servers separately; the client neither starts them nor changes server flags.

From the repository root, for one server:

```bash
(
  set -eu
  : "${HEAVYDB_PORT:?set to the local test server port}"
  : "${HEAVYDB_PASSWORD:?set the test user password}"
  export HEAVYDB_PASSWORD
  bindings=$(mktemp -d)
  trap 'rm -rf "$bindings"' EXIT
  thrift -r --gen py -out "$bindings" heavy.thrift
  PYTHONPATH="$bindings${PYTHONPATH:+:$PYTHONPATH}" \
    python3 -B Tests/ArrowIpcBenchmark/wire_benchmark.py \
      --port "$HEAVYDB_PORT" --label local --sizes 8192 10001 65536 \
      --warmups 2 --repeats 9
)
```

For an A/B comparison, use the same client against both servers. Match build
options, CPU affinity, explicit CPU thread count, feature flags, result cache
settings, fragment layout and data. Use the same warmups for each case and vary
the visit order so a revision does not always run first. The JSON lines distinguish
warmups from measurements. Compare the decoded hashes by shape and row count,
not the bytes of dictionary IDs or the incidental row order.

## Workload

The narrow projection returns an integer ID and one string. The wide projection
returns eight columns: the ID, four independently encoded high-cardinality strings,
a seven-value string column, a BIGINT and a boolean. The filter omits one loaded
row. Above 10,000 result rows, the low-cardinality column qualifies for bulk
dictionary fetch and keeps an unused eighth string; the high-cardinality columns
use sparse dictionaries. At 8,192 rows the low-cardinality column also takes the
sparse path. Every returned ID and value is checked against the generated inputs.

## Comparison design

- A: [PR8](https://github.com/heavyai/heavydb/commit/d3c13ba71aa4a7e7ff6116bfc78d4ca90f29ea4f);
  B: [PR9](https://github.com/heavyai/heavydb/commit/c6dec29bbd8c8bf45fcb3d9dcf6f99d862dea59b).
  Use CPU-only Release builds, GCC 11, TBB, the same Python client and loopback RPC.
- Four fresh server processes in A-B-B-A order, one at a time on one AMD EPYC 9554 host.
  Pin the server to the same four logical CPUs on each visit and the client to two
  different logical CPUs. Set `--cpu-threads=4`; affinity alone does not set the
  converter's thread limit.
- Leave the reduction pipeline and other acceleration features off. Disable the
  data recycler and query result-set cache on both revisions so a cached result
  cannot replace execution. The process, data buffers and compiled query can warm up.
  These are controlled flags-off measurements, not measurements of factory settings.
- On the first A/B pair, run sizes in ascending order, narrow projection first. On
  the second pair, reverse both orders. Each case gets two warmups followed by
  nine timed measurements per visit; do not pool warmups with measurements.

## Observed results

On 2026-12-03, both builds returned the expected typed values on all 264 requests. The table
reports client RPC latency in milliseconds: **median [25th, 75th percentile]**,
18 measured calls per revision per case. The 48 warmups are excluded.

| Rows | Columns | PR8 | PR9 |
| ---: | ---: | ---: | ---: |
| 8,192 | 2 | 13.77 [11.98, 14.32] | 13.77 [12.59, 14.50] |
| 8,192 | 8 | 35.51 [34.42, 36.05] | 34.94 [34.14, 35.66] |
| 10,001 | 2 | 12.31 [12.12, 12.49] | 13.81 [13.62, 13.88] |
| 10,001 | 8 | 31.91 [31.70, 32.14] | 36.60 [36.31, 36.84] |
| 65,536 | 2 | 41.09 [40.69, 42.01] | 40.08 [37.53, 41.13] |
| 65,536 | 8 | 173.70 [171.83, 175.43] | 141.84 [141.42, 143.66] |

At 10,001 rows the wide RPC took **14.7% longer** on PR9. At 65,536 rows
it took **18.3% less time**. Both directions held when the server order was
reversed. The narrow result at 8,192 rows differed by less than 0.01 ms in
pooled medians. See [all measured samples](sample-latencies.csv) for the
individual visits; the percentiles describe within-run variability, not
confidence intervals.

A separate untimed PR9 trace of the largest wide case confirmed sparse and
bulk dictionary work followed by row conversion and wire serialization. The A/B
comparison changes revision, not one constant at a time. It does not identify a
single cause of the slowdown, establish an optimal worker threshold, or predict
throughput under concurrency, on GPUs, or over a remote network.
