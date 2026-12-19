# GPU Query Acceleration and Native Storage Guide

This guide brings together HeavyDB's query, transfer, and storage options to help you
choose experiments for your workload. The options can keep more joins, intermediate
results, and reductions on GPUs, including plans that previously fell back to CPU or
reached memory and hash-table limits. Each feature section describes where an option
can help, the conditions it needs, and ways to compare its behavior with the existing path.

On seven NVIDIA H200 NVL GPUs, all 22 TPC-H queries and all 13 Star Schema
Benchmark (SSB) queries at SF=1000 matched their reference answers. Both runs
used the same server, planner and client builds, the [read-only test
profile](#tpc-h-configuration), [workload-specific schemas](#benchmark-table-layouts)
and local Arrow shared memory. Both CPU retry paths were disabled. Each query
ran once to warm up and then 20 times for measurement before the client moved
to the next query.

The reference host had two 64-core AMD EPYC 9554 CPUs and two NUMA nodes.
Three GPUs were local to one node and four to the other. `nvidia-smi topo -m`
reported `NODE` for GPU pairs within a node and `SYS` across nodes. The build
used CUDA 13.2 with driver 580.159.04 on the host. Both runs enabled trust
in declared keys and set the dictionary LIKE limit to 300 million entries.
Validate the keys on your data before enabling trust.

| Workload | [Hot timing metric](#interpreting-performance-measurements) | Sum of per-query means | Sum of per-query minima |
|---|---|---:|---:|
| TPC-H | HeavyDB execution | 4,381.85 ms | 4,261.00 ms |
| TPC-H | Submission to client receipt | 4,675.41 ms | 4,567.10 ms |
| TPC-H | Query interval | 4,675.76 ms | 4,567.49 ms |
| SSB | HeavyDB execution | 820.25 ms | 792.00 ms |
| SSB | Submission to client receipt | 863.24 ms | 832.16 ms |
| SSB | Query interval | 863.43 ms | 832.33 ms |

The totals summarize 440 TPC-H and 260 SSB measurements, excluding warmups.
The query interval includes the gap before the next submission, except at the
end of each query's repetitions. Its sum describes this query-major schedule.
Use a separate suite-major run for elapsed time across a single pass through
the query set. These are engineering measurements, not
official TPC-H or SSB results. Measure first-use hydration and restart costs
separately from hot execution.

Most acceleration features are opt-in while validation continues across workloads
and deployments. Broadly applicable planner, execution and hydration improvements
may become defaults as that coverage grows. Options that change persistent storage
formats or depend on GPU topology may remain explicit choices.

For a new build, host or dataset, check the
[switch dependencies](#how-the-switches-depend-on-each-other) and follow the
[evaluation stages](#recommended-evaluation-sequence) before combining settings.
Check the [option reference](#complete-option-reference) against `heavydb --help`
and `heavydb --dev-options` on your binary. For qualification, see the
[strict and recovery profiles](#strict-and-fallback-validation-configurations) and
[existing test coverage](#existing-automated-coverage-and-its-limits).

## Status and scope

- With their feature flags disabled, HeavyDB does not select the opt-in planner rules,
  bitmap hash tables, result-reduction pipeline, lazy dictionary scan paths or direct
  temporary ResultSet peer reads. The storage writer switch is also off by default.
- CPU retry remains enabled by default. Keeping both paths enabled during an initial
  deployment provides recovery while you evaluate the GPU paths.
- `--trust-unenforced-table-constraints=true` lets the optimizer rely on declared
  primary, unique, and foreign keys. HeavyDB records these declarations without enforcing
  them on writes, so enabling trust depends on validating the data and keeping future
  writes consistent with the declarations. Invalid trusted keys can produce wrong results.
- Native compression and sidecar-only metadata change persistent table storage.
  To remove compression on an eligible table, set its policy to `NONE`, then
  [rewrite its existing payloads](#rewriting-an-existing-table) with the writer enabled.
  Sidecar-only metadata must be converted back to physical metadata pages before an
  older HeavyDB binary can open the table.
- The persistent cubin cache is disabled unless an explicit directory is configured.
  HeavyDB does not default it to `$HOME`.
- Storage compression does not improve a fully GPU-resident hot query. It targets disk
  footprint, restart hydration, CPU memory pressure, and first-use transfer volume.

### Terms and configuration scope

- **Native storage** is HeavyDB's own table storage, managed by FileMgr. A column's
  **chunk** holds its data for a table fragment. Foreign tables, such as external Parquet
  datasets, use different storage paths.
- A **ResultSet** is the engine's result for a query or an intermediate query step.
  Keeping it device-resident means retaining its data in GPU memory for a later consumer.
- A **payload** is the column data needed to produce a result, beyond the keys used to
  join, group, or filter rows.
- **Hydration** loads stored columns into the CPU or GPU buffer pools. H2D means
  host-to-device transfer; D2H means device-to-host transfer.
- A **baseline-hash aggregate** uses the engine's general hash-table layout for grouping.
  Here, "baseline hash" names an execution layout; it does not mean all features are off.
- **Peer copies** move bytes between GPUs. **Direct peer reads** let a kernel on one GPU
  dereference memory owned by another GPU. They have different capability requirements.
- **nvCOMP** provides optional compression/decompression libraries. CPU codec support
  and GPU decode support are separate build capabilities, each requiring the matching
  nvCOMP libraries in addition to any CUDA requirements.

Server option blocks are fragments to add to your normal `heavydb` launch
configuration. These settings apply at startup. The stream client has its own
command-line options. Test executables have separate option parsers, described in the
[test coverage section](#existing-automated-coverage-and-its-limits).

## Feature groups

The options are organized into six layers.

1. **Relational planning and metadata**

   HeavyDB can record declarative `PRIMARY KEY` (PK), `UNIQUE`, and `FOREIGN KEY` (FK)
   metadata.
   An opt-in Calcite rule set uses relational structure, nullability, and trusted key
   proofs to reduce data earlier. The rules do not match SQL text or TPC-H query numbers.

2. **GPU joins and reductions**

   Exact-membership and ranked bitmap hash tables cover eligible semi, anti, and inner
   joins. A device-resident reduction pipeline keeps eligible intermediate ResultSets on
   GPUs, reduces unnecessary host materialization, and supports aggregate,
   count-distinct, window, and multi-stage query shapes on GPUs.

3. **Input hydration and transport**

   GPU prefetch, batched fetch, native FileMgr CPU-buffer bypass, larger pinned transfer
   buffers, and selectable peer-copy transports reduce serialized reads and redundant
   copies. These paths retain compatibility fallbacks when a shape or allocation is not
   eligible.

4. **Native storage**

   Native FileMgr payloads can be written in framed Snappy, LZ4, GDeflate, or Bitcomp
  form for opted-in tables when the build provides the required codec support.
  Adaptive mode selects the smaller Snappy or Bitcomp-default representation per FileBuffer. Advisory manifests
   avoid repeated scattered metadata reads. An additional sidecar-only mode can remove
   physical metadata pages for eligible tables.

5. **String dictionary recovery and scans**

   Recovered dictionary payloads can be mapped without immediately rebuilding their ID
   lookup hashes. Associated scan and transformation paths avoid forcing recovery when a
   bounded storage scan is sufficient.

6. **Compilation and result delivery**

   An optional persistent cubin cache reuses validated GPU machine code across server
   restarts. CUDA 13 and newer builds can parallelize driver JIT split compilation. A
   persistent native query client can receive complete results through Thrift or Arrow;
   local Arrow shared memory avoids copying the IPC payload through Thrift.

These feature groups depend on correctness and lifecycle support for ResultSet ownership,
stream-ordered producer/consumer handoff, cancellation cleanup, CPU fallback, cache
invalidation, lazy-fetch handling, and deterministic boundary materialization. That
support is not separately configurable.

### Always-on support with no separate switch

Some supporting capabilities are always available rather than controlled by independent
flags:

- The parser and catalog always understand the constraint syntax in the SQL data
  definition language (DDL). Nothing is stored until an operator declares a constraint,
  and optimizer trust remains separately gated.
- Readers for compressed chunks and FileMgr v3 sidecars remain active so data written by
  an enabled configuration is readable after its creation flag is turned off, provided
  the binary still has the required codec support.
- GPU window, count-distinct, column-layout, and reduction primitives are execution
  capabilities used only by eligible plans. There is no per-function startup flag.
- Ownership, stream-ordering, cache-invalidation, cancellation, and CPU-boundary behavior
  provide correctness guarantees required by the opt-in paths.
- Calcite 1.41 integration and hint propagation are compatibility requirements, not
  performance switches.

To isolate execution behavior, compare the planner and result-pipeline switches
independently. Setting them false does not remove compatibility readers or every GPU
primitive from the binary. A CPU-only server/query run is a separate control.

Unless a section says otherwise, options beginning with `--` are process-wide server
startup options and require a restart to change. `FRAGMENT_SIZE` is a table-layout
property. Constraint DDL and `OPTIMIZE TABLE` are SQL operations with their own locking
and persistence behavior.

### Build and host prerequisites

- GPU execution requires a CUDA-enabled HeavyDB build and a supported NVIDIA driver.
- `nvidia-smi` reports the newest CUDA driver API supported by the installed driver, not
  the installed CUDA toolkit. Verify the build toolkit separately with `nvcc --version`
  and the `CUDA_VERSION` value in `cuda.h`.
- `--cuda-jit-max-parallel-threads` requires a CUDA 13 or newer build when set to anything
  other than `1`. The default `1` retains serial driver JIT compilation; `0` lets the
  driver use all available CPUs.
- Snappy development files are required to build this revision, independently of Parquet
  importer support.
- nvCOMP is optional. Its absence disables native Snappy GPU decompression and the
  GDeflate, Bitcomp, adaptive, compressed-pipeline, and compressed-peer paths that depend
  on the corresponding nvCOMP libraries. Snappy and LZ4 tables remain readable through
  their CPU paths.
- GPUDirect Storage and the `nvidia_fs` kernel module are not required. The implemented
  native fast paths use ordinary files and the Linux page cache.
- NVLink/NVSwitch is optional. Cross-GPU transport falls back according to topology and
  `--peer-copy-mode`.
- Include configured jump buffers and staged transfers in the pinned host-memory budget;
  the [jump-buffer section](#jump-buffers) gives the per-GPU sizing calculation.
- Size the process's open-file limit for the native catalog. Large, highly fragmented
  datasets can exceed the common 1,024-file soft limit, causing `Too many open files`
  during scans or imports.
- A low-latency local filesystem is a useful choice for both the NVIDIA compute cache
  (`CUDA_CACHE_PATH`) and HeavyDB cubin cache. A network-mounted home directory can add
  minutes of serialized filesystem latency to startup and JIT cache access.
- On dedicated benchmark hosts, NVIDIA persistence mode can help make startup
  measurements more repeatable. Timing `nvidia-smi` before starting HeavyDB helps
  distinguish driver initialization time from query compilation time.
- Record the host page size, NUMA policy, CPU affinity and GPU visibility. Keep them
  fixed when comparing transfer and dictionary settings.

## Interpreting performance measurements

Use distinct labels for distinct cache states:

| State | Server process | OS page cache | HeavyDB CPU/GPU buffers | Main costs measured |
|---|---|---|---|---|
| Cold | New | Dropped | Empty | Storage reads, hydration, just-in-time (JIT) compilation, planning, execution |
| Lukewarm | New | Retained | Empty | Restart, metadata, JIT, DRAM-to-GPU hydration, execution |
| Hot | Existing | Retained | Resident where reused | Planning, execution, reduction, result production |

Recording the process and cache state alongside a measurement makes comparisons easier
to interpret. For a lukewarm run, start immediately after a server restart with the OS
page cache retained and HeavyDB's CPU and GPU buffer pools empty. A sequential first
pass through Q1-Q22 progressively warms tables shared by later queries, giving a
suite-level warmup measurement. Restarting before each query instead measures each
query's independent restart cost.

Ordering within the harness also matters. In query-major mode, a harness can run Q1's
warmup and measured repetitions before advancing to Q2. Summing the per-query warmups from
that run does not produce a contiguous post-restart Q1-Q22 interval because Q1's measured
executions warm state used by later queries. Label that value a restarted query-major
first-invocation sum. Use a suite-major pass that submits each of Q1-Q22 once, without
interleaved repetitions, when a contiguous first-suite interval is required.

For a local client, build `heavydb-query-stream` from the source tree with
`cmake --build <build-directory> --target heavydb-query-stream`. Use the same client,
SQL, session settings and result format on both sides of a comparison. The
[stream driver](../SQLFrontend/QueryStreamDriver.cpp) records several timing boundaries:

| Metric | What it measures |
|---|---|
| `server_execution_ms` | Server-reported execution time in whole milliseconds, also called `execution_ms` in benchmark records. Use it to compare engine work across plans. |
| `server_arrow_conversion_ms` | Server time converting the result to Arrow, reported separately for Arrow requests. |
| `client_receive_ms` | Elapsed time from submission through the RPC response and, for local shared memory, attachment to the result. Includes server work and transport. The timer stops before enqueueing the result for file output. |
| `query_interval_ms` | Submission to the next submission, including any intervening delay. When `interval_ends_at_receive` is true, including for the final query, the interval ends at receipt instead. |

Choose `--result-format thrift` for columnar Thrift, `--result-format arrow-wire` for
Arrow IPC over the connection, or `--result-format arrow-shared-memory` for local
clients with access to the server's System V IPC segments. Host IPC and
[GPU shared memory for grouped updates](#device-resident-result-reduction) are
independent. Compare client receipt directly: adding execution and conversion to client
time would count the same work twice.

The output writer can read shared memory and write result files while the next
request runs. If its bounded queue fills, waiting to enqueue a result can delay
the next submission. That delay affects the query interval, after client receipt.
For intervals ending at the next submission, a gap over 500 ms fails the
driver's delay check.

The default `--output-queue-capacity 2` limits the number of pending results. For
workloads with large Thrift results, try `--output-queue-capacity 16` if
`next_submit_gap_ms` indicates that output processing is delaying subsequent
submissions. Monitor peak client memory usage, since queue capacity is measured
in results rather than bytes.

### Running a hot query stream

Use query-major order: one warmup followed immediately by 20 measurements of
the same SQL before advancing to the next query. Use one stream per workload
(22 queries for TPC-H or 13 for SSB). For local tests use Arrow shared memory. Use
`server_execution_ms` as the primary engine metric and report `client_receive_ms`
separately.

Supply the workload's stream manifest and matching reference answers for the
same dataset. Keep the schema, scale factor, generator settings, substituted SQL
and comparison tolerances with the run. Record the source revisions and hashes
of the server, planner JAR and client. Use identical inputs for each configuration.
For TPC-H Q15, the measured SQL defined `revenue` in a `WITH` clause so the
entire query runs in a single read-only request without creating a view.

Check the manifest's `queries` array before starting. The client executes each
entry once, in order. Each entry needs a unique `id`, read-only `sql`, a fresh
`output_file` path and a boolean `interval_ends_at_receive`. For this schedule,
each query occupies 21 consecutive entries, starting with its warmup. Set
`interval_ends_at_receive` to true only on the last measurement of each group.

For a restart with populated caches, run the workload once per binary with its
own HeavyDB cubin and CUDA compute cache directories. Restart that server with
the same directories and the OS page cache retained. Check for `Started in GPU mode.`
in the server log and verify `Number of GPUs allocated` with `\hardware_info` in
`heavysql`. The stream client inherits the server's session mode;
`--result-format` selects how the result is delivered.

From the source root, with the client built in `build/bin`, set `HEAVYDB_USER`,
`HEAVYDB_PASSWORD` and `HEAVYDB_DB` in the environment. Set `WORKLOAD_MANIFEST`
to your TPC-H or SSB JSON file. Use a fresh output directory for each run.
Point each entry's `output_file` at a different file under that directory.
Run this as a Bash script. It uses the default port and creates `run/` relative
to the source root:

```bash
set -eu
: "${HEAVYDB_USER:?}" "${HEAVYDB_PASSWORD:?}" "${HEAVYDB_DB:?}" "${WORKLOAD_MANIFEST:?}"
export HEAVYDB_PASSWORD
test -r "$WORKLOAD_MANIFEST"
mkdir run
build/bin/heavydb-query-stream --server localhost --port 6274 \
  --user "$HEAVYDB_USER" --db "$HEAVYDB_DB" \
  --manifest "$WORKLOAD_MANIFEST" --timing-output run/timings.json \
  --result-format arrow-shared-memory --query-timeout-ms 900000 \
  --output-queue-capacity 2
```

After the client exits, [check the server log for retries](#validating-the-combined-profile)
and use the workload's checker to compare all saved results
against the [reference](#differential-test-procedure), including warmups
(462 results for TPC-H or 273 for SSB).
Accept the run only if all results match, all timing records have `status=ok`
and every `driver_delay_compliant` flag is true. For intervals ending at the
next submission, the driver allows at most 500 ms between receipt and that
submission. Intervals ending at receipt skip this check. Exclude warmups from hot
statistics. For each metric, calculate the arithmetic mean and minimum of each
query's 20 measurements, then sum the means and the minima separately to
reproduce the opening table. Keep the per-query median and spread as well.
Label the sum of the minima explicitly: each minimum can come from a different
repetition. Use suite-major runs and query intervals for elapsed query-set
comparisons. These are engineering measurements.

### Measuring Arrow conversion and delivery

For both Arrow transports, the [converter](../QueryEngine/ArrowResultSetConverter.cpp)
can fetch a whole dictionary or collect only the IDs used in the result. When
measuring the latter (sparse) path, separate these CPU operations:

1. **Collect IDs and build dictionaries.** With `--enable-result-reduction-pipeline=false`,
   the [ID collector](../QueryEngine/ResultSet.cpp) visits one selected column at a time
   and sparse builders run serially. Enabling the pipeline permits a shared scan. With
   more than 10,000 result rows, the converter can also build multiple sparse
   dictionaries concurrently, bounded by the number of columns, the query's
   available CPU threads and the host thread count.
2. **Decode IDs.** `--stringdict-parallelizm=true` allows parallel
   [bulk lookup](../StringDictionary/StringDictionaryProxy.cpp) for calls with at least
   10,000 IDs. The sparse collector passes each column's distinct, non-NULL IDs
   in a separate call. Lookup uses TBB independently of the sparse builder's worker limit.
   `--stringdict-parallel-sort` controls sorted-cache construction separately.
3. **Convert rows.** For non-truncated results above 10,000 physical entries the row
   converter caps workers at the smaller of the CPU thread count and
   `ceil(entries / 16384)`. Eligible dense projections can use direct column conversion.

Hold the pipeline and transport fixed while toggling bulk lookup. Compare
`server_arrow_conversion_ms` and `client_receive_ms` on the same queries, then
repeat the full workload. Check decoded values and NULLs with both highly distinct
and duplicate-heavy strings. On shared services, measure CPU use under concurrent
requests. The same switch affects bulk insertion, so test writes separately before
enabling it on a writable service.

#### Measuring Arrow wire delivery

For a before/after example, see the [Arrow wire benchmark](../Tests/ArrowIpcBenchmark/README.md).
It times `sql_execute_df` through receipt of the wire payload, then validates the
decoded values outside the timer. This measures the whole request, not just the
converter or either scheduling rule in isolation.

### TPC-H configuration

Use the following blocks together as a **strict, read-only test profile** for
SF=1000 native tables on a dedicated multi-GPU host after
[qualification](#recommended-evaluation-sequence). Record the server and planner
builds, SQL types, physical fragments and [storage history](#storage-format-inventory-and-conversion-records).
The two CPU retry switches expose failures; the GPU OOM policy still permits
eligible per-fragment retries on the GPU.

**Planning, execution and reuse.** Validate expected values and types, especially
for large counts and DECIMAL expressions. Test with trust disabled first.

```text
--read-only=true
--bigint-count=true
--allow-cpu-retry=false
--allow-query-step-cpu-retry=false
--enable-gpu-oom-retry-policy=true
--enable-experimental-query-rewrites=true
--enable-bitmap-hashjoin=true
--enable-ranked-bitmap-hashjoin=true
--enable-hash-join-layout-fallback=true
--enable-inner-loop-join-condition=true
--enable-join-key-normalization=true
--enable-parallel-join-column-fetch=true
--enable-extended-fragment-skipping=true
--enable-result-reduction-pipeline=true
--enable-partitioned-baseline-gpu-reduction=false
--enable-keyed-shared-mem-group-by=true
--enable-filtered-count-cache=true
--enable-deferred-lazy-fetch=true
--enable-scalable-decimal-ops=true
--enable-lazy-string-dictionary-hash-recovery=true
--enable-fast-string-op-translation=true
--enable-query-like-cache=true
--stringdict-parallelizm=true
--stringdict-parallel-sort=true
```

- After [validating the declared keys](#constraint-validation-queries) with trust off,
  add `--trust-unenforced-table-constraints=true` to permit key-based rewrites. Keep
  trust off when the declarations cannot be guaranteed. Invalid keys can change answers.
- On builds exposing `--max-dictionary-like-entries`, a dictionary with 273 million
  distinct stored comments exceeds the default limit for Q13. For example, try
  `--max-dictionary-like-entries=300000000` after checking
  [dictionary memory requirements](#dictionary-matching-and-translation).

**Hydration and transport.** The example assumes eligible compressed chunks
and a compatible GPU decoder. Keep both compressed-input switches off until
you verify the stored format and test each path in stage 2. Leave writer settings for the separate
[storage experiment](#stage-3-native-compression-on-a-disposable-or-backed-up-table).

```text
--enable-file-mgr-manifests=true
--enable-file-buffer-metadata-sidecar-only=false

--enable-gpu-input-prefetch=true
--enable-gpu-input-batched-prefetch=true
--gpu-input-prefetch-workers=32
--enable-gpu-input-cpu-buffer-bypass=true
--gpu-input-cpu-buffer-bypass-mode=staged
--gpu-input-cpu-buffer-bypass-staging-buffer-bytes=67108864
--gpu-input-cpu-buffer-bypass-reader-threads=16
--gpu-input-compressed-batch-max-bytes=2147483648
--enable-gpu-input-compressed-pipeline=true
--enable-gpu-input-compressed-peer-exchange=true
--enable-gpu-aggregate-payload-host-mapping=false
--enable-gpu-selected-dense-aggregate-payload-fetch=false

--peer-copy-mode=direct
--enable-numa-local-jump-buffers=true
--jump-buffer-size=1073741824
--jump-buffer-parallel-copy-threads=16
--jump-buffer-slots-per-device=1
--enable-lazy-jump-buffer-allocation=false
--enable-background-jump-buffer-allocation=false
--jump-buffer-min-d2h-transfer-threshold=1099511627776
--peer-copy-staging-buffer-size=268435456
--enable-temporary-resultset-peer-access=false
--enable-temporary-resultset-payload-peer-access=false
```

**Example host budgets.** These values assume seven GPUs, adequate pinned memory
(7 GiB for jump buffers alone), a service-owned local cache directory and CUDA 13+.
For an older CUDA build keep the JIT thread limit at `1`. Adjust the worker counts,
device count and caches to your resources. Check memory headroom before raising
projection and sort watchdog limits; they cover different operations. Keep the
executor resource ratio below `1.0` when other requests need capacity.

```text
--num-gpus=7
--hashtable-cache-total-bytes=34359738368
--max-cacheable-hashtable-size-bytes=17179869184
--gpu-cubin-cache-path=/var/cache/heavydb/cubin
--gpu-cubin-cache-max-size-in-bytes=4294967296
--cuda-jit-max-parallel-threads=0
--parallel-top-max=64000000
--executor-max-available-resource-use-ratio=1.0
--watchdog-max-projected-rows-per-device=512000000
--num-reader-threads=32
--calcite-service-timeout=60000
```

### Benchmark table layouts

Both measured catalogs used unsharded native tables with
`FRAGMENT_SIZE=16000000`. Both runs enabled constraint trust and set
`--max-dictionary-like-entries=300000000`. The server also had the
[Snappy writer settings](#stage-3-native-compression-on-a-disposable-or-backed-up-table)
configured while running read-only. Record the actual storage layout separately:

- TPC-H used `DICT(32)` for text, sidecar-only metadata and an `ADAPTIVE`
  compression rewrite. All 6,375 chunks across 375 `lineitem` fragments used
  Bitcomp-default. Reading these chunks requires nvCOMP Bitcomp support.
- SSB used the Snappy writer during `COPY`. The 375 `lineorder` fragments
  contained both Snappy and uncompressed chunks. The measured run used
  `PAGES` even with the manifest switch enabled. For faster cold opens, compare
  [`SIDECAR_CACHE`](#measuring-the-advisory-metadata-cache-with-snappy) on the same
  data and measure checkpoint cost as well.

The measured inputs used 20 TPC-H generator partitions loaded in lexicographic
filename order and 128 SSB generator partitions. Changing the SSB partition count
can change the rows and reference answers. To tune import parallelism, reuse
the same files and references. Parallel loads can change row placement across
fragments, so measure load time and query performance separately.

For TPC-H the measured catalog declared the following keys. Each foreign
key references the primary key of the named table.

| Table | Primary key | Foreign keys |
|---|---|---|
| `region` | `r_regionkey` | None |
| `nation` | `n_nationkey` | `n_regionkey` to `region` |
| `supplier` | `s_suppkey` | `s_nationkey` to `nation` |
| `customer` | `c_custkey` | `c_nationkey` to `nation` |
| `part` | `p_partkey` | None |
| `partsupp` | `(ps_partkey, ps_suppkey)` | `ps_partkey` to `part`, `ps_suppkey` to `supplier` |
| `orders` | `o_orderkey` | `o_custkey` to `customer` |
| `lineitem` | None declared | None declared |

The region and nation keys used `INT`. Customer, part, supplier and order
keys used `BIGINT`. The `lineitem` quantity, extended price, discount and tax
columns used `DECIMAL(15,2)`. Keep these expressions in decimal arithmetic
when comparing the [reduction paths](#device-resident-result-reduction).

For SSB the `lineorder` primary key was `(lo_orderkey, lo_linenumber)`.
The four foreign keys and their referenced primary keys were:

| `lineorder` column | Dimension key | Type on both sides |
|---|---|---|
| `lo_custkey` | `customer.c_custkey` | `BIGINT NOT NULL ENCODING FIXED(32)` |
| `lo_suppkey` | `supplier.s_suppkey` | `BIGINT NOT NULL ENCODING FIXED(32)` |
| `lo_partkey` | `part.p_partkey` | `BIGINT NOT NULL ENCODING FIXED(32)` |
| `lo_orderdate` | `dates.d_datekey` | `INT NOT NULL` |

SSB used `INT ENCODING FIXED(8)` for `lo_quantity` and `lo_discount` and
`TEXT NOT NULL ENCODING DICT(8)` for `c_region`, `s_nation` and `p_category`.
Check [ranked bitmap eligibility](#ranked-bitmap-joins)
and compare the [placement of dimension filters](#experimental-rule-families).
Validate the actual key ranges before choosing a narrower encoding.
Size sort, projection and dictionary limits for your workload.


## Defaults and the baseline path

Use explicit `=true` and `=false` values in deployment configuration. This avoids
ambiguity across command-line and config-file parsers.

Examples in this guide use command-line form, such as
`--enable-result-reduction-pipeline=true`. In `heavyai.conf`, omit the leading dashes:

```text
enable-result-reduction-pipeline = true
```

The startup INFO log reports the effective values of `enable-result-reduction-pipeline`,
`enable-bitmap-hashjoin`, `enable-ranked-bitmap-hashjoin`, `enable-deferred-lazy-fetch`,
and `enable-gpu-input-cpu-buffer-bypass` on the `Query acceleration:` line. These are
server settings; an enabled setting does not mean a particular query used that path.

With the opt-in boolean feature flags at their defaults:

- Experimental Calcite rewrites are off.
- Unenforced table constraints are not exposed as optimizer proofs.
- Bitmap and ranked bitmap hash joins are off.
- The GPU result-reduction pipeline and partitioned baseline reducer are off.
- Lazy string dictionary hash recovery and its scan/view fast paths are off.
- GPU input prefetch and CPU-buffer bypass are off.
- Compressed input overlap and compressed peer exchange are off.
- New native tables default to `STORAGE_COMPRESSION='NONE'`. A table already opted in
  to compression remains readable with the writer off, but ordinary SQL writes to it fail.
- Advisory manifests and sidecar-only metadata creation are off.
- Persistent cubin caching is off because its path is empty.
- CUDA driver JIT split compilation is off because its thread limit defaults to `1`.
- Temporary ResultSet kernel peer access is off.
- CPU retry and query-step CPU retry remain on.

Two defaults are useful to keep in mind when setting up a comparison:

1. A new binary still reads compressed or sidecar-only data that was previously created.
   Disabling a writer flag cannot make existing upgraded data unreadable.
2. `--peer-copy-mode` defaults to `legacy`, and the existing CUDA jump-buffer mechanism
   defaults to 128 MiB per GPU. These are transport settings, not disabled booleans.

Each example shows the options relevant to that experiment. Other settings in your
configuration file or launch command remain in effect. Saving the complete effective
configuration and checking it against the startup log makes runs easier to reproduce.
For example, disabling the persistent cubin cache means clearing its path setting from
every loaded configuration and launch argument so the path is empty. Setting its size
to zero instead removes the size limit.

## How the switches depend on each other

`--enable-result-reduction-pipeline=true` is a parent switch for the ResultSet execution
family. It permits eligible intermediate results to remain on GPUs, enables asynchronous
result reduction, and changes how later GPU or CPU consumers receive those results.
Some supporting CPU reduction and materialization paths also use this switch.

The other switches retain their separately configured values. Partitioned reduction and
direct temporary ResultSet peer reads need the pipeline plus their own switches; planner
rewrites, bitmap joins, input prefetch, storage compression, and dictionary recovery are
independent choices. Where an example repeats the pipeline flag, it includes that
prerequisite for the particular experiment.

The following table distinguishes required combinations from independent choices. An
enabled feature still needs an eligible query, data layout, build, and device.

| Feature | Required combination or relationship |
|---|---|
| Experimental planner rewrites | Independent of the result pipeline. Enable `--enable-experimental-query-rewrites` to select the new rule sequence and optimizer metadata. |
| Trust in declared keys | For the Calcite proofs described here, both rewrites and `--trust-unenforced-table-constraints` must be true. The data must satisfy the declared constraints. The trust flag does not declare or enforce keys. |
| Exact and ranked bitmap joins | Each has its own switch. Neither requires the other switch or the result pipeline. Rewrites may produce additional eligible joins; ranked bitmap selection is GPU-only. |
| GPU shared memory for grouped updates | Requires `--enable-shared-mem-group-by`. Explicit keys additionally need `--enable-keyed-shared-mem-group-by`. Check non-count aggregate eligibility and the per-block memory budget. |
| String lookup, sort and reuse | Parallel ID lookup and sorted-cache construction have independent switches. Within-query LIKE reuse is separate from [self-translation reuse](#dictionary-matching-and-translation). |
| Partitioned baseline reduction | Requires the result pipeline and `--enable-partitioned-baseline-gpu-reduction`, eligible rowwise baseline-hash results on multiple GPUs, and sufficient input size. |
| Direct temporary ResultSet reads | Use the result pipeline plus the relevant peer-read switch. Join-column and segmented-payload switches are separate; neither enables the other. GPU capability and allocation checks still apply. |
| Deferred lazy fetch | Independently controlled by `--enable-deferred-lazy-fetch`. It defers eligible fixed-width lazy table-column loads; it does not enable the result pipeline or input prefetch. |
| GPU input prefetch | Independent of the result pipeline. Batched prefetch additionally requires `--enable-gpu-input-prefetch=true`; scalar GPU prefetch uses the worker-count limit. GPU prefetch takes precedence over CPU prefetch. |
| Native CPU-buffer bypass | Independent of prefetch and the result pipeline. Requires its own switch, a positive staging-buffer setting, native storage, and an eligible CPU-cache miss. |
| Compressed input overlap and peer exchange | Require the native bypass path, eligible compressed batches, and matching nvCOMP support. The scan/join configuration below enables GPU prefetch and batched prefetch to supply those batches. The two compressed-input switches are independent of each other. |
| Host mapping and selected-dense payload fetch | Independent of the result pipeline and input-prefetch switches. Both target narrow aggregate shapes. Host mapping takes precedence when both are true; test them separately. |
| Native compression and metadata sidecars | Compressed writes require the writer switch and an explicit table codec. GDeflate also requires `STORAGE_METADATA='SIDECAR_ONLY'`, the sidecar writer switch and zero rollback epochs. Neither server switch selects a table. |
| Advisory manifests | Use `STORAGE_METADATA='SIDECAR_CACHE'` with the manifest switch. Required manifests for existing sidecar-only data remain readable with both switches off. |
| Lazy dictionary recovery and parallel dictionary sorting | Independent of the result pipeline and of each other. Each controls a different dictionary operation. |
| Jump buffers, peer-copy transport, cubin cache, split JIT | Independently configured. Background jump-buffer allocation requires lazy allocation and nonzero jump-buffer size. Cubin caching requires a nonempty path; split JIT does not require the cubin cache. |

CPU retry settings control recovery from eligible GPU query or query-step failures.
The query-level and query-step settings are independent. Setting both false makes those
failures visible while CPU planning, decompression, host materialization, and other CPU
work within a successful query remain available. In this guide, "strict GPU" means a
query requested in GPU mode with these two retry paths disabled.

## Recommended evaluation sequence

Use the stages to qualify features individually. For a dedicated benchmark on an
existing database, the [TPC-H configuration](#tpc-h-configuration) gives the combined
settings. The stages include alternative settings for comparison. Start each test
from the last validated configuration, change one setting or required combination,
restart, and save the effective configuration alongside the results. Restore the
prior settings after testing an alternative.

Stages 0-2 cover the baseline, execution and data movement. Stage 3 is optional
for existing tables. Run stage 4 before enabling constraint trust. Stage 5 covers
separate experiments. For the final benchmark, follow the
[combined validation steps](#validating-the-combined-profile).

### Stage 0: upgrade with feature selection disabled

Before upgrading, take a consistent snapshot of the catalog and table data together.
Start with the [baseline defaults](#defaults-and-the-baseline-path), both CPU
retry paths enabled and constraint trust disabled. Use `--read-only=true` for
measurements on an existing catalog. Run imports, write tests and table conversions
on a separate writable instance or copy.

For a benchmark comparison, inspect each table with `SHOW CREATE TABLE`
(for example, `SHOW CREATE TABLE lineitem;`). Compare types, encodings,
nullability, declared keys, fragment sizes and sharding with the
[benchmark layouts](#benchmark-table-layouts). Record any differences.
If a matching layout requires a reload, use a separate writable copy.

Before comparing plans, choose and record these [host settings](#host-and-capacity-settings):

- Fix the GPU set (`--num-gpus` and device visibility), `--num-reader-threads`
  and `--executor-max-available-resource-use-ratio` for each comparison.
- Keep `--calcite-service-timeout` fixed across runs. This controls planner
  communication separately from the stream client's query timeout.
- Size `--hashtable-cache-total-bytes` and `--max-cacheable-hashtable-size-bytes`
  for the available memory. Check `--parallel-top-max`,
  `--watchdog-max-projected-rows-per-device` and `--max-dictionary-like-entries`
  against the workload. Test a higher limit separately and record it on both sides.
- Set `--bigint-count=true` for the TPC-H profile and keep it fixed for typed
  comparisons. Record the expected types and scales of DECIMAL results.

Run CPU, one-GPU and multi-GPU smoke tests, including cancellation and any
rendering or geospatial workflows used by the deployment. Save complete typed
results for comparison. If a query exceeds a baseline limit, record the failure
and obtain the expected rows from a trusted reference before testing acceleration.

For timing comparisons, repeat the baseline with both CPU retry switches off.
Use the same manifest, cache state, capacity limits, device count and result
transport as the accelerated run. Compare only successful, validated queries.
Report a failed baseline separately; it has no comparable execution time.

### Stage 1: non-persistent query acceleration

Start with:

```text
--enable-experimental-query-rewrites=true
--enable-ranked-bitmap-hashjoin=true
--enable-bitmap-hashjoin=false
--enable-result-reduction-pipeline=true
--enable-partitioned-baseline-gpu-reduction=false
--trust-unenforced-table-constraints=false
--allow-cpu-retry=true
--allow-query-step-cpu-retry=true
```

These settings leave stored table payloads unchanged. To roll back the query
experiments, restart with the saved stage 0 settings.

Keep `--trust-unenforced-table-constraints=false` initially. The planner can still use
nullability and structural proofs, and many accelerated query shapes remain available.

This first stage keeps both CPU retry paths available while you compare query results.
It leaves exact bitmap membership disabled so that layout can be evaluated separately.
Large semi-joins can exceed the entry limit of a conventional GPU hash table.
Exact bitmap membership can avoid that layout when the key domain fits. Compare
the following settings on the same data before disabling CPU recovery:

```text
--enable-bitmap-hashjoin=true
--enable-ranked-bitmap-hashjoin=true
--allow-cpu-retry=true
--allow-query-step-cpu-retry=true
```

#### Additional query settings

Test the following switches individually, starting with their default `false`
setting and then enabling each one. Retain validated settings for the combined run.

| Switch | Check |
|---|---|
| `--enable-join-key-normalization` | Reverse equality operands and check composite keys, casts and NULLs. |
| `--enable-hash-join-layout-fallback` | Compare plan selection when the preferred hash layout fails. Check explicit size limits. |
| `--enable-inner-loop-join-condition` | Use an admitted INNER loop join. Compare matching rows and multiplicities. |
| `--enable-parallel-join-column-fetch` | Compare fetch time for multiple physical GPU build columns. |
| `--enable-extended-fragment-skipping` | Check predicates at DECIMAL fragment boundaries and on intermediate results. |
| `--enable-filtered-count-cache` | Repeat a filtered projection with a stored dictionary equality or literal `IN` list. Vary the list and check invalidation after writes on a writable copy. |
| `--enable-scalable-decimal-ops` | Check supported products and aggregates against an exact reference, including output type, scale and NULLs. |
| `--enable-keyed-shared-mem-group-by` | Verify `--enable-shared-mem-group-by=true` and, for non-counts, `--enable-shared-mem-grouped-non-count-agg=true`. Compare groups that fit the per-block budget with larger groups. |
| `--enable-query-like-cache` | Repeat a dictionary pattern within a query. Check the [dictionary scan limit](#dictionary-matching-and-translation) separately. |
| `--enable-fast-string-op-translation` | Check transformed strings and NULLs. With the result pipeline enabled, also compare first and repeated queries under the [self-translation cache budget](#dictionary-matching-and-translation). |
| `--stringdict-parallelizm` | Hold the result format fixed and compare [Arrow conversion and client receipt](#measuring-arrow-conversion-and-delivery). |
| `--enable-gpu-oom-retry-policy` | Compare eligible GPU retries under the same memory budget. Record per-fragment retry warnings and check the final rows. |

After checking recovery, run the [strict GPU comparison](#strict-and-fallback-validation-configurations)
with both CPU retries disabled. Keep constraint trust off until stage 4.

With trust off, TPC-H Q13 can exceed a hash-table entry limit independently
of the dictionary LIKE limit. Record resource failures and rerun the remaining
queries in a fresh manifest. Before stage 4, compare only complete, retry-free
runs of the same validated subset and label them as such.

### Stage 2: restart and hydration acceleration

After the stage 1 results match the reference, evaluate the following groups separately.
They do not require trusted constraints or a storage-format conversion.

#### Native input hydration

```text
--enable-gpu-input-cpu-prefetch=false
--enable-gpu-input-prefetch=true
--enable-gpu-input-batched-prefetch=true
--gpu-input-prefetch-workers=32
--enable-gpu-input-cpu-buffer-bypass=true
--gpu-input-cpu-buffer-bypass-mode=staged
--gpu-input-cpu-buffer-bypass-staging-buffer-bytes=67108864
--gpu-input-cpu-buffer-bypass-reader-threads=16
--enable-gpu-input-compressed-pipeline=false
--enable-gpu-input-compressed-peer-exchange=false
```

The `staged` bypass provides an initial comparison point for `mmap`, whose performance
depends more directly on page-cache and filesystem behavior. Once the staged results
match the reference, compare `mmap` and also try batched prefetch with its flag false. The worker
count controls scalar GPU prefetch, not the batched path or CPU prefetch. Bypass can also
be evaluated with both GPU-prefetch flags false: ordinary foreground GPU fetches can use
it on eligible cache misses.

For a separate CPU-prefetch experiment, set `--enable-gpu-input-cpu-prefetch=true` and
both GPU-prefetch flags false. CPU prefetch populates the CPU pool, so it can remove the
CPU-cache misses needed to exercise bypass. Keep it false when measuring bypass.

Evaluate deferred loading independently with:

```text
--enable-deferred-lazy-fetch=true
```

#### Optional compressed input transport

This experiment uses existing, supported compressed native chunks. Check the
[load and conversion records](#storage-format-inventory-and-conversion-records)
and confirm GPU decode activity on the target workload. If the format is
unknown or the data is uncompressed, leave both switches off. To test with a
known format, prepare a separate copy in stage 3 and return here. With the
native input configuration above and matching nvCOMP GPU decode support,
first test overlap:

```text
--gpu-input-compressed-batch-max-bytes=2147483648
--enable-gpu-input-compressed-pipeline=true
--enable-gpu-input-compressed-peer-exchange=false
```

Then test compressed peer exchange separately:

```text
--enable-gpu-input-compressed-pipeline=false
--enable-gpu-input-compressed-peer-exchange=true
```

Overlap needs more than one compatible sub-batch. Peer exchange needs concurrent
consumers of the same compressed chunk on peer-accessible GPUs. Comparing each option
individually helps identify its contribution before combining them. The batch size
controls compressed-payload grouping; decode output and scratch use additional memory.

#### Host and peer transfers

Keep compressed peer exchange off while comparing `--peer-copy-mode=legacy` with
`--peer-copy-mode=direct` on the same GPU pairs. Hold `--peer-copy-staging-buffer-size`
fixed and [verify the transfer route](#cross-gpu-copy-mode) with a trace. Leave
both temporary ResultSet peer-read switches off.

Test `--enable-numa-local-jump-buffers=true` separately. Budget pinned memory
as `--jump-buffer-size` times `--jump-buffer-slots-per-device` times the GPU count.
Keep `--enable-lazy-jump-buffer-allocation=false` and
`--enable-background-jump-buffer-allocation=false` for eager allocation. Vary
`--jump-buffer-parallel-copy-threads` and `--jump-buffer-min-d2h-transfer-threshold`
independently. The [TPC-H example](#tpc-h-configuration) sets the latter to 1 TiB,
so ordinary transfers below that size bypass jump buffers in the device-to-host direction.

#### Metadata and dictionary work

These three switches are independent; compare each with its false setting before using
them together:

```text
--enable-file-mgr-manifests=true
--stringdict-parallel-sort=true
--enable-lazy-string-dictionary-hash-recovery=true
```

Measure advisory manifests on a table using `STORAGE_METADATA='SIDECAR_CACHE'`.
For a table using `PAGES`, follow the [advisory cache experiment](#measuring-the-advisory-metadata-cache-with-snappy)
on a writable copy. Keep `--enable-file-buffer-metadata-sidecar-only=false`.

To test lazy dictionary recovery, reopen persisted dictionaries and compare the
first access with a repeat. Recheck fast string translation after enabling lazy
recovery. Test parallel sorted-cache construction separately from bulk ID lookup.

#### Persistent compilation and optional split JIT

Use a local directory writable by the service identity:

```text
--gpu-cubin-cache-path=/var/cache/heavydb/cubin
--gpu-cubin-cache-max-size-in-bytes=4294967296
--cuda-jit-max-parallel-threads=1
```

The directory and 4 GiB capacity are examples, not required values. See
[cache path preparation](#path-and-service-accounts). Run a query, restart, and repeat it
to test persistent reuse. A repeat within one process can be satisfied by the in-memory
cache. For comparisons across binaries, use separate cache directories. For each
executable, run the same queries to populate its cache before measuring a restart.
Record empty-cache compilation separately from [validated reuse](#invalidation-and-lifetime).

Set `CUDA_CACHE_PATH` to a local service-owned directory in the process environment; it
controls NVIDIA's PTX compute cache and is separate from HeavyDB's cubin cache.
Independently, on a CUDA 13 or newer build, test a bounded split-JIT setting such as:

```text
--cuda-jit-max-parallel-threads=2
```

`1` disables split compilation; `0` allows all available CPUs. A value other than `1`
is rejected at startup by older CUDA builds and by CPU-only builds. Test split JIT on
compilation misses: a persistent cubin hit can bypass the compiler whose cost is being
measured. It does not require persistent cubin caching to be enabled.

### Stage 3: native compression on a disposable or backed-up table

Skip this stage when the existing tables already use the desired codec. For a
storage experiment, start a writable test server with the writer available.
These flags alone do not compress a table:

```text
--enable-native-storage-compression=true
--native-storage-compression-codec=snappy
--native-storage-compression-frame-size=65536
```

For a fresh benchmark, create two **persistent, unsharded native tables** and load
identical data into both. Use the workload's real schema and identical fragment sizes;
here is a minimal pair:

```sql
CREATE TABLE bench_plain (id BIGINT, amount BIGINT);
CREATE TABLE bench_snappy (id BIGINT, amount BIGINT) WITH (STORAGE_COMPRESSION='SNAPPY');
```

For an existing test table with uncompressed payloads and `PAGES` metadata,
take a snapshot and record row counts, representative query results, disk
usage, and cold and warm query times. Select Snappy for new chunks and
rewrite existing payloads:

```sql
ALTER TABLE test_table SET (STORAGE_COMPRESSION='SNAPPY');
OPTIMIZE TABLE test_table WITH (STORAGE_COMPRESSION='CURRENT');
```

Reopen the table and repeat the baseline checks. Use warm query times to
check for regressions. Snappy writes and CPU reads use the Snappy library.
With either `PAGES` or `SIDECAR_CACHE`, eligible reads through the native
GPU bypass path can transfer compressed data and decode it with nvCOMP.

#### Measuring the advisory metadata cache with Snappy

Use a single-instance server with `--enable-file-mgr-manifests=true`. With
the table still using Snappy and `PAGES`, measure the time to reopen it and
the cost of a checkpoint. Then enable the cache for the same table:

```sql
ALTER TABLE test_table SET (STORAGE_METADATA='SIDECAR_CACHE');
OPTIMIZE TABLE test_table WITH (STORAGE_METADATA='CURRENT');
```

`SIDECAR_CACHE` retains physical metadata pages and leaves the rollback
retention setting unchanged. Reopen the table, repeat the measurements, and
verify the query results. To stop using the cache while retaining Snappy:

```sql
ALTER TABLE test_table SET (STORAGE_METADATA='PAGES');
```

To restore the original uncompressed payloads as well, keep the compression
writer enabled until the rewrite completes:

```sql
ALTER TABLE test_table SET (STORAGE_COMPRESSION='NONE');
OPTIMIZE TABLE test_table WITH (STORAGE_COMPRESSION='CURRENT');
```

Reopen and verify the original row counts and query results. For tables
using GDeflate, see [GDeflate conversion and recovery](#gdeflate-conversion-and-recovery).

### Stage 4: trusted key metadata, only after data validation

Use the measured catalog's schema as the key inventory. Record its primary,
unique and foreign key declarations with the run. If the workload requires
additional [declarations](#declarative-constraints), make them during writable
setup on the benchmark catalog before starting read-only tests. Adding a primary
key to an existing table requires its columns to be declared `NOT NULL`.

Validate the declared constraints with `--trust-unenforced-table-constraints=false`,
using the [validation queries](#constraint-validation-queries). Repeat validation
after loads or changes to the keys or references. Then enable:

```text
--enable-experimental-query-rewrites=true
--trust-unenforced-table-constraints=true
```

Both are needed for the Calcite metadata proofs described here. The result pipeline,
storage compression, and sidecar-only metadata are not prerequisites. Enable trust only
after every declared key and reference has been checked against the real data and a
process exists to keep future writes valid. If production data cannot be checked in
place, leave trust false. A synthetic copy can test the optimizer, but cannot prove that
production data satisfies an unenforced constraint.

With trust enabled, check every query against the same references, including any
that exceeded resource limits in stage 1. Inspect changed plans before timing.

### Validating the combined profile

1. Start from the [TPC-H configuration](#tpc-h-configuration), using the host
   budgets and storage layout you validated. Include the applicable conditional
   options for constraint trust and dictionary limits. Record trust on or off
   for each run. Restore GPU prefetch and
   batched prefetch after any CPU-prefetch test. Use both compressed-input
   switches together only after testing them separately on eligible data.
2. Keep partitioned reduction, temporary peer reads, host mapping and selected-dense
   fetch off. Request GPU execution with both CPU retries disabled. Record GPU
   retries separately: search the server log for `Multifrag query ran out of memory`
   and correlate the warnings with measured queries. Check the saved server
   arguments and configuration file for both retry settings. Investigate
   `retrying on CPU` or `Retrying current query step` before accepting a strict run.
   Report the number of GPU retries. If any occur, keep the full run as a
   recovery measurement and repeat the entire run for a retry-free comparison.
   Both runs in the opening table logged zero such retries.
3. Verify the [cache state and timing boundaries](#interpreting-performance-measurements).
   Run the full query set, validate every result and keep per-query timings.
   Repeat the deployment tests with CPU recovery enabled before rollout.

### Stage 5: advanced experimental options

Each experiment below can be compared with a configuration whose results already match
the reference. Keeping the other experiment switches false and restarting between runs
helps isolate its effect. Repeated parent settings, such as the result pipeline, show
the prerequisites for that experiment; Stage 4 constraint trust is optional. Checking
which path the workload selects helps explain both improvements and unchanged timings;
[observing feature selection](#observing-feature-selection) suggests ways to do that.

For the query-execution experiments, set the experiment's flag back to false and restart
to return to the prior path. Sidecar-only metadata requires the storage conversion
described below to restore physical metadata pages.

#### Sidecar-only metadata settings

Start the server with:

```text
--enable-file-mgr-manifests=true
--enable-file-buffer-metadata-sidecar-only=true
```

Use a disposable or backed-up, unsharded native table. Zero disables rollback
retention for the table; it does not select a metadata format:

```sql
ALTER TABLE test_table SET MAX_ROLLBACK_EPOCHS = 0;
ALTER TABLE test_table SET (STORAGE_METADATA='SIDECAR_ONLY');
OPTIMIZE TABLE test_table WITH (STORAGE_METADATA='CURRENT');
```

The switch permits a table to opt in; it does not select other tables. Compression and
the advisory-manifest flag are not prerequisites for this conversion.

Eligible chunks must have physical data pages. The conversion upgrades the table to
FileMgr v3. Restart and verify the table after conversion. Setting the creation flag back
to false leaves existing sidecar-only chunks readable but does not restore physical
metadata pages; follow [the conversion procedure](#converting-a-sidecar-only-table-back)
before opening the table with an older binary.

#### Direct temporary ResultSet peer-read settings

For eligible temporary join columns:

```text
--enable-result-reduction-pipeline=true
--enable-temporary-resultset-peer-access=true
--enable-temporary-resultset-payload-peer-access=false
```

In a separate run, evaluate segmented payload reads while keeping join-key hash-table
builds on the copy path:

```text
--enable-result-reduction-pipeline=true
--enable-temporary-resultset-peer-access=false
--enable-temporary-resultset-payload-peer-access=true
```

Use multiple GPUs and retained intermediate results consumed on another GPU. The
startup peer-access matrix reports copy capability only. This revision does not run an
automatic remote-kernel validation probe or log a direct-read policy matrix. Verify
selection and correctness on the actual topology as described under
[direct-read eligibility](#direct-temporary-resultset-peer-reads). GPU pairs rejected by
the capability or allocation checks continue to use copies.
`--peer-copy-mode=direct` alone does not enable either experiment.

#### Host-mapped aggregate payload settings

```text
--enable-gpu-aggregate-payload-host-mapping=true
--enable-gpu-selected-dense-aggregate-payload-fetch=false
```

Use selective, single-table, non-grouped aggregates with eligible fixed-width payload
columns. This option does not require the result pipeline or input prefetch. Compare
repeated results and execution times with host mapping disabled.

#### Selected-dense aggregate payload fetch settings

```text
--enable-gpu-aggregate-payload-host-mapping=false
--enable-gpu-selected-dense-aggregate-payload-fetch=true
```

Keep host mapping false because it takes precedence when both flags are true. Use
selective, single-table, non-grouped aggregates with supported simple predicates and
fixed-width payload columns. This option also does not require the result pipeline or
input prefetch. See
[payload-fetch eligibility and tradeoffs](#advanced-experimental-payload-fetch-modes)
for both modes.

#### Partitioned baseline reduction settings

```text
--enable-result-reduction-pipeline=true
--enable-partitioned-baseline-gpu-reduction=true
```

Compare with the same pipeline configuration and
`--enable-partitioned-baseline-gpu-reduction=false`. The partitioned path requires
multiple eligible rowwise baseline-hash ResultSets on at least two GPUs and an input
hash-table storage size meeting the implementation's 256 MiB threshold. Small inputs,
columnar results, and one-GPU runs do not exercise it. Validate repeated results,
CPU-boundary materialization, cancellation, and memory pressure as described in the
[differential test procedure](#differential-test-procedure). Leave this option off
in the initial multi-GPU comparison.

#### Fragment-size settings

Set `FRAGMENT_SIZE` when creating each comparison table, for example with a
`WITH (FRAGMENT_SIZE=16000000)` clause, and load the same data into each layout. This is a
separate physical-design experiment; restarting the server or running `OPTIMIZE TABLE`
does not change an existing table's fragment size. Choose candidate sizes using the
[fragment-size tuning procedure](#fragment-size-tuning-with-gpu-retained-intermediates).

## Planner and constraint behavior

### Declarative constraints

HeavyDB accepts table-level constraint syntax, including:

```sql
CREATE TABLE parent (
  id BIGINT NOT NULL,
  code INTEGER NOT NULL,
  CONSTRAINT parent_pk PRIMARY KEY (id),
  CONSTRAINT parent_code_uq UNIQUE (code)
);

CREATE TABLE child (
  id BIGINT NOT NULL,
  parent_id BIGINT,
  CONSTRAINT child_parent_fk
    FOREIGN KEY (parent_id) REFERENCES parent (id)
);

ALTER TABLE child DROP CONSTRAINT child_parent_fk;

ALTER TABLE child ADD CONSTRAINT child_parent_fk
  FOREIGN KEY (parent_id) REFERENCES parent (id);
```

HeavyDB validates the referenced tables, columns, types, and presence of a declared
referenced unique key at DDL time. It also blocks schema operations that would leave
recorded dependencies dangling.

A referenced parent cannot be renamed, even when trust and experimental rewrites are
off. A reload swap such as `RENAME TABLE parent TO parent_old, incoming TO parent`
is rejected: reusing the name is not the same as preserving the referenced table.

Persistent foreign keys work across servers sharing a catalog. In multi-instance mode,
a temporary table cannot reference a persistent parent: another server could drop the
parent without seeing the temporary child.

On CREATE TABLE, PRIMARY KEY implies NOT NULL for its columns. ALTER TABLE ADD PRIMARY
KEY requires those columns to be NOT NULL already; it does not silently change the
nullability of populated storage. Existing nullable declarations are not migrated.

Constraints are stored with `enforced=false`: uniqueness and foreign-key membership
are not checked on writes. With trust disabled, Calcite leaves these declarations
out of cardinality and join-elimination proofs. With trust enabled, it assumes they
hold, and an invalid declaration can produce a wrong query result. The checks below
help establish whether a declaration is suitable for optimizer use.

Calcite only exposes a primary or unique key as a key statistic when all participating
columns are also `NOT NULL`.

After writes, one planner refreshes the dirty row estimates in a batch. Other
planners may use the previous estimates. A concurrent DDL invalidation waits for
that batch and can hold the catalog write lock while it waits. Unlike a row-count
estimate, a committed schema change must be acknowledged before planning resumes.

### Constraint validation queries

Adapt these templates for every declared key. A valid result is no rows.

Run them with `--trust-unenforced-table-constraints=false` so the optimizer evaluates
the data without assuming the declaration being checked. The same setting is useful
when revalidating data after an external load or restore.

```sql
-- Nulls in a key intended to be non-null.
SELECT key_col
FROM parent
WHERE key_col IS NULL
LIMIT 1;

-- Duplicate scalar key.
SELECT key_col, COUNT(*) AS copies
FROM parent
GROUP BY key_col
HAVING COUNT(*) > 1
LIMIT 1;

-- Duplicate composite key.
SELECT key_a, key_b, COUNT(*) AS copies
FROM parent
GROUP BY key_a, key_b
HAVING COUNT(*) > 1
LIMIT 1;

-- Orphan scalar foreign key. A null child key is exempt under MATCH SIMPLE semantics.
SELECT c.parent_id
FROM child c
LEFT JOIN parent p ON p.id = c.parent_id
WHERE c.parent_id IS NOT NULL AND p.id IS NULL
LIMIT 1;
```

For a composite foreign key using ordinary `MATCH SIMPLE` semantics, any null child-key
component exempts that row from requiring a parent. Check for orphans only when every
child-key component is non-null, and compare every component in the join:

```sql
SELECT c.parent_a, c.parent_b
FROM child c
LEFT JOIN parent p
  ON p.key_a = c.parent_a AND p.key_b = c.parent_b
WHERE c.parent_a IS NOT NULL
  AND c.parent_b IS NOT NULL
  AND p.key_a IS NULL
LIMIT 1;
```

If a duplicate check exceeds memory, split it into disjoint ranges covering
the entire first key column on one snapshot. For example, filter `lineorder`
by `lo_orderkey` range and group by both `lo_orderkey` and `lo_linenumber`
in each range. This keeps every copy of a key together. Check nulls separately.

Re-run these checks after bulk loads and before enabling trust on a restored database.

### Experimental rule families

`--enable-experimental-query-rewrites=true` activates a coordinated rule sequence. The
main externally relevant transformations are:

| Rule family | Transformation | Expected performance effect |
|---|---|---|
| Join normalization | Splits filters, normalizes connected joins, and decomposes supported outer `MultiJoin` forms | Gives later rules a provable and executable join graph |
| Dimension filters | Moves eligible string lists, ranges and selected equalities onto dimension scans in an inner-join star with trusted keys | Can reduce the build input and repeated comparisons on fact rows |
| Semi/anti joins | Converts safe `NOT IN`, marker-left-join, and existence shapes to semi or anti joins | Avoids materializing unused right-hand-side payloads |
| Redundant keysets | Removes a semi join only when a complete trusted FK proof makes it redundant | Eliminates unnecessary scans and hash builds |
| Join-tree keyset reduction | Builds and applies small keysets before larger joins | Reduces rows entering expensive joins and shuffles |
| Aggregate/join reduction | Pre-aggregates facts and preserves only keys and required aggregate state | Reduces intermediate cardinality and payload width |
| Key-preserving aggregates | Moves or removes aggregates only when grouping-key preservation is proven | Avoids repeated aggregation across joins |
| Filtered large-table joins | Moves selective filters and eligible build-side reduction earlier | Reads or carries less data through later operators |
| Count and distinct | Rewrites supported count-distribution and single-count-distinct shapes into grouped reductions | Makes common distinct/count plans GPU executable |
| Different-value statistics | Replaces repeated existence scans with paired min/max/count statistics where null semantics are proven | Collapses multiple scans and anti joins into one grouped fact pass |
| Payload deferral | Carries keys through selective work and joins wider payload columns later | Reduces temporary ResultSet size and transfer volume |
| Extrema and Top-N | Converts supported scalar min/max join shapes to window or Top-N forms | Avoids a large self-join or repeated scalar subquery work |
| Outer-join strength | Converts an outer join to a stronger join only when null rejection or aggregate behavior proves equivalence | Enables further reduction and join reordering |

Every rule has shape, type, nullability, and expression guards. Unsupported shapes remain
on the pre-existing plan. Comparing complete results with the reference checks that a
selected transformation preserves the query's values and row multiplicities.

For a star join, compare `EXPLAIN CALCITE` with rewrites off and on. Look for
a filter directly over a dimension scan. With mixed predicates, the planner
can also move string equalities to multiple additional dimensions. Equality-only
queries keep their stored inputs in this rule. Check the cost of materializing
large dimensions when a filter passes most of the rows.

On builds with stored dictionary list support, `--enable-filtered-count-cache`
can reuse a projection's preflight count for a repeated literal `IN` list.
The key includes the ordered list of stored IDs. Varying literals or their
order can create distinct entries. Monitor host memory on workloads with
many different lists: the per-key limit does not bound total cache memory.

With the result pipeline enabled, eligible GPU join projections can use a cached
count to size a trial run. The executor validates the merged row count before
sorting or applying the user limit and repeats the preflight count on mismatch.

## Hash-join options

`--enable-hash-join-layout-fallback` is off by default. A sparse key range can
still use a keyed table instead of a perfect table. Enabling this option allows
additional failures to try another layout or a permitted loop join. It does not
override an explicit hash size limit, a loop restriction, or a disabled CPU
retry. A GPU hash build that runs out of memory does not retry the perfect
table as a keyed table on that device; with this option and CPU retry enabled,
it can instead request execution on CPU.

### Exact bitmap membership

`--enable-bitmap-hashjoin=true` enables compact exact membership tables for eligible
semi and anti joins. These tables answer whether a key exists; they do not carry a
general join payload.

This can reduce memory and probe cost for bounded integer-like key domains. Sparse or
large domains that fail eligibility checks fall back to another hash-table layout.
Exact bitmap membership can be selected for CPU or GPU execution. Its switch is
independent of ranked bitmap joins, experimental rewrites, and the result pipeline.

### Ranked bitmap joins

`--enable-ranked-bitmap-hashjoin=true` enables a bitmap plus rank index for eligible GPU
inner joins. The rank maps a present key to a compact payload position. The implementation
also supports filtered build sides and payload-free unique probes where the plan proves
they are valid.

With `--enable-join-key-normalization=true`, eligible GPU joins can decode
a stored `BIGINT NOT NULL ENCODING FIXED(32)` probe against a materialized
uncompressed non-null `BIGINT` key. For two stored keys in that fixed encoding,
builds with dictionary prefiltering can apply a non-null dictionary equality
while constructing the bitmap. This also requires experimental rewrites,
trusted uniqueness of the build key or key plus filtered column, an existing
dictionary ID and sufficient hash-table cache budget.

In a CUDA build with both ranked joins and key normalization enabled at
startup, Calcite can prefer the stored input for such equalities. Confirm
the selected join layout at execution time. Device choice, explicit hash
size limits and the cost comparison can still prevent bitmap selection.

Without the ranked switch, the executor tries equality keys in their incoming order.
Enabling it ranks candidates by build-key range and row count, including on CPU;
only eligible GPU builds can use a ranked bitmap.

Ranked bitmap selection is restricted to real GPU query builds with a usable build-side
expression graph; CPU cache tests and synthetic perfect/baseline hash-table paths retain
their existing implementations.
Hints that force a baseline or one-to-many hash layout also prevent ranked selection.
Enabling either bitmap switch permits an eligible layout; it does not force every join
to use that layout.

Selection depends on domain range, entry width, slab size, and available allocation. On
ineligible shapes, HeavyDB uses
perfect or baseline hashing, retries a query step on CPU, retries the query on CPU, or
reports an error according to the retry configuration.

Experimental rewrites can produce sparse intermediate keysets for which ranked bitmap
joins are the preferred compact GPU layout. HeavyDB logs a startup warning when rewrites
are enabled, ranked bitmap is disabled, and both CPU retry paths are also disabled.

## Device-resident result reduction

`--enable-result-reduction-pipeline=true` enables a group of execution changes rather
than one algorithm:

- Eligible intermediate ResultSets retain device-resident storage.
- Downstream GPU operators can reuse device columns without an unconditional
  device-to-host (D2H) and host-to-device (H2D) round trip.
- Multi-fragment and multi-GPU aggregate results can be reduced asynchronously.
- For eligible multi-key perfect-hash groups followed by a full host sort,
  the last GPU merge can copy just occupied rows to the host. Compare sparse
  groups with a dense domain. A sort with a limit or offset takes a different path.
- Eligible non-grouped integral and decimal `SUM` aggregates use an exact, null-aware
  shared-memory reduction instead of emitting one host-reduced partial per GPU thread.
  Floating-point sums and `SUM_IF` retain their established paths.
- Count-distinct, perfect-hash, baseline-hash, keyless aggregate, window, sort, and
  materialization boundaries have explicit GPU/CPU handoff paths.
- CPU consumers still receive materialized host-visible results at the boundary where
  they require them.
- Unsupported or unsafe shapes use the established materialization and reduction path.

For eligible perfect-hash GROUP BY, threads in a block update shared accumulators
on the GPU before merging into device global memory. With
`--enable-shared-mem-group-by=true`, keyless groups are candidates. For explicit
keys add `--enable-keyed-shared-mem-group-by=true`. Both layouts must fit the
per-block byte budget and pass the aggregate checks. Check
`--enable-shared-mem-grouped-non-count-agg` for non-count aggregates. Keyed sharing
and the result pipeline are separate choices.

For supported native DECIMAL products, `--enable-scalable-decimal-ops=true` selects
wide exact arithmetic. Test the original DECIMAL expressions, including NULLs and
cancellation, and compare result types. Product `AVG` returns DOUBLE after division.
Check two distinct optimizations on builds that support wide partials:

- For eligible scalar queries with only wide product `SUM` or `AVG` outputs, the
  result pipeline can reduce lane partials on each GPU. Each participating launch
  then returns five words per target (exact subtotal plus presence or count) for the
  host merge. Check both single-table scans and supported two-table inner joins.
- For grouped results, test keyed shared memory separately. Each block needs space
  for the keys and all aggregate states. Compare low-cardinality groups against a
  case that exceeds the per-block budget.

This family includes eligible CPU result-reduction and materialization paths. The flag
does not mean that every result remains on a GPU, nor does it activate the separately
controlled partitioned reducer or temporary ResultSet peer reads. Input prefetch,
deferred lazy fetch, host-mapped payloads, and selected-dense payload fetch have their
own independent gates; see [switch dependencies](#how-the-switches-depend-on-each-other).

On one GPU, a single already-compatible ResultSet can be elided at the boundary. Multiple
fragment ResultSets still require a logical cross-fragment reduction even though no
cross-device copy is involved.

For an eligible GPU group-by over a temporary relation with a finite, structurally proven
unique-key bound, HeavyDB normally uses that bound directly. If the complete bound exceeds
the maximum GPU slab, the reduction pipeline can first try the largest slab-safe group
table with reserved headroom. A capacity miss raises the ordinary cardinality-retry signal
and falls through to the existing HyperLogLog (HLL) estimate and retry path. The
speculative attempt is therefore a performance choice, not a correctness assumption; it
does not run for CPU execution, validation-only execution, or explain-only execution.

The pipeline can increase peak GPU memory because intermediates live longer on device.
Keep CPU retry enabled during rollout and monitor GPU out-of-memory (OOM) and fallback
logs.

`--enable-partitioned-baseline-gpu-reduction=true` is a narrower optional path for
multi-ResultSet baseline-hash reductions within the enabled result pipeline. Selection
requires compatible rowwise results from at least two source GPUs, supported reduction
slots, and the 256 MiB input-entry threshold. Precisely, total input entry count must be
at least `floor(268435456 / row_size_bytes)`. Keyless, columnar, and variable-length output
layouts are excluded.
Each source ResultSet must expose one device rowwise fragment with a matching reduction
layout. The size threshold is fixed in this implementation and measures input-entry
storage rather than final output size.

The reducer partitions work across devices and streams. Compare it with the
ordinary reducer on eligible multi-GPU input. Use one-GPU runs and small fixtures
as fallback controls.

## Fragment-size tuning with GPU-retained intermediates

`FRAGMENT_SIZE` sets the maximum number of rows in a table fragment. A fragment is a
horizontal group of rows whose column chunks are scheduled and processed together. It is
a table-layout property, not a server startup option:

```sql
CREATE TABLE fact_table (
  fact_key BIGINT NOT NULL,
  measure DOUBLE
) WITH (FRAGMENT_SIZE=16000000);
```

Changing this value for an existing dataset requires creating and loading a table with
the desired layout; `OPTIMIZE TABLE` does not repartition a table into a different
fragment size.

Fragment-size tradeoffs differ between host-reduced and GPU-retained execution:

| Layout choice | Potential benefit | Potential cost |
|---|---|---|
| Larger fragments | Fewer partial ResultSets, transfers, kernel launches, and per-fragment scheduling operations | Larger per-fragment intermediates, longer-lived compacted GPU buffers, greater load imbalance, and higher OOM risk when a fragment is skewed |
| Smaller fragments | Smaller individual allocations and more opportunities to distribute rows, memory pressure, and downstream processing across GPUs | More partial ResultSets, metadata activity, scheduling, kernel launches, and reduction or exchange fan-in |

On the conventional path, partial ResultSets commonly cross from device to host for CPU
reduction. Larger fragments can perform well there because they reduce the number of
device-to-host transfers and CPU partials. With the result-reduction pipeline enabled,
eligible partials and compacted payloads remain on the GPU until downstream consumers
finish with them. Fragment size therefore also controls peak device memory, cross-GPU
work distribution, and the shape of later exchanges and reductions.

Choose fragment sizes based on row width, filter selectivity, group cardinality,
data ordering, sharding, GPU count and memory, and the number of simultaneous
downstream intermediates.

Evaluate fragment size as a physical-design parameter:

1. Create representative table copies at several candidate sizes while keeping row
   ordering, sharding, schema, data, queries, and server flags constant.
2. Compare repeated hot measurements and at least one lukewarm restart measurement.
   Smaller fragments can improve GPU balance while increasing metadata and hydration
   overhead.
3. Record peak memory and utilization per GPU, CPU retry and OOM counts, query variance,
   and the number and size of partial ResultSets. These measurements help weigh a lower
   average against changes in tail latency, retries, and memory pressure.
4. Test the largest and most skew-sensitive aggregate and join plans, not only scan-heavy
   queries. Validate result equivalence at every candidate size.
5. Check that the largest tables have enough fragments to distribute work across
   the selected GPUs. Inspect actual assignments and skew before settling on a size.

## GPU input hydration

### CPU prefetch

`--enable-gpu-input-cpu-prefetch=true` fetches eligible input chunks into the CPU buffer
pool before foreground GPU materialization. It is active only when GPU prefetch is off.
It can hide serialized FileMgr reads but populates HeavyDB's CPU buffer pool. Its worker
count is capped by the engine's CPU-thread count and 32; it does not use
`--gpu-input-prefetch-workers`. A prefetched CPU-resident chunk no longer qualifies for
the CPU-cache-miss bypass described below.

### GPU prefetch

`--enable-gpu-input-prefetch=true` prepares known fixed-width input chunks toward the
target GPU. Its scalar path starts bounded background fetches; batched mode submits
grouped requests. Chunk owners remain pinned through execution. Varlen and unsupported
inputs use the established foreground path.

`--gpu-input-prefetch-workers` bounds scalar prefetch workers per query fetch task. More
workers can increase concurrency, while nested reader fanout can increase contention
because HeavyDB already fetches across devices and columns. Comparing a few worker
counts can help find a useful balance for the host.

### Batched prefetch

`--enable-gpu-input-batched-prefetch=true` is meaningful only with GPU prefetch. It groups
eligible requests to reduce FileMgr, mmap, H2D, and decompression setup overhead.

The fast batch path requires compatible inputs, such as a common compressed codec or a
supported uncompressed mmap batch. A request containing several codecs is split into
compatible groups. CPU-resident, partial, foreign-storage, and other ineligible requests
fall back to scalar fetches without discarding every eligible group. Batched fetch does
not create one scalar prefetch worker per chunk, so the scalar worker limit is not a
general batch-concurrency limit.

### Compressed transfer and decode

These paths require eligible compressed native chunks, CPU-buffer bypass, and matching
nvCOMP decode support. The GPU-prefetch plus batched-prefetch configuration in stage 2
supplies scan/join batches. Other consumers, including eligible deferred lazy fetches,
can also issue batched buffer requests. Setting the compression writer flag does not
compress old chunks or itself activate a GPU input path.

`--gpu-input-compressed-batch-max-bytes` is a target for grouping compressed payload
bytes into nvCOMP batches. The 2 GiB default is not a hard GPU-memory cap: grouping splits
at chunk boundaries, and one chunk can exceed the target. Decompressed output, metadata,
and decode scratch require additional memory. A value of `0` removes the grouping limit.
Allocation failures retry smaller groups or fall back to scalar fetch and CPU decode.

`--enable-gpu-input-compressed-pipeline=true` halves a positive grouping target greater
than one byte for each of two lanes, so HeavyDB can overlap one H2D compressed-payload
transfer with decode of the preceding batch. Actual overlap requires more than one
batch. Small requests and unlimited targets can produce a single batch, so checking
the batch count helps explain when overlap is available. This switch is independent
of the result-reduction pipeline.

`--enable-gpu-input-compressed-peer-exchange=true` lets concurrent GPU consumers share
one compressed storage read. HeavyDB copies the compressed representation directly to an
eligible peer GPU and decodes into that GPU's ordinary input buffer. Unsupported codecs,
topologies, or allocations use the normal per-device fetch path.
It does not require compressed-pipeline overlap, and its direct peer copy does not
consult `--peer-copy-mode`. Test exchange separately from overlap and include concurrent
consumers of the same stored chunk on different GPUs.

#### Bitcomp integrity and first use

Separate table-open metadata time from reading, verifying, transferring and
decoding payloads. A metadata cache can reduce table-open work while the same
compressed frames still need verification. Inspect the stored chunks, including
the codecs selected by adaptive compression.

HeavyDB verifies checksummed Bitcomp frames before decode. Builds
with the pinned Bitcomp path and nvCOMP batched CRC32 support
(`HAVE_NVCOMP_BATCHED_CRC32`) can perform that check on the destination GPU,
including for frames received from a peer. The host-verified path remains available
without the batched CRC32 API. Keep CPU reads as a control. The checksum path needs no
table rewrite or separate runtime option. It verifies existing checksums without
adding them to older data. Check `HAVE_NVCOMP_BATCHED_CRC32` in the build's
`CMakeCache.txt` and inspect actual
transfer and verification activity before attributing a first-use difference to
device CRC32. Treat a checksum mismatch as a data integrity error.

### CPU-buffer bypass

`--enable-gpu-input-cpu-buffer-bypass=true` applies to eligible native FileMgr GPU fetches
when the chunk is absent from the CPU buffer pool and the staging-byte setting is
positive. It avoids installing that chunk in HeavyDB's CPU buffer pool. It does not
require either prefetch switch or the result-reduction pipeline.

- `staged` tries pinned staging through the jump-buffer producer path, then falls back
  to an ordinary host staging buffer before H2D transfer.
- `mmap` maps page-cache-backed native files and copies their page payloads toward the
  GPU without first installing a permanent HeavyDB CPU-buffer copy.

This is not GPUDirect Storage. The operating-system page cache remains part of the path.
Foreign tables, unsupported buffers, and ineligible requests retain their established
fetch behavior. Known allocation/eligibility failures use the supported fallback paths;
unhandled runtime errors still propagate.

`--gpu-input-cpu-buffer-bypass-staging-buffer-bytes=0` disables the bypass even if its
boolean flag is true. A positive value caps the ordinary scalar host staging buffer;
it does not cap all pinned memory, jump-buffer slots, decompression scratch, or batch
output. The reader-thread setting controls native read fanout within a fetch and is
separate from both scalar prefetch workers and general FileMgr reader threads.

`--enable-deferred-lazy-fetch=true` postpones fixed-width lazy table-column hydration
until a ResultSet consumer asks for the column. It reduces unnecessary input and payload
work when planner transformations carry keys through selective stages before wider
columns are needed. Unsupported shapes use ordinary lazy fetch.

### Advanced experimental payload-fetch modes

`--enable-gpu-aggregate-payload-host-mapping` and
`--enable-gpu-selected-dense-aggregate-payload-fetch` target selective, single-table,
fixed-width aggregate payloads. They are deliberately narrow experiments.

- Host mapping leaves selected payload columns in mapped host memory for GPU reads.
- Selected-dense fetch builds compact payload vectors for qualifying rows.
- Grouped, join, and distinct aggregate shapes do not use them. Host mapping marks only
  eligible fixed-width payload columns; selected-dense mode rejects unsupported payload
  column types and predicates.
- Setting host mapping true disables selected-dense selection, even if a particular
  query later fails host-mapping eligibility. Enable exactly one for a comparison.

Both modes are independent of the result-reduction pipeline and GPU input prefetch.
Selection depends on the predicates, aggregate targets, and input-column types.
The optimization needs a payload column that is not also needed to evaluate the filter.
Selected-dense mode additionally requires supported simple column/constant predicates
without residual general predicates.

Start with both options off. Compare CPU selection and compaction costs against
the bytes saved relative to a contiguous column transfer.

## Lazy string dictionary recovery and scan fast paths

Persistent dictionary payloads and offsets are memory-mapped with either setting.
`--enable-lazy-string-dictionary-hash-recovery=true` defers rebuilding a recovered
dictionary's string-to-ID hash until an operation actually needs the hash. The mapped
payload and offsets retain the persistent dictionary contents. Requests that cannot use
a bounded scan trigger the ordinary hash-recovery path before continuing.

While the flag is enabled, related dictionary operations can stay on storage-backed
`string_view` values:

- Bulk lookups of at most 1,024 strings can scan an unrecovered dictionary instead of
  forcing a complete hash rebuild.
- With `--enable-fast-string-op-translation=true`, eligible self-dictionary translation
  builds candidates without first recovering the hash. A one-operation `SUBSTRING` can
  return a view into the locked source payload; other operations use the copied-string
  evaluator. A candidate can skip the persisted-payload scan if no source string has
  its length: equal strings must have equal lengths.
- A case-sensitive LIKE pattern containing only literals and `%` uses an allocation-free
  matcher. Escapes, `_`, bracket patterns, ILIKE, and simple substring matching use the
  canonical matchers over the same storage-backed view.

The optimized paths hold the dictionary read lock while views reference mapped payload.
Candidate limits, transient-ID limits, generation bounds, and canonical fallbacks remain
enforced. With the flag false, recovery and scan evaluation use the pre-existing eager
hash and copied-string paths.

`--stringdict-parallel-sort=true` is a separate choice: eligible sorted-cache construction
uses a parallel CPU sort instead of the serial sort. It neither enables nor requires lazy
hash recovery, GPU execution, or the result-reduction pipeline. Compare first-use cache
construction as well as queries that reuse an existing sorted cache.

Growth is separate from recovery. When an append outgrows the payload or offsets file,
HeavyDB normally unmaps the old region and maps the larger file. On Linux,
`--enable-stringdict-mremap-growth=true` uses `mremap` instead. It does not change
the dictionary file format or how existing dictionaries are opened.

### Dictionary matching and translation

For TPC-H Q13, `o_comment NOT LIKE '%special%requests%'` can use the negation of
an ID membership test over the dictionary entries that **match** the pattern.
The scan limit counts all distinct stored entries in the relevant dictionary,
even when very few match. On builds exposing `--max-dictionary-like-entries`,
the positive limit is inclusive. Its default of 200 million entries preserves
the existing scan limit. Check the dictionary cardinality before raising
it. Budget for scanning, host match lists and per-device membership data. A bitmap
spanning 273 million IDs takes about 34 MB per copy, independent of match density.
Other membership and device allocation limits still apply.

`--enable-query-like-cache=true` reuses eligible LIKE and ILIKE match lists
within a query result owner. It does not raise the scan limit. For repeated
deterministic string transforms such as phone prefixes, builds exposing
`--self-translation-cache-bytes` can retain one eligible self translation across
queries when both fast string-op translation and the result pipeline are enabled.
The process-wide entry can be displaced by another transform. The byte budget
applies to retained host memory outside the buffer pool. Account
separately for live query maps and GPU buffers. Compare the first query, a repeat
and a query after dictionary growth.

## Native storage compression

### Scope

Compression applies to HeavyDB native FileMgr chunk payloads. It does not turn Parquet
foreign-table scans into a direct Parquet-to-GPU path, and it does not use Parquet's
compression metadata.

Compression is a table policy. The server writer switch grants permission to opt in;
it never enables compression for every table. In this release the policy is supported
only for persistent, unsharded native tables. New tables without an explicit choice
start at `NONE`. Enabling the switch on restart does not change any existing policy.

| Table policy | Writer enabled | Writer disabled |
|---|---|---|
| `NONE` | Ordinary writes use plain storage for new chunks. | Ordinary writes still work. |
| Non-`NONE` codec | New chunks use the table policy; a chunk can still be stored plain if compression does not save space or the frame metadata cannot fit. | Ordinary SQL writes are rejected, not silently converted to plain writes. |

Reads use each stored chunk's metadata, not the current policy or writer switch.
Changing a table to `NONE` changes metadata only, even with the writer disabled:
new plain chunks can coexist with existing compressed chunks. To convert existing
chunks, run the explicit rewrite below. Even a rewrite to plain storage requires
the writer switch.

### Codec choice

The default **table policy** is `NONE`. As a convenience, an explicit
`STORAGE_COMPRESSION='TRUE'` in CREATE or ALTER resolves
`--native-storage-compression-codec` (default `snappy`) at DDL time. This requires
the writer enabled and a supported, non-`NONE` configured codec. Only the resolved
policy is stored in the catalog: changing the server codec does not retarget the table.
Frame size (default 64 KiB) and GDeflate level remain server tuning, not table
properties. Readers use the encoding and framing recorded for each chunk.

- **Snappy** is the conservative GPU hydration codec. When HeavyDB is built with nvCOMP
  and the fetch is eligible, compressed bytes can be transferred and decoded into final
  GPU input buffers. CUDA OOM in this optional path falls back to a smaller, scalar, or
  CPU decode path.
- **LZ4** saves disk space and disk-read bytes, but this implementation disables raw-LZ4 nvCOMP
  decode because the stored raw framing is not treated as a proven-compatible nvCOMP
  bitstream. LZ4 therefore uses CPU decompression and transfers the decompressed input
  to the GPU; it does not provide compressed H2D transport here.
- **GDeflate** uses nvCOMP's CPU codec for writes and supports GPU hydration. It requires
  nvCOMP CPU codec support, the sidecar-only creation switch enabled, and a table with
  `STORAGE_METADATA='SIDECAR_ONLY'` and `MAX_ROLLBACK_EPOCHS=0`. Compression levels range from 0 through 12; the default level
  `1` favors load throughput.
- **Bitcomp-sparse** and **Bitcomp-default** use type-aware nvCOMP Bitcomp storage when
  that API is available in the CUDA build. `bitcomp` is an alias for `bitcomp-sparse`.
  Unlike GDeflate, these codecs do not inherently require sidecar-only metadata or zero
  rollback epochs.
- **adaptive** (or `auto`) compresses each FileBuffer with both Snappy and
  Bitcomp-default and keeps the smaller representation. It requires Bitcomp support and
  trades additional load-time CPU work for per-buffer codec selection.
- **none** disables compression for new chunks.

Codec names and the `bitcomp`/`auto` aliases are case-insensitive. GDeflate writing to a
table that is not eligible for sidecar-only metadata raises an error. Adaptive chunks
record the concrete codec selected, which determines the reader support they need.

Snappy is a required build dependency for this revision. nvCOMP is optional. A build
without nvCOMP retains CPU Snappy/LZ4 readability but rejects unavailable GDeflate,
Bitcomp, or adaptive writer configurations.

Start with 64 KiB frames. The writer can increase the effective frame size for
a very large chunk when the per-frame size table would not fit in the metadata
page. Compare compressed bytes, verification cost and decode time together.

Frame size is a positive uncompressed byte count, subject to codec limits: at most 16 MiB
for Snappy and Bitcomp, 64 KiB for GDeflate, and the linked LZ4 library's maximum input
size for LZ4. Adaptive must satisfy both Snappy and Bitcomp limits. If metadata cannot fit
even after increasing the effective frame size within its codec limit, the writer can
retain an uncompressed payload. The GDeflate level setting affects only GDeflate writes;
it is not a general compression-quality setting for the other codecs.

### GDeflate conversion and recovery

GDeflate requires sidecar-only metadata for each compressed chunk. Convert
existing chunks' metadata before compressing their payloads. A v3 table can
still contain older chunks with paged metadata.

Use a populated, disposable, unsharded native table on a single-instance
server with the nvCOMP CPU codec. This example starts with `PAGES`,
compression `NONE`, and `MAX_ROLLBACK_EPOCHS=3`. Verify a backup, save the
output of `SHOW CREATE TABLE test_table;`, and record the original retention
setting. Reducing retention to zero can permanently discard rollback history.

Record the row count, the result of a representative query, table reopen time,
disk usage, and query time. Use the same workload and cache conditions for
each measurement. Start the server with these settings:

```text
--enable-native-storage-compression=true
--native-storage-compression-codec=gdeflate
--native-storage-compression-frame-size=65536
--native-storage-compression-gdeflate-level=1
--enable-file-buffer-metadata-sidecar-only=true
```

#### Convert the metadata

```sql
ALTER TABLE test_table SET MAX_ROLLBACK_EPOCHS = 0;
ALTER TABLE test_table SET (STORAGE_METADATA='SIDECAR_ONLY');
OPTIMIZE TABLE test_table WITH (STORAGE_METADATA='CURRENT');
```

Reopen and repeat the baseline checks. Use these results as the uncompressed
baseline for GDeflate: the next stage keeps both metadata layout and
retention fixed.

#### Compress the payloads

```sql
ALTER TABLE test_table SET (STORAGE_COMPRESSION='GDEFLATE');
OPTIMIZE TABLE test_table WITH (STORAGE_COMPRESSION='CURRENT');
```

Reopen and repeat the same checks. In both stages, `ALTER TABLE` sets the
policy for new chunks; `OPTIMIZE` with `CURRENT` applies that table setting
to existing chunks.

#### Restore the original layout

Keep both writers enabled. Rewrite the payloads to `NONE` before restoring
metadata pages. After both rewrites succeed, restore the original retention
setting (3 in this example):

```sql
ALTER TABLE test_table SET (STORAGE_COMPRESSION='NONE');
OPTIMIZE TABLE test_table WITH (STORAGE_COMPRESSION='CURRENT');
ALTER TABLE test_table SET (STORAGE_METADATA='PAGES');
OPTIMIZE TABLE test_table WITH (STORAGE_METADATA='CURRENT');
ALTER TABLE test_table SET MAX_ROLLBACK_EPOCHS = 3;
```

On the test server, disable the writer switches, restart, and verify the
original query results. A compatible server can read either layout with the
writers disabled. Before switching to an older binary, follow the
[downgrade checks](#converting-a-sidecar-only-table-back).

### Write and update cost

Compression of opted-in native writes runs on the CPU. Updating or appending to an
already-compressed FileBuffer reconstructs the full logical payload and recompresses
it. This suits load-once, read-mostly analytical tables, but can amplify work for
frequently updated data.

### Rewriting an existing table

Set the policy first, then use `CURRENT` to rewrite existing payloads to **that table's
policy**, not the server's configured codec. Enable `--enable-native-storage-compression`
for every physical compression rewrite, including `NONE` and `CURRENT`. Temporary,
foreign and sharded tables are not supported. There is no atomic multi-shard checkpoint
for this operation. Run vacuum and storage compression as separate commands.

```sql
-- Opt in an existing table; the ALTER does not rewrite its data.
ALTER TABLE t SET (STORAGE_COMPRESSION='SNAPPY');
OPTIMIZE TABLE t WITH (STORAGE_COMPRESSION='CURRENT');

-- To convert back later, keep the writer enabled for the rewrite.
ALTER TABLE t SET (STORAGE_COMPRESSION='NONE');
OPTIMIZE TABLE t WITH (STORAGE_COMPRESSION='CURRENT');
```

The older named-codec and `NONE` rewrite spellings are accepted only when they
match the table's policy. For example, `OPTIMIZE TABLE t WITH (STORAGE_COMPRESSION='NONE')`
cannot override a `SNAPPY` policy. Use ALTER to change that policy. In OPTIMIZE,
`REWRITE` means `CURRENT`; `TRUE` requires an already non-`NONE` policy and uses
that policy, not the server codec. `FALSE` requests no payload rewrite. Plain
`OPTIMIZE TABLE t;` does not request a compression rewrite either.

The operation requires table delete privilege. It takes table write locks, invalidates
the table's query caches, and checkpoints the rewritten table once. Decoded CPU/GPU
chunks retain their logical values; their memory pools are not flushed. Plan for
temporary extra disk capacity and a maintenance window.

### On-disk compatibility

Compressed chunks carry native-storage compression metadata version 2. An older binary
whose latest encoder metadata version is 1 rejects such a chunk rather than interpreting
compressed bytes as ordinary data. This is intentional fail-fast forward-compatibility
behavior.

This encoder metadata version is separate from the table's FileMgr version. A FileMgr
v2 table can contain compressed chunks that an older binary cannot read. Downgrade
planning therefore includes both the table's metadata format and its chunk codecs;
the [conversion inventory](#storage-format-inventory-and-conversion-records) helps track both.

- New binary reading old uncompressed table: supported.
- New binary reading compressed table with writer flag off: supported.
- Binary without the optional GDeflate or Bitcomp implementation reading a chunk stored
  with that codec: not supported. Adaptive chunks store the selected concrete codec.
- Old binary reading a table containing a compressed chunk: not supported.
- On eligible tables, use the new binary with the writer enabled: set the table
  policy to `NONE`, rewrite with `CURRENT`, checkpoint and validate before downgrade.
  See [Emergency rollback](#emergency-rollback) for legacy compressed shards.

Take a storage snapshot before either direction of conversion.

## FileMgr manifests and sidecar-only metadata

Native metadata and payload compression are separate table policies:

| `STORAGE_METADATA` | Physical chunk metadata pages | Effect at reopen |
|---|---|---|
| `PAGES` (default) | Yes | Use the pages, not an advisory copy. |
| `SIDECAR_CACHE` | Yes | Use the validated cache with the manifest switch on; otherwise use the pages. Rollback retention is unchanged. |
| `SIDECAR_ONLY` | Not for converted, data-bearing chunks | Read their required sidecar, even with both switches off. Zero rollback retention is required. |

```sql
CREATE TABLE readings (id BIGINT, value INT)
WITH (STORAGE_METADATA='SIDECAR_CACHE');
```

Opt in on a persistent, unsharded native table in single-instance mode.
`ALTER TABLE` changes the policy for new chunks, not the layout of existing
chunks. `OPTIMIZE TABLE t WITH (STORAGE_METADATA='CURRENT')` applies it to
existing chunks. It is a metadata operation, not a payload codec rewrite.
Setting a v3 table to `PAGES` does **not** immediately remove its dependency on
the durable sidecar.

When upgrading an existing catalog, tables default to `PAGES` for future chunks,
except tables already configured for GDeflate: those retain `SIDECAR_ONLY`.
No data files are rewritten by the catalog migration. Old optional caches on
ordinary tables will not be used unless you opt back in. An existing v3 table
still opens using its required metadata; the persisted layout, not the catalog
default, determines how existing chunks are read.

### Advisory manifests

`--enable-file-mgr-manifests=true` permits checksummed lookaside files containing page
headers and current FileBuffer metadata. On reopen, HeavyDB validates file identities,
sizes, epochs, format versions, and checksums before using them.

For an ordinary FileMgr version 2 table, a missing, stale, or invalid advisory manifest
falls back to scanning physical headers and metadata pages. This makes advisory
manifests useful for reducing restart and table-open latency, while leaving the ordinary
table data and metadata available for recovery.

The tradeoff is extra checkpoint I/O, not a second copy of the rows. HeavyDB writes
ordinary metadata pages and serializes the current metadata for the table's chunks
into a manifest. Measure checkpoint cost on frequently updated tables.

For the sidecar-only tables described below, the metadata manifest holds the required
metadata copy. With the manifest switch enabled, a converted table opted in to
`SIDECAR_ONLY` can also use the optional page-header index. With it disabled,
HeavyDB scans the page headers but still reads the required chunk metadata.
Retain the required manifest until the table has been converted back to physical
metadata pages using the [conversion procedure](#converting-a-sidecar-only-table-back).

### Sidecar-only metadata

`--enable-file-buffer-metadata-sidecar-only=true` permits eligible chunks to remove their
physical metadata page and retain current metadata only in the durable sidecar manifest
when their table policy is `SIDECAR_ONLY`. The switch does not by itself cause a table
upgrade. This is independent of the compression writer and advisory-manifest switch.
Eligibility requires:

- a native table FileMgr with a table identity,
- `MAX_ROLLBACK_EPOCHS=0`, and
- at least one physical data page.

Rollback-enabled and zero-data-page chunks keep physical metadata pages. The
sidecar holds only current metadata: crash recovery of the latest checkpoint is not
the same as retaining older epochs for rollback.

When any chunk becomes sidecar-only, the table's FileMgr format changes from version 2
to version 3. HeavyDB writes a pending checksummed manifest, syncs data and epoch state,
and then publishes the manifest. Reopen can recover a valid pending manifest. Missing,
corrupt, mismatched, or incomplete required metadata causes table open to fail so that
the required metadata can be recovered before use.

Once a table is version 3:

- the new binary loads its required manifest even if both manifest creation flags are
  false,
- disabling the sidecar creation flag does not recreate physical pages by itself, and
- an older binary fails with the table-storage forward-compatibility error.

Because this option changes where required metadata lives, it is useful to evaluate the
conversion and recovery procedure separately. The initial profile keeps it disabled.

### Converting a sidecar-only table back

For an unsharded table with compressed payloads, first remove compression while
running the compatible new binary with the writer enabled:

```sql
ALTER TABLE t SET (STORAGE_COMPRESSION='NONE');
OPTIMIZE TABLE t WITH (STORAGE_COMPRESSION='CURRENT');
```

For GDeflate, the ALTER to `NONE` stops new chunks from using GDeflate; it does not
convert existing chunks. HeavyDB rejects an increase from zero to positive
`MAX_ROLLBACK_EPOCHS` while any GDeflate chunk remains, even if the catalog policy
already says `NONE`. Keep retention at zero and the writer enabled until the
`CURRENT` payload rewrite above finishes. Restore physical metadata before
requesting rollback history:

```sql
ALTER TABLE t SET (STORAGE_METADATA='PAGES');
OPTIMIZE TABLE t WITH (STORAGE_METADATA='CURRENT');
ALTER TABLE t SET MAX_ROLLBACK_EPOCHS = 1;
```

Use the table's original retention setting in place of 1. An uncompressed
table does not need a payload rewrite before restoring pages.
The conversion checks that each chunk's metadata fits in a physical metadata page.
If a compressed chunk's frame index is too large, rewrite its payload to `NONE`
before attempting to restore physical metadata. On v3, logical vacuum does not
pack physical data files: packing could invalidate the required manifest. After a
successful return to v2, ordinary physical compaction is available again.
Once no sidecar-only chunk remains, HeavyDB writes FileMgr version 2. Retention is
optional after the rewrite and cannot bring back previously discarded history.
For legacy sharded tables, the unsharded maintenance command is not a downgrade
procedure: use a verified backup or export with the compatible binary and reimport.

Do not use a native `DUMP TABLE` of a v3 table as a portable interchange format.
Required manifest records identify the source database, table and columns; native
restore does not remap those records to new IDs. Use a logical `COPY (SELECT ...)
TO` export and import it into a newly created table instead, or convert the source
back to ordinary pages before making a native dump. A storage snapshot for recovery
at the original IDs is a different operation.

Restart the new binary once to verify the converted table, and retain a snapshot until
the old binary has opened and queried it successfully. Disabling new compression and
sidecar creation prevents subsequent checkpoints from reintroducing those formats;
it does not replace either conversion step.

### Storage-format inventory and conversion records

This revision does not expose a SQL command that inventories the codec and metadata mode
of every physical chunk. A logical table can contain both compressed and uncompressed
chunks, and a sharded table has multiple physical FileMgr roots. Neither the current
server flags nor the catalog policy prove the physical format of an existing chunk.

A useful conversion record includes:

- every logical table selected for conversion,
- all physical shards covered by that table,
- the table policy used at load time, subsequent ALTERs and completed payload rewrites,
- whether sidecar-only conversion was enabled at checkpoint, and
- the snapshot or backup that precedes each transition.

FileMgr version 3 is the on-disk fence for required sidecar metadata. If storage-level
inspection is part of an operational procedure, inspect every physical table/shard root
and read `filemgr_version` without modifying it. Pair that inspection with opening and
querying the logical table to verify the data across its physical shards.

When the compression inventory is uncertain before a downgrade, set each candidate
unsharded native table to `NONE` and rewrite it with `CURRENT` under the new binary
with the writer enabled. Treat shards with unknown compression as incompatible until
independently verified. When
sidecar-only inventory is uncertain, follow the documented metadata conversion
procedure for every candidate table. Reopen and validate all physical shards through the
logical table before starting the old binary.

## GPU transfer paths

### Jump buffers

Jump buffers are pinned host staging buffers used for sufficiently large H2D and D2H
copies. CUDA defaults are:

- `--jump-buffer-size=134217728` (128 MiB per slot per GPU)
- `--jump-buffer-parallel-copy-threads=4`
- `--jump-buffer-slots-per-device=1`
- `--jump-buffer-min-h2d-transfer-threshold=33554432` (32 MiB)
- `--jump-buffer-min-d2h-transfer-threshold=67108864` (64 MiB)
- `--enable-lazy-jump-buffer-allocation=false`
- `--enable-background-jump-buffer-allocation=false`
- `--enable-numa-local-jump-buffers=false`: opt in to preferring the GPU-local
  host NUMA node for pinned allocations where the topology and OS support it.

Pinned memory consumption is approximately:

```text
jump-buffer-size * slots-per-device * GPU count
```

before allocator overhead. For example, 1 GiB with one slot on seven GPUs
reserves roughly 7 GiB of pinned host memory. On a shared host, include that
reservation alongside the memory needed by HeavyDB and other services.

`--jump-buffer-size=0` disables jump buffers; `1` is invalid, and a nonzero size must be at
least two bytes. Thread and slot counts must each be at least one. The directional
thresholds determine which ordinary H2D/D2H copies attempt jump-buffer use. A threshold
of zero admits all positive copy sizes; it does not disable that direction.

Lazy allocation moves allocation cost to first use. Background allocation only has an
effect with lazy allocation enabled and nonzero buffer size; it warms slots after
startup. Eager allocation adds startup and shutdown work and can fail startup if pinned
allocation fails. A failed optional lazy allocation falls back to ordinary transfers.

### Cross-GPU copy mode

`--peer-copy-mode` selects transport in the general cross-device copy helper:

- `legacy` (default): without a stream, use `cuMemcpyPeer` and its CUDA ordering
  rules. With a supplied stream, wait for the copy on that stream to finish.
  The server does not select a staging route based on topology in this mode.
- `direct`: use CUDA peer copies when peer access is available; otherwise use host staging.
- `staged`: copy in chunks through a per-GPU-pair device staging allocation when peer
  access is available; unavailable access or staging allocation OOM uses host fallback.
- `host`: use a host-staged D2H/H2D path for copies through this helper.

`--peer-copy-staging-buffer-size` sets the device staging chunk size in `staged` mode and
the host staging chunk size when the host path is used. Zero disables device staging and
uses 64 MiB host chunks; it does not disable a `direct` peer copy when that mode is selected.
Direct peer copy is normally the first choice on NVLink/NVSwitch systems, but topology
and measured bandwidth should decide. Verify the physical route with a GPU trace:
a peer-copy API request can still appear as paired D2H and H2D transfers.

Two independently controlled paths operate outside this copy helper: direct temporary
ResultSet kernel reads and compressed input peer exchange, which uses a direct peer
copy. For a comparison that sends these documented ResultSet copy paths
through host staging, also disable the independent peer-read and compressed-exchange
options:

```text
--peer-copy-mode=host
--enable-temporary-resultset-peer-access=false
--enable-temporary-resultset-payload-peer-access=false
--enable-gpu-input-compressed-peer-exchange=false
```

### Direct temporary ResultSet peer reads

The two temporary ResultSet flags allow a generated kernel to dereference another GPU's
temporary allocation. This is a stronger requirement than CUDA's ability to perform a
peer copy.

- `--enable-temporary-resultset-peer-access` covers eligible temporary join columns.
- `--enable-temporary-resultset-payload-peer-access` covers eligible segmented payload
  columns while leaving join-key hash-table builds on the copy path.

Use the result-reduction pipeline to retain eligible device ResultSets for these paths.
The two peer-read switches are independent. Neither enables the other or changes
`--peer-copy-mode`.

Direct access requires all of the following before HeavyDB exposes a remote pointer:

- CUDA reports peer-to-peer (P2P) access support,
- CUDA reports native peer atomics, used as a stronger capability gate than peer-copy
  support alone,
- the source is a tracked CUDA virtual memory management (VMM) allocation,
- read access can be granted for the consuming device, and
- producer readiness is ordered before the consumer stream reads it.

The implementation caches CUDA capability decisions for ordered device pairs and checks
allocation access before exposing pointers. The startup peer-access matrix reports basic
CUDA peer capability; this revision has no automatic startup remote-read validation
kernel or direct-read policy matrix. Workload tests and transfer measurements provide
the complementary information about correctness and bandwidth on the host. If a
capability or allocation-access check fails, the fetch path copies the fragment instead.

The `GpuPeerAccessRuntime` tests exercise event-ordered peer DMA and remote kernel reads
for one device pair when that pair is eligible, and skip when the required capabilities
are unavailable. On a larger system, extending the checks to the pairs your workload uses
helps establish coverage. The conservative profile leaves both flags false; enabling
either is a separate experiment with repeated result comparisons, path checks, and
stress testing on the target topology.

## Persistent GPU cubin cache

### What it caches

HeavyDB JIT-compiles eligible GPU query code to a cubin. The in-memory code cache is lost
at server shutdown. The optional persistent cache stores those cubin bytes so a later
server process can skip PTX-to-cubin compilation for an identical key.

It caches compiled query kernels, not table data, query results, planner output, or a
copy of GPU memory.

### Path and service accounts

The engine default is an empty path, which disables persistent cubin caching. The engine
does not infer `$HOME` and does not require an interactive user account.

Configure an explicit directory writable by the HeavyDB service identity, for example:

```text
--gpu-cubin-cache-path=/var/cache/heavydb/cubin
--gpu-cubin-cache-max-size-in-bytes=1073741824
```

Example host preparation, adjusted for the deployment's service user and group:

```bash
sudo install -d -o heavydb -g heavydb -m 0750 /var/cache/heavydb/cubin
```

The service identity can own this directory without a login shell or home directory.
In a container, mount a writable cache volume at the configured path. If the filesystem
is read-only or no persistent volume is desired, leave the path empty.

Because cubins contain executable code, restrict directory write access to the trusted
service identities. One directory per instance keeps ownership straightforward;
instances using the same software and trust boundary can share one.

### Invalidation and lifetime

The cache key includes:

- a cache format/version salt,
- an explicit GPU code-generation ABI version,
- LLVM version,
- CUDA driver version,
- GPU compute capability and target streaming multiprocessor (SM) architecture,
- hashes of `cuda_mapd_rt.fatbin` and `CudaTableFunctions.a`,
- hashes of available runtime, H3, and libdevice modules, and
- the serialized query code-cache key.

A new CUDA driver, architecture, linked GPU runtime module, code-generation ABI, or query
kernel produces a different cache generation or filename. An unrelated HeavyDB rebuild
does not invalidate the generation by itself. Instead, the new process regenerates PTX
for a candidate entry and reuses the linked cubin only when the PTX digest matches. Once
the module has loaded successfully on every selected device, that executable is recorded
as validated so later restarts of the same binary can skip PTX generation as well.

GPU user-defined function (UDF) or runtime-UDF modules disable persistent cache use
because their bodies are not yet included in the key. Distinct generated kernel keys can
therefore create many files; the positive max-size setting is what bounds that growth
across a large query population.

Each cache file contains a format marker, payload length, cubin checksum, PTX digest, and
the digest of the last executable that validated it. A malformed, truncated, mismatched,
or unloadable entry is removed and the query is compiled normally. Cache read/write
errors are warnings and fall back to JIT compilation.

Writes use a unique temporary file followed by rename. Temporary cubin files older than
24 hours are removed during pruning. Successful reads refresh file modification time.
When the configured limit is exceeded, cubins from older cache generations are deleted
before current-generation entries; each group is ordered by oldest modification time.

Cache path and size settings:

- Empty `--gpu-cubin-cache-path`: cache disabled.
- Positive max size: size-based pruning, prioritizing older generations and then age.
- Max size `0`: size-based cubin pruning disabled, so growth is unbounded. Stale temporary
  file cleanup still runs, and the cache remains enabled while its path is nonempty.

It is safe to clear this directory while HeavyDB is stopped. The consequence is extra
compilation latency, not table-data loss. After an upgrade, incompatible generations age
out under the size policy; an operator may also clear the cache during the maintenance
window.

## Complete option reference

The tables cover the server tuning options in this guide. Check `heavydb --help`
and `heavydb --dev-options` for the options and defaults in your build. The examples
can override these CUDA defaults. Byte values use powers of 1024 for MiB and GiB.
`FRAGMENT_SIZE` is a table property.

For a boolean feature switch, false disables selection of that feature while required
readers for already-written storage remain available. Limits and mode selectors take
effect when their associated feature is enabled. Zero has an option-specific meaning,
listed in the relevant row below.

### Planning and hash joins

| Option | Default | Effect and disable behavior |
|---|---:|---|
| `--enable-experimental-query-rewrites` | `false` | Selects the coordinated Calcite rule sequence and optimizer metadata. Independent of the result pipeline. False restores the baseline planner sequence; declared constraints remain stored. |
| `--trust-unenforced-table-constraints` | `false` | Allows proofs from valid declared PK/UNIQUE/FK metadata; the Calcite proofs described here also require experimental rewrites. Does not validate or enforce rows. Keep false for unvalidated data and for the validation queries themselves. |
| `--enable-bitmap-hashjoin` | `false` | Allows exact bitmap membership for eligible CPU/GPU semi and anti joins. Independent of ranked bitmap and the result pipeline; ineligible joins use another layout. |
| `--enable-ranked-bitmap-hashjoin` | `false` | Allows ranked bitmap for eligible GPU inner joins with a usable build-side expression graph. Independent of exact bitmap and the result pipeline; layout-forcing hints and eligibility checks can prevent selection. |
| `--enable-hash-join-layout-fallback` | `false` | Allows additional layout and loop fallbacks without relaxing explicit size limits or loop permissions. |
| `--enable-inner-loop-join-condition` | `false` | For an INNER nested-loop join, evaluate its join predicates inside the loop instead of the row filter. Does not enable loop joins, change hash-join residual filters, or change LEFT/ANTI match semantics. |
| `--enable-parallel-join-column-fetch` | `false` | By default hash joins fetch their build columns serially. Enable to allow concurrent fetches for physical GPU build columns; temporary inputs and CPU fetches remain serialized. Independent of GPU input prefetch. |

### Result execution and reduction

| Option | Default | Effect and disable behavior |
|---|---:|---|
| `--enable-result-reduction-pipeline` | `false` | Parent switch for eligible retained device ResultSets, asynchronous reduction, and associated GPU/CPU materialization paths. Does not turn on the other options; partitioned reduction and temporary peer reads need additional switches. |
| `--enable-shared-mem-group-by` | `true` | Allow eligible grouped updates in GPU shared memory. |
| `--enable-keyed-shared-mem-group-by` | `false` | Extend eligible perfect-hash shared memory layouts to explicit keys. |
| `--enable-shared-mem-grouped-non-count-agg` | `true` | Allow supported non-count aggregates in grouped shared memory. |
| `--enable-scalable-decimal-ops` | `false` | Use wide exact arithmetic for supported native DECIMAL products and their aggregates. Check result types before enabling. |
| `--enable-filtered-count-cache` | `false` | Reuse exact preflight counts for eligible filtered projections on one native disk table with either pipeline setting. With the result pipeline enabled, also validate cached estimates for eligible GPU join projections. Separate from the estimator result cache. |
| `--enable-gpu-oom-retry-policy` | `false` | By default a GPU query that runs out of memory requires CPU retry permission before attempting recovery. Enable to let an eligible multi-fragment query retry on GPU one fragment at a time and return that result. This option does not authorize CPU fallback. |
| `--enable-partitioned-baseline-gpu-reduction` | `false` | Additional reducer within the enabled result pipeline. Requires compatible rowwise baseline-hash inputs from multiple GPUs and the approximately 256 MiB entry-storage threshold; see the exact eligibility discussion above. False retains other reducers. |
| `--allow-cpu-retry` | `true` | Allows supported query-level CPU retry paths. False exposes those failures; it does not disable the separate step retry, explicit CPU queries, or CPU work inside successful GPU queries. |
| `--allow-query-step-cpu-retry` | `true` | Allows supported query-step CPU retries. Independent of query-level retry. Set both false for the defined strict GPU validation profile; keep both true for a separate recovery test. |

### Input and payload fetch

| Option | Default | Effect and disable behavior |
|---|---:|---|
| `--enable-extended-fragment-skipping` | `false` | Allows DECIMAL range pruning, including same-scale precision-widening casts, and bypasses pruning on intermediate results. False ignores DECIMAL bounds and permits pruning with synthesized intermediate statistics. Independent of inner-join fragment skipping. |
| `--enable-join-key-normalization` | `false` | Orients equijoin operands by input order so reversed equalities can form a composite hash key. False groups adjacent equalities in their supplied order. Both settings retain value-changing casts and check physical key compatibility. |
| `--enable-gpu-input-cpu-prefetch` | `false` | For GPU execution, prefetches into the CPU pool only when GPU prefetch is false. Can remove the CPU-cache-miss condition needed by bypass. Independent of the result pipeline. |
| `--enable-gpu-input-prefetch` | `false` | Prefetches eligible fixed-width input toward the target GPU; takes precedence over CPU prefetch. Independent of the result pipeline and bypass. |
| `--enable-gpu-input-batched-prefetch` | `false` | Groups eligible input requests when GPU prefetch is true. False keeps scalar GPU prefetch if its parent switch is true. Does not enable compression or bypass. |
| `--gpu-input-prefetch-workers` | `32` | Maximum scalar GPU prefetch workers per fetch task, further capped by chunk and CPU-thread counts; minimum 1. Does not tune CPU prefetch or total batched-fetch concurrency. |
| `--enable-gpu-input-cpu-buffer-bypass` | `false` | Uses eligible native GPU fetches absent from the CPU pool, with positive staging bytes. Independent of prefetch and the result pipeline. False uses ordinary CPU-buffer materialization. |
| `--gpu-input-cpu-buffer-bypass-staging-buffer-bytes` | `67108864` (64 MiB) | Zero disables bypass. Positive values cap the ordinary scalar host staging buffer, not total pinned memory, jump slots, or decode workspace. |
| `--gpu-input-cpu-buffer-bypass-reader-threads` | `16` | Native read fanout within a bypass fetch; minimum 1. Distinct from GPU prefetch workers and general FileMgr readers. |
| `--gpu-input-cpu-buffer-bypass-mode` | `staged` | `staged` or experimental `mmap` for eligible native reads. Requires bypass enabled and positive staging bytes. Does not change stored payload format. |
| `--gpu-input-compressed-batch-max-bytes` | `2147483648` (2 GiB) | Compressed-byte grouping target; splits at chunk boundaries, so one chunk can exceed it. Output and scratch are additional. Pipeline overlap halves a positive target greater than 1 per lane; zero removes the grouping limit. |
| `--enable-gpu-input-compressed-pipeline` | `false` | Overlaps compressed transfer and decode for eligible native bypass batches with matching nvCOMP support and multiple batches. Independent of the result pipeline and compressed peer exchange. False retains non-overlapped decode. |
| `--enable-gpu-input-compressed-peer-exchange` | `false` | Shares eligible compressed batch reads among concurrent consumers of the same stored chunks on peer GPUs. Requires bypass and matching nvCOMP support. Independent of compressed overlap; its direct copy bypasses the general peer-copy-mode selector. |
| `--enable-deferred-lazy-fetch` | `false` | Defers eligible fixed-width lazy table columns until needed by a ResultSet consumer. Independent of the result pipeline and prefetch; unsupported columns use established lazy fetch. |
| `--enable-gpu-aggregate-payload-host-mapping` | `false` | Experimental mapped-host payload reads for eligible single-table, non-grouped GPU aggregates. Independent of the result pipeline. When true, prevents selected-dense selection. |
| `--enable-gpu-selected-dense-aggregate-payload-fetch` | `false` | Experimental compact payload fetch for qualifying rows of narrowly supported GPU aggregates. Requires host mapping false; independent of the result pipeline and prefetch. |

### String dictionaries

| Option | Default | Effect and disable behavior |
|---|---:|---|
| `--stringdict-parallelizm` | `false` | Permit parallel bulk dictionary insertion and parallel lookup for at least 10,000 IDs per call. |
| `--enable-query-like-cache` | `false` | Reuse dictionary LIKE and ILIKE matches within one query result owner. |
| `--max-dictionary-like-entries` | `200000000` | Where available, positive inclusive stored dictionary entry limit for LIKE and ILIKE ID matching. |
| `--self-translation-cache-bytes` | `2147483648` (2 GiB) | Where available, bound retained host memory for one eligible deterministic self translation. Requires fast string-op translation and the result pipeline. Zero disables cross-query reuse. |
| `--stringdict-parallel-sort` | `false` | Uses a parallel CPU sort for eligible dictionary sorted-cache construction. Independent of lazy recovery and GPU execution; false uses serial sorting. |
| `--enable-lazy-string-dictionary-hash-recovery` | `false` | Defers recovered dictionary hash construction and enables bounded scans and guarded string-view transformations. False restores eager recovery and copied-string scan behavior. Payloads are memory-mapped with either setting. |
| `--enable-stringdict-mremap-growth` | `false` | Linux only. Uses `mremap` when growing a persistent dictionary's payload or offsets mapping. False uses `munmap` followed by `mmap`. Independent of lazy recovery. |
| `--enable-fast-string-op-translation` | `false` | Deduplicates transformed strings during dictionary union translation and tightens the range of output IDs. False keeps the original translation and range calculation. The shortcut for an unrecovered dictionary also requires lazy hash recovery. |

### Parquet import

| Option | Default | Effect and disable behavior |
|---|---:|---|
| `--enable-parquet-import-scheduling` | `false` | Parquet-enabled builds only. For a non-legacy Parquet `COPY` with a known fragment count and an explicit positive `threads` value, the scheduler divides the budget across fragment and column workers. By default, `threads` sets the reader's per-fragment column budget; there is one fragment producer and column appends are serial. Omitting `threads` keeps that behavior even when the switch is on. |

### Native storage

| Option | Default | Effect and disable behavior |
|---|---:|---|
| `--enable-native-storage-compression` | `false` | Allows explicit table opt-in and physical compression rewrites (even to `NONE`). Does not opt in any table. When false, compressed chunks remain readable; ordinary writes to non-`NONE` tables and all explicit compression rewrites are rejected. |
| `--native-storage-compression-codec` | `snappy` | Resolves explicit `TRUE` at CREATE/ALTER time. Does not change the default table policy of `NONE` or existing policies. Choices: `none`, `lz4`, `snappy`, `gdeflate`, `bitcomp-sparse` (`bitcomp`), `bitcomp-default`, `adaptive` (`auto`), subject to codec support and table eligibility. |
| `--native-storage-compression-frame-size` | `65536` (64 KiB) | Positive requested uncompressed frame bytes. Codec-specific maxima apply; the writer may increase effective size to fit metadata within those limits. Does not enable compression. |
| `--native-storage-compression-gdeflate-level` | `1` | GDeflate CPU compression level, 0 through 12. Zero is a valid level, not disabled. Affects GDeflate writes only; needs writer enabled, matching CPU codec support, the sidecar-only switch true, and zero table rollback epochs. |
| `--enable-file-mgr-manifests` | `false` | Permits advisory manifests for a table opted in with `SIDECAR_CACHE`. Required manifests remain readable when false. |
| `--enable-file-buffer-metadata-sidecar-only` | `false` | Permits `SIDECAR_ONLY` for a table with zero rollback epochs. Neither enabling nor disabling the flag converts a table. Existing sidecar-only data remains readable. |

### Host/device and peer transfer

| Option | Default | Effect and disable behavior |
|---|---:|---|
| `--jump-buffer-size` | `134217728` (128 MiB) | Pinned bytes per slot per GPU. Zero disables jump buffers; otherwise minimum 2 bytes. Multiply by slots and GPU count when budgeting host memory. |
| `--jump-buffer-parallel-copy-threads` | `4` | Host copy workers per GPU jump-buffer transfer; minimum 1. |
| `--jump-buffer-slots-per-device` | `1` | Concurrent slots per GPU; multiplies pinned memory; minimum 1. |
| `--enable-lazy-jump-buffer-allocation` | `false` | With nonzero jump-buffer size, allocates pinned slots at first use instead of startup. False selects eager allocation. |
| `--enable-background-jump-buffer-allocation` | `false` | Warms slots only when lazy allocation is true and jump-buffer size is nonzero. False leaves lazy slots to first use when lazy mode is selected. |
| `--jump-buffer-min-h2d-transfer-threshold` | `33554432` (32 MiB) | Minimum ordinary H2D copy size for attempting jump-buffer use. Requires nonzero buffer size; zero threshold admits all positive sizes. |
| `--jump-buffer-min-d2h-transfer-threshold` | `67108864` (64 MiB) | Minimum ordinary D2H copy size for attempting jump-buffer use. Requires nonzero buffer size; zero threshold admits all positive sizes. |
| `--enable-numa-local-jump-buffers` | `false` | Prefer GPU-local host NUMA placement for pinned jump buffers. Off leaves host allocation policy unchanged. |
| `--peer-copy-mode` | `legacy` | Original CUDA peer-copy route, or opt into `direct`, `staged`, or `host`. The multi-GPU perfect-hash tree reduction requires `direct` as well as its other eligibility checks. Does not select temporary ResultSet kernel reads or compressed input peer exchange. |
| `--peer-copy-staging-buffer-size` | `268435456` (256 MiB) | Device staging chunk size in staged mode, and host chunk size in the host path. Zero disables device staging and selects 64 MiB host chunks; it does not disable direct-mode peer copies. |
| `--enable-temporary-resultset-peer-access` | `false` | Additional gate for eligible retained ResultSet join-column peer reads. Use with the result pipeline; CUDA access/native-atomic capability and tracked allocation checks still apply. No automatic remote-read validation probe. |
| `--enable-temporary-resultset-payload-peer-access` | `false` | Separate gate for eligible retained segmented-payload peer reads, with the same pipeline and capability prerequisites. Does not enable join-column peer access; false retains copying. |

### Persistent compilation

| Option | Default | Effect and disable behavior |
|---|---:|---|
| `--gpu-cubin-cache-path` | empty | Explicit service-writable persistent cubin directory. Empty disables persistent caching; no inferred home-directory path. Independent of the result pipeline and split JIT. GPU UDF/runtime-UDF modules prevent use. |
| `--gpu-cubin-cache-max-size-in-bytes` | `1073741824` (1 GiB) | Size-based cubin pruning, older generations before current and oldest modification time within each group. Needs a nonempty path. Zero permits unbounded cubin growth; stale temporary-file cleanup remains active. |
| `--cuda-jit-max-parallel-threads` | `1` | CUDA 13+ driver split-compilation limit: `0` uses all available CPUs, `1` disables splitting, other positive values cap threads. Older CUDA and CPU-only builds reject values other than 1. Only matters on JIT work; a cache hit may bypass it. |

### Host and capacity settings

Keep these settings equal between comparison runs unless testing one of them.
Choose values for the target host's resources and workload.

| Option | Default | Effect and limits |
|---|---:|---|
| `--read-only` | `false` | Use read-only mode for query comparisons on an existing catalog. Perform imports and conversions separately on a writable server. |
| `--num-gpus` | `-1` | Number of GPUs to use. The default uses available devices; check visibility and the allocation in the startup log. |
| `--parallel-top-max` | `20000000` | Watchdog limit for parallel top heap sorts. Raising it allows larger sorts and can increase memory demand. |
| `--bigint-count` | `false` | Selects 64-bit rather than 32-bit COUNT results. Keep this consistent between typed-result comparisons, and enable it when counts can exceed the 32-bit range. |
| `--hashtable-cache-total-bytes` | `4294967296` (4 GiB) | Budget applied to each hash-table cache type, with per-device accounting, when hash-table caching is enabled. Not one combined server-memory cap. Use a positive budget; zero is not a documented cache-disable procedure. |
| `--max-cacheable-hashtable-size-bytes` | `2147483648` (2 GiB) | Largest individual hash table eligible for caching, also subject to the cache budget. Does not increase the maximum hash table that execution can build. |
| `--executor-max-available-resource-use-ratio` | `0.8` | Maximum fraction of currently available resources the enabled executor resource manager can grant a query; must be greater than 0 and at most 1. Allocation and layout limits still apply. |
| `--watchdog-max-projected-rows-per-device` | `128000000` | Projected-row capacity guard when the watchdog is enabled; query hints can override the threshold. Raising it permits larger projections and requires sufficient memory. |
| `--num-reader-threads` | `0` | General FileMgr reader count. Zero, or a value above hardware concurrency, selects hardware concurrency. Separate from bypass-reader fanout and GPU prefetch workers. |
| `--calcite-service-timeout` | `5000` | Calcite server timeout in milliseconds. Size for planning the largest queries in the workload. |

## Stored-data and rollback matrix

| Feature | Changes table/catalog storage? | Older binary behavior | Rollback |
|---|---|---|---|
| Planner rewrites | No | Not applicable | Restart with flag false |
| Bitmap/ranked bitmap joins | No | Not applicable | Restart with flag false |
| Result-reduction pipeline | No | Not applicable | Restart with flag false |
| Prefetch/bypass/jump/peer copy | No | Not applicable | Restart with prior settings |
| Cubin cache | Separate disposable files | Older binary ignores unless configured to same path | Stop server and remove cache files |
| Declarative constraints | Yes, catalog constraint records | A binary without FK support can drop or rename a referenced object | Keep the migrated catalog out of reach of older writers; see below |
| Advisory manifests | Extra checksummed files | Ordinary table data remains authoritative | Disable flag; retain required manifests for sidecar-only tables |
| Fragment size | Yes, table layout and fragment boundaries | Supported | Create and reload a table with the prior `FRAGMENT_SIZE`; `OPTIMIZE TABLE` does not refragment it |
| Native compression | Catalog policy; per-chunk metadata/payload format | Fails fast on a compressed chunk | Unsharded persistent native tables: set policy to `NONE`, then rewrite with `CURRENT` and the writer enabled. Sharded: no in-place rewrite; see Emergency rollback. |
| Sidecar-only metadata | FileMgr v3 plus mandatory manifest | Fails fast on table format v3 | Set metadata policy to `PAGES` and explicitly rewrite metadata under new binary |

Before upgrading, take a consistent snapshot of the catalog and table data together.
For a writable rollback, restore that snapshot with its matching binary. To test an
older binary, use a separate copy rather than giving it write access to the migrated
catalog.

Re-upgrading reads the stored declarations; it does not replay intervening DDL or
repair broken references. For example, if an older binary drops and recreates
`parent`, the same name does not prove it is the original table. If an older binary
has already changed the schema, do not rely on the declarations until you have
checked them against the intended schema and [validated the data](#constraint-validation-queries)
with `--trust-unenforced-table-constraints=false`. Turning trust off changes planning;
it does not repair catalog metadata.

## Correctness validation without a production-data copy

### Working with generated data

Publicly generated TPC-H data at SF=1 or SF=10 is enough to test:

- server startup and shutdown,
- planner rule reachability,
- one-GPU and multi-GPU execution,
- CPU-only execution and CPU retry,
- null, empty-table, tie, and duplicate adversarial cases that you add deliberately,
- compression write, reopen, rewrite, and downgrade,
- cubin reuse across restart,
- cancellation and timeout cleanup, and
- result equivalence against another SQL engine.

Use generated tables with the same data types, nullability, dictionary encoding, fragment
sizes, sharding, and declared constraints as the intended deployment where possible.
Cardinality and skew affect which physical path is selected, so include synthetic skewed
and multi-fragment cases alongside smaller uniform tables.

### Checks on the target deployment

Generated data is useful for testing optimizer behavior. Enabling trust in production
also depends on checking the actual rows against their declared primary, unique, and
foreign keys. If read-only validation queries are unavailable, trust can remain false
while the independent features are evaluated.

Performance comparisons benefit from the target topology, storage device, filesystem,
compression ratio, fragment size, and output cardinality. Size resources from
measurements on the target deployment.

### Strict and fallback validation configurations

For a strict check of stage 1, retain the settings under test and change only
the two CPU retry options to `false`. For example, with both bitmap layouts
and the result pipeline enabled:

```text
--enable-experimental-query-rewrites=true
--enable-ranked-bitmap-hashjoin=true
--enable-bitmap-hashjoin=true
--enable-result-reduction-pipeline=true
--enable-partitioned-baseline-gpu-reduction=false
--trust-unenforced-table-constraints=false
--allow-cpu-retry=false
--allow-query-step-cpu-retry=false
```

Keep this comparison separate from the combined benchmark and the optional
stage 5 experiments:

- Request GPU execution for queries expected to support it. The execution request and
  retry settings are separate; successful GPU queries can still include CPU planning,
  decompression, or materialization.
- Check declared constraints with trust false before enabling trust. For fixtures with
  intentionally invalid keys, keep trust false so the optimizer evaluates the rows
  without relying on those declarations.
- For the separate stage 5 partitioned reduction experiment, enable
  `--enable-partitioned-baseline-gpu-reduction=true` on an eligible multi-GPU
  rowwise baseline-hash workload and confirm selection. Compare with the same
  profile and that switch off. Small or one-GPU fixtures exercise other reducers.
- Keep other experimental input, peer-read, and storage settings explicit and fixed.
  This eight-option block does not turn them on. Test those features separately before
  adding relevant combinations.

Run a separate recovery configuration with both retry options true. Deliberately trigger
a supported CPU fallback, confirm the final result and cleanup, and confirm that the
corresponding strict run exposes the expected failure. CPU-only features and tests whose
purpose is CPU recovery remain useful as separate controls. Keeping these runs distinct
helps distinguish expected CPU behavior from a GPU path that unexpectedly needs recovery.

### Existing automated coverage and its limits

The source tree includes tests that explicitly enable options. Most set C++ globals in
scoped helpers and restore them afterward. That exercises the enabled feature inside
those cases even though server defaults are false; other cases retain their own settings.
The table highlights existing coverage and ways to extend it for a workload.

| Feature area | Existing coverage | Useful follow-up for a workload |
|---|---|---|
| Result pipeline and deferred results | `ExecuteTest` helpers `ResultReductionPipelineTestMode` and `DeferredGpuIntermediateResultSetTestMode` enable the pipeline and disable both CPU retries. Cases cover reductions, retained intermediates, host consumers, and error/cleanup boundaries. | Add the SQL shapes, layouts, device counts, and flag combinations used by the workload. |
| Planner trust and bitmap layouts | `ExecuteTest` has trust-on/off constraint cases and scoped exact/ranked bitmap helpers, including duplicate keys, filtered builds, and cache invalidation. | Validate the deployment's declared keys and check which join layouts its queries select. |
| Input and payload modes | `ExperimentalGpuInputFetchModesPreserveAggregateResults` switches among host mapping, selected-dense fetch, CPU/GPU prefetch, and bypass. Compressed-native tests enable bypass, batching, overlap, and peer exchange; selected cases check buffer residency and decode-workspace cleanup. | Confirm selection of each mode. Peer exchange needs multiple GPUs; GPU decode needs matching libraries. A fallback run can still produce correct results. |
| Native storage and manifests | `FileMgrTest` guards explicitly enable compression, advisory manifests, and sidecar-only metadata. Cases cover persistence, reopen, corruption/recovery handling, and conversion. | Exercise SQL conversion, server restart, upgrade/downgrade, and backup procedures in the deployment environment. |
| Dictionary paths | `StringDictionaryTest` explicitly covers lazy recovery and compares parallel sorted permutations against serial results. | Measure restart and first-use behavior with representative dictionaries. |
| Jump buffers and copy transport | `CudaMgrTest` compares transfers with jump-buffer size zero and a small nonzero size; device-copy tests and a pipelined reduction test exercise copy paths. | Extend coverage to lazy/background allocation, multiple slot counts, and explicit direct/staged/host comparisons. |
| Peer transport primitives | `GpuSharedMemoryTest` cases `GpuPeerAccessRuntime.PeerDmaHonorsProducerEvent` and `RemoteKernelReadsHonorProducerEvent` check ordered transfers/reads on one eligible device pair, and can skip when capabilities are unavailable. | Add end-to-end queries with the temporary ResultSet peer-read flags and check the ordered GPU pairs used by the workload. |
| Partitioned reduction and temporary ResultSet peer reads | [ResultSetTest](../Tests/ResultSetTest.cpp) varies partitioned reduction and payload peer access. | Assert actual reducer and kernel selection on a compatible topology. Check join-column reads separately from payload reads. |
| Persistent cubin cache and split JIT | [PersistentCubinTest](../Tests/PersistentCubinTest.cpp) checks GPU results on a cache hit. [CachedCubinLoadTest](../Tests/CachedCubinLoadTest.cpp) tests load failures and JIT option selection. | Check restart reuse, invalidation, pruning and split compilation on the deployment driver. |

The `heavydb` server and `ExecuteTest` have different option parsers.
`ExecuteTest` does not register the eight server options in the
[strict stage 1 example](#strict-and-fallback-validation-configurations).
Appending that block to its CI arguments therefore produces an unrecognized-option
error. Two ways to run a broader profile are to add explicit support to the test harness
or use a server integration harness that launches `heavydb` with these options and submits
the workload through a client. Scoped helpers can override a harness-wide default;
recording both the profile and individual test settings helps interpret the coverage.

For each run, record the CUDA toolkit and driver, visible GPU count, native atomic
peer capability and nvCOMP libraries. Include CPU-only checks and hardware runs
with explicit assertions that the intended paths were selected.

| Qualification run | Required environment or fixture |
|---|---|
| Default and CPU behavior | Current binary with explicit defaults; CPU-only build for CPU compatibility/TSAN and CUDA build for GPU defaults. |
| Strict one-GPU execution | CUDA build, GPU-requested supported queries, retries false, valid constraints when trusted; compare exact typed results with the baseline. |
| Partitioned reduction | At least two visible GPUs, eligible rowwise baseline-hash input meeting the entry-storage threshold, plus an assertion that the partitioned reducer ran. |
| Direct peer reads and compressed exchange | Eligible GPU pairs, retained cross-device ResultSets or concurrent compressed-chunk consumers as appropriate; verify actual path use and repeated results. Record unsupported/skip separately from a passing enabled-path test. |
| Codec, persistence, and JIT behavior | Matching codec libraries, disposable native storage and restart/reopen checks; a CUDA 13+ build for split-JIT values other than 1. |

### Observing feature selection

Three observations help explain a run: the option's setting, the implementation selected,
and whether the result matched the reference. A correct result through a fallback is
useful coverage too; recording that path separately shows which part of the behavior
was exercised.

Depending on the feature, useful observations include:

- Planner and hash joins: inspect the plan and, in engine tests, assert the selected
  hash-table type. Together these describe both the relational transformation and the
  downstream layout.
- Retained results and partitioned reduction: inspect ResultSet device fragments and the
  selected reduction path; profile transfers at the final CPU boundary.
- Hydration and decode: start from controlled CPU/GPU cache misses, confirm the stored
  codec, and inspect buffer residency plus transfer/decode activity. Hot input bypasses
  the disk and hydration paths being measured.
- Peer reads and exchange: establish the visible device pairs and actual pointer/copy
  path, complementing the capabilities reported in the startup matrix.
- Dictionary recovery and manifests: persist data and reopen; distinguish a deferred
  hash, a manifest hit, and the supported eager/metadata-scan fallback.
- Cubin cache and split JIT: compare first compile, same-process reuse, and reuse after
  restart; identify a persistent-cache hit or actual compilation work before attributing
  latency to a setting.
- Storage formats: checkpoint, close/reopen, verify data, and exercise the documented
  reverse conversion. These steps show how the stored format behaves across restarts.

Some selection decisions are not exposed at normal log severity. Existing assertions,
a profiler, or targeted test instrumentation can help identify those paths. Where that
information is unavailable, recording selection as unconfirmed leaves a clear next step
for a later investigation.

### Differential test procedure

1. Run the [stage 0 control](#stage-0-upgrade-with-feature-selection-disabled)
   with the same resource limits. Save typed results, row counts, status and
   execution time. For queries the control cannot execute or represent, use
   independently verified reference answers, for example from DuckDB on the
   same data and substituted SQL.
2. Enable one feature group at a time in the stage order above.
3. Restart between configurations. Re-run cold/lukewarm measurements when evaluating
   storage, cache, or input paths.
4. Compare values and multiplicities, not incidental row order. SQL without `ORDER BY`
   does not guarantee order. Add an outer deterministic sort only in the comparison
   harness, without changing the production query's relational semantics.
5. Compare exact integer, decimal, date, text and null values. For an intentional
   type change, verify the expected type and scale for each mode separately
   and compare decimal values at a common scale without rounding. Declare a
   tolerance in advance for floating aggregates whose reduction order may
   differ, for example `abs(actual - expected) <= max(0.0001, 1e-9 * abs(expected))`.
6. Repeat queries to look for stream-ordering and lifetime races that may appear
   intermittently.
7. Test CPU mode, one GPU, and the production GPU count. One-GPU elision and multi-GPU
   transport exercise different code.
8. Force at least one supported CPU-retry case and confirm the final result, cancellation,
   and cleanup behavior.
9. For storage tests, stop and reopen the server after each format transition. Verify the
   table before deleting the pre-change snapshot.
10. If the deployment uses row-level security, views, query hints, or table functions,
    include those exact policy and query combinations. A base-table result comparison
    does not validate the policy-bearing plan.
11. Profile H2D, D2H, and peer-transfer counts and bytes for representative retained-GPU
    plans. Include a GPU-retained intermediate that ultimately reaches a CPU consumer, and
    verify that boundary materialization does not copy the same payload more than once.
    Use a system profiler or temporary, clearly isolated instrumentation; remove hot-path
    diagnostics after the investigation.
12. Qualify partitioned baseline reduction separately with repeated one-GPU,
    multi-GPU, CPU-boundary, cancellation and memory-pressure checks.

Suggested adversarial SQL coverage includes:

- empty build and probe sides,
- all-null and mixed-null keysets,
- duplicate keys despite a deliberately untrusted declaration,
- scalar and composite joins,
- filtered and unfiltered right-hand-side relations,
- zero-row, one-row, and high-cardinality groups,
- exact and approximate count-distinct,
- window partitions with ties,
- ordered and unordered final results,
- large fragment sizes and skewed fragment cardinalities, and
- query cancellation during input fetch, hash build, kernel execution, and reduction.

### Recording validation results

- Record the server, planner and client identities, complete effective flags, GPU
  visibility, table layout, SQL hashes and reference checks alongside the timings.
- Keep first invocations separate from measured repetitions. For a query-major
  suite, report per-query execution and receipt, then compare the same aggregates
  across builds. Check for slower individual queries even when the total improves.
- For storage changes, check CPU and GPU reads, verified fallback on a build without
  the optional acceleration, and corruption handling on disposable data.
- Run CTest serially (`-j1`) when tests share catalogs, ports or GPUs. For concurrent
  runs isolate those resources. Report capability skips separately from passes.

## Monitoring and failure interpretation

During rollout, retain startup and query logs and watch for:

- CPU query-step or whole-query retries,
- GPU OOM and code-cache eviction,
- unsupported ranked-bitmap or reduction shapes,
- cubin checksum/load warnings followed by recompilation,
- manifest validation fallback on ordinary tables,
- required sidecar manifest errors on FileMgr v3 tables,
- native GPU decompression, compressed-batch split, or compressed-peer fallback,
- peer-access capability rejection and copy fallback,
- open-file exhaustion during native scans or imports,
- cancellation that does not release GPU/host allocations, and
- growing pinned host memory from jump-buffer sizing.

A fallback can preserve correct results while changing latency and where the work runs.
Tracking fallback counts alongside timing, where the engine exposes them, helps explain
those changes.

Ordinary INFO logs do not currently expose every event in that list. Startup logs include
the basic peer-capability matrix and configured feature values. Required sidecar failures,
manifest validation problems, and cubin cache failures are visible. Detailed nvCOMP
fallback reasons are primarily available at `VLOG(1)`, while individual native-atomic
peer-access rejections and copy fallbacks are not logged at normal severity. For a
controlled qualification run, use Nsight Systems or temporary targeted instrumentation
to measure transfer counts, bytes, decode paths, and fallback behavior. Remove temporary
per-copy or per-fragment diagnostics after the investigation to avoid adding work to the
hot path. Bounded counters are a useful option when continuous fallback telemetry is
needed without verbose per-event logging.

When investigating a result mismatch, keeping the SQL fixed and disabling features by
boundary can help narrow the cause. One useful sequence is:

1. Disable direct temporary ResultSet peer access.
2. Disable partitioned baseline reduction.
3. Disable the result-reduction pipeline.
4. Disable ranked and exact bitmap joins.
5. Disable experimental planner rewrites.
6. Disable trusted constraints.

The first boundary that restores the expected result provides a starting point for a
focused reproduction. Sharing the query, data shape, effective settings, and that
boundary helps collaborators investigate the relevant planner or execution behavior.

## Emergency rollback

For a query-only issue with no new storage formats:

1. Keep the same binary.
2. Restart with all new planner, hash, reduction, input, and peer-access booleans false.
3. Keep both CPU retry options true.
4. Clear only the disposable cubin cache if compilation behavior is suspect.

For a binary downgrade after native compression:

1. Stop writes and take a storage snapshot.
2. Consult the conversion inventory and start the new binary with the required codecs
   and `--enable-native-storage-compression=true`.
3. For each affected unsharded persistent native table, run
   `ALTER TABLE t SET (STORAGE_COMPRESSION='NONE');` followed by
   `OPTIMIZE TABLE t WITH (STORAGE_COMPRESSION='CURRENT');`.
   The ALTER alone leaves existing bytes untouched. There is no supported in-place SQL rewrite of
   compressed shards. Do not open them with an older binary: retain the compatible
   binary until you have separately migrated and verified the data, or restore a
   verified pre-compression backup.
4. Reopen and validate those tables with the new binary.
5. If any table also uses sidecar-only metadata, complete its conversion below while
   still running the new binary. Start the old binary only after both formats have been
   converted everywhere they were used.

For a binary downgrade after sidecar-only metadata:

1. Complete the compression rewrite and new-binary validation above if needed. In
   particular, remove GDeflate compression before increasing rollback epochs.
2. Under the new binary, set `STORAGE_METADATA='PAGES'` for each affected unsharded
   native table. Export and reimport any legacy sharded v3 tables separately.
3. Run `OPTIMIZE TABLE t WITH (STORAGE_METADATA='CURRENT');` on each selected table.
4. Reopen and validate under the new binary.
5. Disable new compression and sidecar creation in the retained new-binary configuration
   so later use cannot reintroduce them. Then start the old binary and retain the snapshot
   until it has opened and queried every converted table.

If a required sidecar manifest is missing or corrupt, recovery needs a consistent
snapshot or a tested procedure that restores the metadata. Changing `filemgr_version`
or constructing a replacement manifest by hand cannot recover the missing information
and can bypass the checks that prevent data corruption.

## Current limitations and follow-up areas

- Key uniqueness and foreign-key membership are not write-enforced. PRIMARY KEY implies
  NOT NULL on CREATE; ADD PRIMARY KEY requires existing NOT NULL columns.
- Persistent cubin keys intentionally exclude runtime GPU UDF bodies; such sessions skip
  the persistent cache.
- Snappy, GDeflate, and Bitcomp GPU decode require the matching nvCOMP capabilities; raw
  native LZ4 currently falls back to CPU decode.
- GDeflate requires sidecar-only metadata and zero rollback epochs. Bitcomp and adaptive
  storage are unavailable in builds without nvCOMP Bitcomp support.
- Native compression updates reconstruct and recompress the full FileBuffer.
- The Parquet foreign-table path is not a direct storage-to-GPU path in this revision.
- Sidecar-only metadata is a format upgrade and is not recommended for a first rollout.
- Direct temporary ResultSet peer reads remain topology-sensitive and are disabled in the
  conservative profile.
- Qualify partitioned baseline GPU reduction separately for correct boundary
  materialization and repeatable performance.
- This revision has no SQL-level per-chunk compression or sidecar inventory. Persistent
  format rollouts require an external conversion ledger and conservative rollback when
  that ledger is incomplete.
- Bitmap layout selection depends on key-domain and allocation limits, which are useful
  to include in capacity tests for large or sparse joins.
- Fragment size affects partial-result count, GPU memory pressure, and work distribution
  under the GPU-retained pipeline. Test with production-like fragment sizes and skew.
- For deployments using row-level security or rendering, include end-to-end checks of
  the actual policies and render queries alongside the relational benchmarks.
- Hot execution, restart hydration, shutdown latency, and client result serialization are
  separate measurements and should remain separate performance objectives.
- Arrow shared-memory query results are local-only and rely on System V shared-memory
  lifecycle cleanup. Use Arrow wire or Thrift across a host boundary.

## Implementation references

Use these links in the source tree matching the server build to check defaults,
selection conditions, and fallback behavior.

| Subject | Starting points |
|---|---|
| Server option registration, validation, and logging | [CommandLineOptions.cpp](../ThriftHandler/CommandLineOptions.cpp), [CommandLineOptions.h](../ThriftHandler/CommandLineOptions.h), and [SystemParameters.h](../Shared/SystemParameters.h); defaults also come from the global definitions in the owning components below. |
| Planner metadata and trust | [HeavyDBParser.java](../java/calcite/src/main/java/com/mapd/calcite/parser/HeavyDBParser.java), [HeavyDBTable.java](../java/calcite/src/main/java/com/mapd/calcite/parser/HeavyDBTable.java), and [RelAlgExecutor.cpp](../QueryEngine/RelAlgExecutor.cpp). |
| Bitmap selection and cache limits | [HashJoin.cpp](../QueryEngine/JoinHashTable/HashJoin.cpp), [DataRecycler.h](../QueryEngine/DataRecycler/DataRecycler.h), and [Execute.cpp](../QueryEngine/Execute.cpp). |
| Result pipeline, partitioned eligibility, and input prefetch | [Execute.cpp](../QueryEngine/Execute.cpp): `can_use_result_reduction_pipeline`, `try_reduce_baseline_hash_result_sets_partitioned_on_gpu`, and the input-fetch code; [RelAlgExecutor.cpp](../QueryEngine/RelAlgExecutor.cpp) for retained intermediates and CPU retries. |
| Payload selection, deferred fetch, and temporary peer reads | [NativeCodegen.cpp](../QueryEngine/NativeCodegen.cpp), [ColumnFetcher.cpp](../QueryEngine/ColumnFetcher.cpp), and [ResultSet.cpp](../QueryEngine/ResultSet.cpp). |
| Native bypass, batching, overlap, and compressed exchange | [CpuBufferMgr.cpp](../DataMgr/BufferMgr/CpuBufferMgr/CpuBufferMgr.cpp): `fetchBuffer`, `fetchBuffers`, and the compressed transfer helpers. |
| Compression, sidecar persistence, and rewrite SQL | [FileBuffer.cpp](../DataMgr/FileMgr/FileBuffer.cpp), [FileMgr.cpp](../DataMgr/FileMgr/FileMgr.cpp), [ParserNode.cpp](../Parser/ParserNode.cpp), and [DataMgr/CMakeLists.txt](../DataMgr/CMakeLists.txt) for codec availability. |
| Jump buffers and peer capabilities/transport | [JumpBufferTransferMgr.cpp](../CudaMgr/JumpBufferTransferMgr.cpp) and [CudaMgr.cpp](../CudaMgr/CudaMgr.cpp): `canAccessPeerMemoryFromKernel`, `ensurePeerAccessToDevicePtr`, and the copy helpers. |
| Dictionary recovery and sorting | [StringDictionary.cpp](../StringDictionary/StringDictionary.cpp) and [StringDictionaryProxy.cpp](../StringDictionary/StringDictionaryProxy.cpp). |
| Cubin cache and split JIT | [NativeCodegen.cpp](../QueryEngine/NativeCodegen.cpp) and [NvidiaKernel.cpp](../QueryEngine/NvidiaKernel.cpp). |
| Automated coverage and harness registration | [ExecuteTest.cpp](../Tests/ExecuteTest.cpp), [FileMgrTest.cpp](../Tests/FileMgrTest.cpp), [StringDictionaryTest.cpp](../Tests/StringDictionaryTest.cpp), [CudaMgrTest.cpp](../Tests/CudaMgrTest.cpp), [GpuSharedMemoryTest.cpp](../Tests/GpuSharedMemoryTest.cpp), [Tests/CMakeLists.txt](../Tests/CMakeLists.txt), and [pr-required-checks.yml](../.github/workflows/pr-required-checks.yml). |

A useful path through the code is from option registration to the selection check, then
to the chosen implementation and its tests. For a workload comparison, recording the
configuration, selected path, result checks, and timing helps others reproduce the run
and understand where an improvement came from.
