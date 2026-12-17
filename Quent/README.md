# HeavyDB telemetry with Quent

The [HeavyDB event model](model.yaml) covers SQL, storage and the Vega renderer.
It follows Quent's query-engine conventions for engines, queries, operators,
tasks and thread resources. Cargo generates the typed Rust instrumentation and
C++ bridge from this model at build time. HeavyDB includes a C++17 façade, and
only the generated bridge and its implementation require C++20. See the
[Quent tutorial](https://rapidsai.github.io/quent/tutorial/) and
[C++ generator](https://github.com/rapidsai/quent/tree/b94222fe2b0ad7d21b44e6e93a50aeb34b198ee0/experimental/vibe/codegen/cpp).

## Build and capture

On 64-bit Linux, install the dependencies from
[HeavyDB's build guide](https://docs.nvidia.com/heavyai/installation-and-configuration/installation/build-from-source).
Put Cargo and a current Rust toolchain on `PATH`. The bridge was tested with
Rust 1.100 and GCC 13. CMake leaves Quent disabled unless
`ENABLE_QUENT=ON`.

From the HeavyDB checkout, run the following in the HeavyDB build environment.

```sh
source /usr/local/mapd-deps/mapd-deps.sh
cmake -S . -B build-quent -GNinja -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_QUENT=ON -DENABLE_CUDA=OFF -DENABLE_RENDERING=OFF \
  -DENABLE_TESTS=OFF -DMAPD_IMMERSE_DOWNLOAD=OFF
cmake --build build-quent --target heavydb initheavy mapd_java_components
```

For GPU workloads, use a separate build directory and set
`-DENABLE_CUDA=ON`. On the GPU host, `-DENABLE_ONLY_ONE_ARCH=ON` builds
for the detected device architecture. Confirm `nvidia-smi -L` works in
the same environment where the server will run. If the toolkit is
installed outside `/usr/local/cuda`, set `CUDA_HOME` to its root so
HeavyDB can find `nvvm/libdevice`. Start HeavyDB without `--cpu-only`.
Run Q06 with `--device gpu --queries 6` before the
full suite. In Quent, select a **Kernel execution** activity and check
that its device reads **GPU**. HeavyDB can run individual queries or
steps on the CPU, so use the kernel device fields when comparing runs.
For Vega workloads, also build with `-DENABLE_RENDERING=ON` and use a
host with working CUDA and Vulkan.

Choose an isolated data directory and a capture directory outside it. Give
the server process write access to the capture directory. The start command
below uses a fresh database and the default HeavyDB ports.

```sh
export RUN_ROOT="$PWD/tpch-sf10"
mkdir -p "$RUN_ROOT/db" "$RUN_ROOT/captures"
build-quent/initheavy --skip-geo "$RUN_ROOT/db"

HEAVYDB_QUENT_DIR="$RUN_ROOT/captures" \
HEAVYDB_QUENT_RUN_LABEL="master-sf10-cpu" \
  build-quent/heavydb "$RUN_ROOT/db" --cpu-only
```

Send `SIGTERM` or stop the server from its terminal after the run so the
exporter flushes. Keep each context's `model.qmi` and per-entity NDJSON
directories together. Unset `HEAVYDB_QUENT_DIR` to disable capture in a
Quent-enabled binary. Use a fresh capture root for each experiment or put
multiple UUID context directories under a common root for comparison.

## Run TPC-H

The runner uses DuckDB to generate input and the HeavyDB Thrift API to run
the workload. It writes the benchmark query number to the SQL RPC's nonce,
which Quent presents as **TPC-H Q01** through **TPC-H Q22**. The runner sends
each SQL file as one statement, continues after individual SQL errors, and
returns a failing exit status if a query fails. The workload uses DuckDB's
fixed TPC-H query texts and measures HeavyDB execution and delivery. It does
not implement official TPC-H reporting or qualification.

Install Python DuckDB and Thrift into your benchmark environment. Generate
the Python bindings with the Thrift compiler from the HeavyDB build
environment.

```sh
python -m pip install 'duckdb==2.0.0' thrift
mkdir -p "$RUN_ROOT/thrift"
thrift -r --gen py -out "$RUN_ROOT/thrift" heavy.thrift
export PYTHONPATH="$RUN_ROOT/thrift${PYTHONPATH:+:$PYTHONPATH}"

python Quent/tpch.py prepare "$RUN_ROOT/dataset" --scale-factor 10
```

Use `--scale-factor 100` to prepare a separate SF100 dataset. The generator
creates a temporary DuckDB database and writes eight Snappy-compressed
Parquet files, so allow space for both. It supports a local signed extension
via `--tpch-extension /path/to/tpch.duckdb_extension` if the default
DuckDB extension repository is unavailable. The harness accepts the same
eight-table layout from an existing dataset if you provide the manifest
and query files in the same format. The
[Velox Testing benchmark harness](https://github.com/rapidsai/velox-testing#velox-benchmarking)
targets Velox and Presto and uses Hive-style Parquet inputs.

Set `HEAVYDB_PASSWORD` for your benchmark user. The examples use the
`heavyai` database and `admin` user. Pass `--user` and `--port` as needed.

```sh
python Quent/tpch.py load "$RUN_ROOT/dataset" --database heavyai
python Quent/tpch.py run "$RUN_ROOT/dataset" --database heavyai \
  --device cpu --queries 1 6 14 --results "$RUN_ROOT/preflight.ndjson"
python Quent/tpch.py run "$RUN_ROOT/dataset" --database heavyai \
  --device cpu --repeats 3 --results "$RUN_ROOT/queries.ndjson"
```

`load` expects an empty database. If HeavyDB sees the input through a
different mount path, pass `--server-dataset /server/path/to/dataset`.
Select `--device gpu` for GPU runs. Each result line records client and
server latency and a hash of the returned Thrift row set for successful
queries. Investigate hash mismatches before comparing timings. Differences
in row order or transport representation also change this hash. For
distinct cold and warm captures, load data with export disabled, stop the
server cleanly, and restart with a fresh capture label. A separate startup
with export enabled captures Parquet ingest.

## Compare the TPC-H stack

The local `heavydb-quent-before` branch applies the hooks to
`3a2084a312e5`, the parent of merged PR #918. The local
`heavydb-quent-after` branch applies the hooks to `d9f11eccc74c`,
the captured tip of PR #926. Upstream `master` at `f3a696457b39` contains
parts 1–7. The last two PRs introduce additional paths that are only
observable on the stack branch.

```sh
git worktree add ../heavydb-tpch-before heavydb-quent-before
git worktree add ../heavydb-tpch-after heavydb-quent-after
```

Build each worktree with a separate build directory and use the same input
files, workload, device mode, compiler settings and cache policy. Use a
fresh database for each binary. Start with default features on both builds.
A second stack-tip run can enable the experimental options from that
revision's `docs/GPU_QUERY_ACCELERATION_AND_STORAGE_GUIDE.md`. Record
those options with the run label. For foreign-key elimination, load the same
data and use `--after-load-sql` once per validated constraint statement on
the stack build before enabling `--trust-unenforced-table-constraints` and
`--enable-experimental-query-rewrites`. The generated base tables carry
`NOT NULL` metadata and omit primary and foreign keys.

| Stack PRs | Operations to compare |
| --- | --- |
| [#918](https://github.com/heavyai/heavydb/pull/918) | Kernel launch and wait, worker slots, sort path and Top-N capacity, dictionary LIKE scans, perfect and baseline hash builds |
| [#919](https://github.com/heavyai/heavydb/pull/919)–[#921](https://github.com/heavyai/heavydb/pull/921) | Calcite RPC and native plan optimization, rewrite enablement, relational steps and cache reuse |
| [#922](https://github.com/heavyai/heavydb/pull/922) | Host-side CUDA transfer spans, requested bytes, stream use and jump-buffer use where available |
| [#923](https://github.com/heavyai/heavydb/pull/923)–[#924](https://github.com/heavyai/heavydb/pull/924) | Native storage read and append, compression, buffer residency, Parquet row groups, dictionary operations and Top-N |
| [#925](https://github.com/heavyai/heavydb/pull/925) | Bitmap and ranked bitmap builds, GPU columnar host materialization and device result collection |
| [#926](https://github.com/heavyai/heavydb/pull/926) | Arrow conversion and server options. Exercise Arrow separately using the Arrow RPC or query-stream client, since the TPC-H runner uses Thrift row sets |

The plan pane opens on **Calcite query plan**, built from the relation
types, IDs and inputs serialized by Calcite. Directed links connect
producer outputs to ordered consumer inputs. Use the plan selector to
open **HeavyDB execution plan**, the native DAG after HeavyDB rewrites
and fuses operators. Native operators link to their Calcite origins
when lineage is known. A fused native operator can have several
Calcite parents. Calcite subqueries, native subqueries and later
planner passes appear as child plans.

Select an operator or port in the native plan to inspect its statistics.
Executed operators report attempts, failures and wall time. Their counters
show the actual resources granted, fragments selected, row references,
buffer lookups, storage payload bytes, CUDA transfers, hash-table builds,
sort strategy and partial results where applicable. Fused work is attributed
to the HeavyDB step that executes it. Source scan ports show physical
table rows and fragments from metadata before query pruning.

Output ports show observed materializations and the largest primary result
buffer capacity. They include row counts when HeavyDB has already computed
a count or can read one from result metadata without scanning. Input ports
show the corresponding upstream observations. A shared producer can report
the same output to several consumers, so summing those input ports can
count the same rows repeatedly. Fragment and row reference totals can
include repeated references across kernels or across retries.

SQL dispatch, kernels, CPU kernel subtasks and renderer commands measure
elapsed time from submission to worker start, followed by work on the
actual worker thread. The **HeavyDB phases** and **HeavyDB queue wait**
tracks show measured activities such as planning, lock and resource waits,
compilation, fragment fetch, reduction, renderer SQL, Vulkan draw,
framebuffer readback, hit testing and PNG encoding. The `RenderRequest`
stream records output dimensions, PNG size and reported render and
execution time. CUDA and Vulkan durations measure host-side calls.
Nested durations and durations from parallel tasks can overlap. SQL
text, relation names, expressions, literal values, Vega JSON and
credentials are excluded.

## Assess CPU, GPU, memory and data movement

With capture enabled, HeavyDB samples resources every 250 ms. Set
`HEAVYDB_QUENT_SAMPLE_MS` to an interval from 100 to 60000 ms, or set it to 0
to disable periodic sampling. The movement events still export at their
instrumented call sites.

Open a query's timeline in the Quent viewer. In the resource tree under
**HeavyDB worker**, expand **HeavyDB CPU and host memory**, a GPU such as
**GPU 0**, or **Data movement**. Select a resource to see its standard
Quent timeline, or pin several resource rows to compare them at the same
times. Process and device samples can include overlapping queries. Directed
transfer events have request and operator IDs when available. Selecting an
operator filters its transfers and keeps the physical resource measurements
visible.

| Measurement | Meaning |
| --- | --- |
| CPU cores | Delta of user and system CPU time divided by elapsed time. 1,000 mCPU represents one fully busy core. This covers the HeavyDB server process, excluding the separate Calcite JVM. |
| Host memory | Process RSS, peak RSS and OS-reported swapped bytes. The buffer-pool chart also shows reserved capacity, used segment capacity and configured limit. |
| GPU load and memory | Device-wide NVML compute and memory activity percentages plus used and total framebuffer bytes. Devices are matched to HeavyDB CUDA ordinals by UUID. Grouped percentages are averaged over the measured GPUs. Unsupported counters are omitted. |
| Storage I/O | Linux process-accounted storage reads and writes. Buffered I/O, checkpoint traffic and query reads can contribute. |
| PCIe and NVLink | Device-wide NVML PCIe rate samples and aggregate NVLink data counter deltas where the hardware reports them. An NVLink value covers all links on that device. |
| GPU-to-GPU movement | CUDA peer-copy payload bytes by source and destination ordinal. Host-staged peer copies have their own route and also appear as D2H and H2D legs. An asynchronous copy observation counts bytes submitted at the measured boundary. |
| Cache fills and evictions | Logical buffer growth from backing tiers and cache capacity reclaimed under pressure. An eviction discards a resident copy and has no destination unless the engine performs a separate transfer. |
| Checkpoint writeback and retry | Logical dirty-buffer bytes passed down a tier during checkpoint. The query timeline also shows GPU-to-CPU retries and the operator counters record observed GPU memory errors. |

HeavyDB's main SQL executor in this checkout does not spill intermediate
query results to disk. Disk reads, checkpoint writes, OS swap and cache
evictions are reported as separate measurements. Keep their byte totals
separate from CUDA transfer totals, since they measure different boundaries.

HeavyDB declares stable Quent resource IDs for each measured series under
its owning process, GPU, or interconnect. The `CpuActivity`, `GpuActivity`,
`MemoryGauge`, `ByteChannel`, and `PageFaultCounter` streams contain
declarations and timestamped observations for those IDs. Counter deltas
carry the amount measured over the real sampling interval. CUDA and cache
movement events count bytes at the observed boundary. Quent derives their
display rate from the width of each timeline bin. NVML PCIe samples retain
their 20 ms measurement window. A new capture is required to see these
resource tracks for runs recorded with the earlier schema.

## Open the Quent UI

The viewer imports relational operators, ports and execution tasks
into Quent's query-engine analyzer. It displays the separate `Activity`
stream in Quent's NVTX timeline panel. Raw activity records include
timestamps, counters, cancellation, and links to their request and
native operator when available. The additional `RenderRequest` stream
also stays in the capture. A new capture is required to see the Calcite
DAG for traces produced with the earlier model.

With Node 24.11+ and pnpm 11.19+ on `PATH`, run the following from the
checkout. The first build downloads and embeds the Quent UI.

```sh
cargo run --locked --manifest-path Quent/viewer/Cargo.toml -- "$RUN_ROOT/captures"
```

Open [the local Quent UI](http://127.0.0.1:8080). Select the engine by
capture label and open a TPC-H query's timeline. The plan pane shows the
DAG chart. Use its selector to inspect the native plan, a subquery or
a replan. Open the NVTX timeline to inspect HeavyDB's phase and queue
timings. For a before/after view, give the viewer one directory
containing both runs' UUID context
directories. Compare matching query numbers and check the corresponding
client result logs. Use `QUENT_ANALYZER_ADDRESS=127.0.0.1:8081` if the
default port is in use. To exercise rendering, use a Vega request from
Immerse or the Thrift `render_vega` API and open the **Vega render**
request in the same viewer.

The schema and capture directory layout also accept future SQL suites.
A TPC-DS workload will need its own data, query set and nonce convention.
