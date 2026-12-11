# When does widening less often pay off?

Two standalone drivers compare a signed 128-bit addition per input with a
bounded signed 64-bit subtotal that widens before merge. A cap counts **visited
rows** per subtotal, not matches in a group. The accumulator may be narrow
only when both the term bound and the row cap prove it safe. Every arm checks
its result against a wide reference. Nothing is linked into HeavyDB.

See [measured results](RESULTS.md) for the observed crossovers and their limits.
From a clean clone with the toolchain below and a suitable GPU, the synthetic
run is self-contained: build the binaries, then use `run.py synthetic`. No
HeavyDB service, Parquet files, DuckDB or PyArrow are needed for that run.
For a fixed-cap scan of the full dataset, use the [separate protocol](../decimal_block_README.md).

## Build

Use Linux, Git symlinks, Python 3.11+, GNU OpenMP, numactl and a CUDA compiler
with device `__int128`. From the repository root, choose a new scratch directory
on a filesystem with several GiB free. Start with no optimized Python
assertions (`python3` without `-O`). The measured toolchain used NVCC
13.2.78, GCC 11.5, SM90, `-O3 -std=c++17 -Xcompiler=-fopenmp,-march=native`.
The only compile difference *between layouts* is
`-DEXPERIMENT_REGISTER_GROUPS` (static vs indexed four-group slots).

```bash
cd Tests/Experimental/decimal_crossover
D=$(mktemp -d)
sha256sum -c sources.sha256
NVCC=nvcc CXX=g++-11 bash build.sh "$D/bin"
(cd "$D/bin" && sha256sum -c binaries.sha256)
```

The last command checks local file integrity against hashes just recorded by
`build.sh`; it does not verify identity with the measured executables.
New ELF hashes may differ with compiler, build path or host CPU. The digests below
identify the sources used for measurement, before repository formatting and
license headers. The real drivers now verify the 16 core IDs requested by the
launcher instead of literal cores 80-95; this check runs before the timer.
Input generation, reduction, oracles and timing intervals are unchanged.
`sources.sha256` identifies the current sources. The historical hashes are for
identification, not a byte-equality test against the formatted sources.

| Measured source | SHA-256 |
|---|---|
| Common | `b4088b2d7e473246936c65acbdaa9e455494dc1e754ab5c76607c145a5ab494b` |
| Synthetic | `a356614c970d622089fc278eea740c2372a8e695af567e7c52f5fafbcb06f396` |
| Real primary | `4531eb72726d11d66e8cc110a453fa13acfa904947283fae3293fef960d7af66` |
| Real full-tile | `71100022c26698093224e4b2f420b26b2d4d9ce9328557c4ec974c186372bd11` |
| Real holdout | `7af27a088cb7c46842cac63b1170f9e8fc19a8713637429bdc496f28d08cf83f` |

| Executable | Measured SHA-256 |
|---|---|
| synthetic-indexed | `71fdf46d733a33ee966f8ff91ed53d179fad19a7d18638db6eda97bd696c6a54` |
| synthetic-static | `5209ae17ae3696995bf27038e3049a936a085dddfcbed48c2778616f6be77bd9` |
| real-indexed | `c5965585dc61f7822b1c2632fbdbe0f07fd682cfae17c11e8be507a4d41efe48` |
| real-static | `4c471fa22f697909371932455c70383d7685d75393032e435533e0ea367a8b0d` |

## Inputs and visits

The synthetic input is generated in memory: 16,777,216 values and byte
keys (seed 32591), with cancellation, zero, NULL and excluded rows. Both
scalar and four-group sums use the same arrays. The real input is **one**
300,005,790-row SF1000 lineitem partition, not full SF1000. The packer
requires the external Parquet file with the measured SHA-256. The source
Parquet data are not distributed here. Regenerating TPC-H rows does not
guarantee identical Parquet bytes or partitioning. The packer validates the
input schema/ranges and checks
the four group counts and charge sums against a separate DuckDB query.
The driver reads one native manifest line: `stem rows coefficient0 ... coefficient3`
(scale 6 in AF, NF, NO, RF order). `stem.price` is little-endian uint32
cents; `stem.meta` is little-endian uint16: group/filter in bits 0-2,
discount at bit 3, tax at bit 7. This input uses 1,800,034,740 bytes packed.

```bash
# Measured pack/oracle versions: NumPy 2.4.6, PyArrow 24.0.0, DuckDB 1.5.3.
python3 real/prepare.py /path/to/lineitem.1.parquet "$D/packed"
# Set these to devices that you have reserved on the corresponding NUMA nodes.
python3 run.py synthetic "$D/bin" "$D/synth" --gpu "$SYNTH_GPU_UUID"
python3 run.py real "$D/bin" "$D/real" --manifest "$D/packed/manifest.txt" --gpu "$REAL_GPU_UUID"
```

The runner assumes exclusive access supplied by the operator; it does not
reserve a GPU or change clocks. Check `lscpu -e=CPU,CORE,SOCKET,NODE` before
choosing a binding: the 16 consecutive logical CPU IDs must correspond to
distinct physical cores on the intended NUMA node. The worker-ID check does
not prove that topology. Synthetic uses one visible H200 and 16 cores
32-47 on node 0 for both devices; `--first-cpu` and `--node` override the
binding. Real defaults to cores 80-95 on node 1; its CPU binary **checks**
that its 16 workers occupy the requested cores. Supply e.g.
`--first-cpu 32 --node 0` to use 32-47 when those physical cores are reserved.
For direct execution set `DECIMAL_BENCH_FIRST_CPU` to match the binding (default
80). The real GPU driver requires exactly one visible H200.
Use `--device CPU` without `--gpu`, or `--device GPU --gpu UUID` for a
real-only subset. The synthetic driver always runs both. A partial matrix
cannot pass the full-grid analysis.

Synthetic runs indexed/static/static/indexed with batch/seed respectively
0/100003, 0/100019, 1/200017, 1/200029. Each batch shuffles cap and shape
order; batch 1 reverses device order. Real visits are indexed CPU, static
GPU, indexed GPU, static CPU. Each layout/device shuffles caps with its own
seed and alternates which arm goes first at each cap. There are 2 warmup
pairs and 12 measured pairs per setting per visit, hence 24 measured pairs
per synthetic setting and 12 per real setting. The CPU tile is 8192 rows;
each GPU thread visits at most 128. No GPU cap above 128 is inferred.

## Analyze

```bash
python3 analysis/summarize.py --synthetic "$D/synth/timings.csv" \
  --real "$D/real/timings.csv" --check-published-grid --out "$D/summary"
python3 analysis/plot.py "$D/summary/by-cap.csv" "$D/summary/crossover.png"
```

Only measured arms enter `timings.csv`. The check requires the full grid
(100 synthetic and 54 real settings), positive paired times and balanced
AB/BA order. Ratios are wide time / blocked time; IQRs describe the observed
pairs, not confidence intervals. A sustained cap is the first measured cap
with a median ratio of at least 1.05 and at least 80% blocked wins at that
and all larger measured caps in the **same** dataset, device, shape and
layout. An empty threshold is a result. The figure (requires matplotlib)
shows only indexed CPU and static GPU; the two CSVs include both layouts.
GPU events cover scan and finish; the CPU timer covers scan and merge.
Neither measures transfers, allocation, Parquet decoding or SQL execution.

As an independent precision control, the shared TU can also be built directly:

```bash
nvcc -O3 -std=c++17 -arch=sm_90 -ccbin=g++-11 -Xcompiler=-fopenmp,-march=native \
  -Xptxas=-v ../decimal_block_sum.cu -o "$D/precision"
OMP_NUM_THREADS=16 OMP_DYNAMIC=false OMP_PROC_BIND=true OMP_WAIT_POLICY=PASSIVE \
  OMP_PLACES="$(printf '{%s},' {32..46}){47}" CUDA_DEVICE_ORDER=PCI_BUS_ID \
  CUDA_VISIBLE_DEVICES="$SYNTH_GPU_UUID" numactl --physcpubind=32-47 --membind=0 \
  "$D/precision" --adaptive 16777216 12 > "$D/precision.csv"
```

This changes the data pattern with precision (including NULLs, zero and
cancellation); it is not another set of primary cap samples.

## Separate real-data controls

The full-tile control uses the same part00 manifest, but runs three arms at
one cap per device: wide, fixed narrow without runtime splitting, and narrow
with the runtime cap set to 8192 (CPU) or 128 (GPU). Across 12 measured
rounds each possible ordering of the three arms appears twice. The holdout
uses the last part in lexicographic filename order (`lineitem.9.parquet`,
part19), not an additional primary visit. It measures indexed CPU at caps
16, 32, 64, 92, 128, 8192 and static GPU at 9, 64, 92, 128.

```bash
python3 run.py no_split "$D/bin" "$D/no_split" --manifest "$D/packed/manifest.txt" --gpu "$REAL_GPU_UUID"
python3 real/prepare.py /path/to/lineitem.9.parquet "$D/part19" --holdout
python3 run.py holdout "$D/bin" "$D/holdout" --manifest "$D/part19/manifest.txt" --gpu "$REAL_GPU_UUID"
for control in no_split holdout; do
  python3 analysis/controls.py "$control" "$D/$control/timings.csv" "$D/$control/comparisons.csv"
done
```

The full-tile control visits static GPU, indexed CPU, indexed GPU, static CPU,
in that order. The holdout uses only the first two. Both use two warmup
rounds and 12 measured rounds per setting, with seeds distinct from the primary
sweep. Keep their timing files separate when replaying the analysis.
