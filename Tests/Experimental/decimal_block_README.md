# Experimental blocked decimal SUM

Choose the protocol that matches your question:

- [Adaptive crossover](decimal_crossover/README.md): vary the cap on a
  private subtotal, using generated inputs or selected real SF1000 files.
  The synthetic runs need no external data. See the [results](decimal_crossover/RESULTS.md).
- **Fixed full-data run** (below): compare fixed narrow subtotals with wide
  accumulation across the entire SF1000 LINEITEM table. This is not the
  adaptive cap sweep that produced the linked results.

This is a standalone CPU/CUDA reducer plus a separate SQL control. It does not
install an operator in HeavyDB, change an existing flag, or change a stored or
wire format. The SQL control uses a disposable server started with
`--enable-scalable-decimal-ops=true`. Its product sums are real server queries;
its two-stage SQL plan is not the CUDA or OpenMP implementation.

## Arithmetic contract

Use a signed 64-bit partial only if a producer proves an upper bound on the
absolute unscaled summand **and** a bound on the number of rows contributing to
that partial. For a DECIMAL(15,s) term, 9,223 terms fit even if all have the
same sign. The CPU uses at most 8,192 rows per tile; each CUDA thread uses at
most 128. Widen each private partial before combining it with another. With at
most 2^64-1 rows of magnitude below 10^15 the exact result fits signed 128
bits even before cancellation. Check the requested decimal precision once at
the end, keeping group occupancy separate from non-NULL presence. The boundary
tests check narrow-output overflow and a prefix larger than int64 that cancels
back to a representable value. This is arithmetic cancellation, not query
interruption or watchdog testing.

A product of arbitrary DECIMAL(15,2) operands does **not** inherit this bound.
The SF1000 loader verifies scale, encoding range, and non-NULL inputs before
packing price in cents and the two percentage coefficients. The bound on
`price_cents * (100-discount) * (100+tax)` follows from those ranges. An engine
implementation would have to prove an equivalent bound from trustworthy input
properties or use the existing wide path. Observations on one database or the
presence of the scalable-decimal switch are not such a proof.

## Reproduction

Use a C++17 GCC/OpenMP host compiler, an SM90 CUDA toolchain with device
`__int128` support, NumPy, PyArrow and DuckDB. Run without Python `-O`. Use a
new output directory, and reserve about 36 GB each of scratch disk, host RAM
and device RAM plus headroom. The source Parquet files are read-only and not
distributed here. Recreating a TPC-H dataset does not guarantee the same
Parquet files, partitioning or SHA-256 digests.

```sh
cd Tests/Experimental
python decimal_block_sf.py /path/to/sf1000/parquet/lineitem /scratch/packed --workers 8
python decimal_block_oracle.py /path/to/sf1000/parquet/lineitem /scratch/packed/oracle.json
CUDA_VISIBLE_DEVICES=0 python decimal_block_run.py /scratch/packed/manifest.txt /scratch/timings \
    --nvcc /usr/local/cuda/bin/nvcc --ccbin /usr/bin/g++-11 --cpus 32-47 --synthetic-cpus 32-39
```

Select available physical cores on the GPU-local NUMA node. The runner builds
both indexed and static four-group layouts. For each layout it tests empty,
all-NULL, absent and present-zero groups, signed limits and cross-tile
cancellation; it then measures synthetic quantities and charges and the actual
SF1000 charge expression. Every sample checks the exact integer and validity
state. Each SF pair scans all 5,999,989,709 rows. CUDA uses 366,211 blocks of
128 threads then a second kernel for the four final groups. OpenMP distributes
732,421 tiles across the pinned team. Both variants perform both reduction
stages, including the final wide merge. Timings are paired in alternating
order, after two warmups of each variant per device. The GPU uses CUDA events;
host timing uses a monotonic clock. Final output validation is outside both.

The packed SF1000 input is six bytes per source row: four price bytes and two
metadata bytes encoding the Q1 filter decision, group, discount, and tax. The
timed scan computes the product, applies the encoded selection, and reduces
four groups; it does not time decoding Parquet, computing the date/key encoding,
host-device transfers, other Q1 outputs, planning, or export. No multi-GPU
timing or throughput claim about HeavyDB's production 256-bit product state.
The reference SQL reads the original columns from all Parquet files and checks
per-group counts and scaled totals independently.

The optional SQL probe is separate from the reported crossover results.
Call `decimal_block_sql.run(client, session_id)` with the
generated HeavyDB Thrift client on a fresh test database with one visible GPU,
CPU retries disabled, scalable decimals enabled in both server and planner, and
result reuse off. Use a dedicated session and disposable database: the probe
creates `blocksum_lab` and changes session execution mode. Close that session
and discard the database after the probe. The 512-row SQL tiles rely
on the fixture's unique sequential IDs and its checked term bound; do not use
that rewrite on nonunique IDs. The timed SQL A/B reads the same precomputed
coefficient column, with a genuine three-factor decimal query as a separate
correctness control. This comparison includes the additional GROUP BY and its
materialization; it is not a measurement of the cost of an integer addition.
