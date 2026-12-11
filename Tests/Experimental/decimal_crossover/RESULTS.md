# Decimal SUM: safety and performance of bounded subtotals

A narrow subtotal is safe when the maximum number of terms times their
maximum absolute unscaled value fits in a signed 64-bit integer. Its
performance depends on the workload and the compiled kernel, even when the
arithmetic bound is the same. These measurements are for a standalone
reducer, not end-to-end SQL.

## Q1 charge on real input

On 300,005,790 rows of SF1000 LINEITEM, the indexed CPU implementation first
beat wide accumulation at a cap of 32 terms. Its first sustained gain of at
least 5% was at 64. A second file of 300,011,427 rows gave the same result.
The cap is per private subtotal: it does not change the CUDA block size.

| Rows per subtotal | Indexed CPU: wide / blocked time | Second file | Blocked wins on first file |
| ---: | ---: | ---: | ---: |
| 16 | 0.952x | 0.948x | 0/12 |
| 32 | 1.033x | 1.028x | 12/12 |
| 64 | 1.074x | 1.068x | 12/12 |
| 92 | 1.097x | 1.091x | 12/12 |
| 128 | 1.109x | 1.104x | 12/12 |
| 8192 | 1.100x | 1.092x | 12/12 |

On H200, a win against the indexed implementation did not imply a win over
the fastest wide implementation. At 128 terms, indexed blocked took 2.105 ms
versus 3.872 ms for indexed wide. Static wide took only 1.199 ms. Static
blocked with a runtime cap took 1.388 ms and lost at every cap tested on both
files.

## When no split is needed

If the bound covers the whole CPU tile or GPU lane, a separate kernel can
omit the runtime split logic. The following comparison uses the same first
file, with all six orderings of the three arms represented twice.

| Device and group layout | Cap | Wide (ms) | Fixed narrow (ms) | Runtime-cap narrow (ms) | Wide / fixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| EPYC, indexed | 8192 | 38.122 | 27.022 | 38.001 | 1.410x |
| H200, static | 128 | 1.200 | 0.935 | 1.388 | 1.283x |

The CPU runtime-cap result at 8192 varied between executables: 1.100x in the
cap sweep and 1.004x in the three-arm comparison. The following are
compiler resource counts for that comparison, not measured occupancy.

| H200 group layout | Registers/thread (wide / fixed / runtime) | Stack frame bytes (wide / fixed / runtime) | Spill loads/stores |
| --- | ---: | ---: | ---: |
| Static | 40 / 31 / 64 | 0 / 0 / 0 | 0 / 0 in every arm |
| Indexed | 32 / 32 / 56 | 64 / 32 / 32 | 0 / 0 in every arm |

Varying a runtime cap in one kernel measures the combined cost of its
loop, subtotal merges, and compiled resource footprint. It does not isolate
the cost of an integer add. The fixed control here is **full tile/lane
only**. It says nothing about a kernel compiled specifically for a smaller
cap such as 9, 32 or 64. These results do not establish a planner policy.

## Precision control

For a plain decimal coefficient of precision `p`, the maximum safe number
of same-sign terms is `floor(INT64_MAX / (10^p - 1))`. The actual cap is
the smaller of that limit and the worker's maximum rows. A product requires
a bound on the whole expression and its intermediates.

This separate synthetic test reaches the specified precisions and includes
both signs, NULL and zero. Its four-group key pattern keeps each GPU lane
in one group. All numbers compare the indexed implementations.

| Input precision | CPU cap | CPU wide / blocked | GPU lane cap | GPU wide / blocked |
| ---: | ---: | ---: | ---: | ---: |
| 15 | 8192 | 1.078x | 128 | 1.707x |
| 16 | 922 | 1.096x | 128 | 1.710x |
| 17 | 92 | 1.012x | 92 | 1.618x |
| 18 | 9 | 0.722x | 9 | 1.518x |

## Method

- Equipment: AMD EPYC 9554 (16 pinned physical cores per CPU run), NVIDIA
  H200 NVL, CUDA 13.2 and GCC 11. Clocks were not locked.
- The real input was resident before timing. Each arm computed the charge
  from the packed price, discount and tax and merged four exact sums.
  Parquet decoding, input transfer, SQL planning and the other Q1 aggregates
  were excluded. DuckDB independently checked the source rows and group
  sums for each file. Both files are from the same SF1000 workload. The
  entire SF1000 dataset was not timed in this sweep. Reproducing these
  exact rows requires the matching external Parquet files; the synthetic
  sweep generates its own input.
- The primary real sweep used 12 pairs per setting; the primary synthetic
  sweep used two batches of 12. Cap order was shuffled and arm order
  balanced. Each timed result was checked, including validity and group
  occupancy. Times in milliseconds are arm medians; ratios are medians
  of within-pair ratios. Above 1 favors blocked.
- A sustained win required a median speedup of at least 5% and faster
  blocked execution in at least 80% of pairs at that and every larger
  tested cap in the same configuration. This identifies a measured point,
  not a universal dispatch threshold.

See [reproduction instructions](README.md) for the datasets, build flags,
timing commands and paired analysis.
