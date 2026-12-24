# Benchmarks

Measured with `cargo run --release -p mincorr --example timing -- <method> <rows> <cols>`
(correlation only, no I/O, default portable build, no BLAS) on a **2-vCPU cloud VM
(Intel Xeon @ 2.10 GHz)**. The v0.2.1 figures are copied from the old README and were
measured on an **AMD Ryzen 9 7950X3D with 16 threads**, so the comparison is
conservative: the new numbers use 8× fewer threads on a slower core.

Run `cargo bench -p mincorr` (Criterion) or `tools/bench_compare.py` (Python,
end to end) to reproduce on your hardware.

## Current release (2 threads, Xeon 2.1 GHz)

| Method | 500 × 77 | 3000 × 77 | 2000 × 600 |
|---|---|---|---|
| pearson | 0.005 s | 0.055 s | 0.077 s |
| spearman | 0.003 s | 0.057 s | 0.092 s |
| bicor | 0.002 s | 0.062 s | 0.078 s |
| kendall | 0.013 s | 0.159 s | 1.983 s |
| hellcor | 2.701 s | — | — |

Hellcor, 2950 × 77 (the v0.2.1 benchmark size): **102.9 s** on 2 threads.

## Against v0.2.1 (GTEx bladder, 2950 genes × 77 samples)

| Method | v0.2.1, 16 threads (7950X3D) | v0.3.0, 2 threads (Xeon 2.1 GHz) | Thread-seconds ratio |
|---|---|---|---|
| Pearson | 0.16 s | 0.055 s (3000 × 77) | ≈ 23× |
| Spearman | 0.15 s | 0.057 s (3000 × 77) | ≈ 21× |
| Kendall | 1.7 s | 0.16 s (3000 × 77) | ≈ 85× |
| Bicor | 0.070 s | 0.062 s (3000 × 77) | ≈ 9× |
| Hellcor | 1575 s | 102.9 s (2950 × 77) | ≈ 122× |

Thread-seconds ratio = (v0.2.1 time × 16) / (v0.3.0 time × 2); it ignores the
faster cores of the 7950X3D, so per-core speed-ups are larger. Hellcor exceeds the
≥ 50× target; Kendall exceeds the ≥ 3× target.

## CLI end to end

10 000 × 77 input → 10 000 × 10 000 Pearson matrix written as `.tsv.gz`
(1.4 GB compressed): 12.5 s on 2 threads, **peak RSS 89 MB** (input 6 MB, one
48 MB block, the transformed matrix and I/O buffers). The whole matrix would be
800 MB as f64 and v0.2.1 additionally buffered the full text in memory.

## Kendall kernel (0.3.1)

Kendall's S per pair of rows, µs, single thread, n random ranks without ties
(same Xeon VM). "Bitset" is the pair-sign bitset kernel (one popcount per
word: S = |T| − 2·|T ∧ (g_x ⊕ g_y)|); "portable" uses `count_ones` without
hardware POPCNT, "POPCNT" the runtime-dispatched version used by default on
x86-64 CPUs that have it. Knight is the O(n log n) merge-sort algorithm.

| n | 0.3.0 bitset (4 popcounts/word) | bitset, portable | bitset, POPCNT | Knight |
|---|---|---|---|---|
| 77 | 0.146 | 0.038 | 0.016 | 2.83 |
| 300 | 2.05 | 0.546 | 0.245 | 13.7 |
| 600 | 8.32 | 2.50 | 0.961 | 28.9 |
| 1000 | 24.0 | 9.53 | 3.30 | 50.4 |
| 2000 | 99.2 | 36.7 | 22.0 | 105 |

The bitset kernel wins at every n measured, so it is used whenever the
bitsets of all rows fit in 512 MiB (two bitsets of n(n−1)/2 bits per row in
the worst case: e.g. ~12 000 rows at n = 600, ~500 rows at n = 2000); larger
inputs fall back to Knight. End to end, 2000 × 600 went from 33.2 s (0.3.0)
to 2.0 s on 2 threads.

## Remaining slow spot

Analytic p-values cost more than the matrix product itself for Pearson-type
methods (incomplete-beta evaluation per pair).

## Methods added in 0.4

2000 × 600 random uniform matrix, full layout, 2 threads (same Xeon VM),
`cargo run --release --example timing -- <method> 2000 600`.

| Method | Time | Cost per pair |
|---|---|---|
| pearson (reference) | 0.10 s | matrix product |
| gaussian_rank | 0.23 s | matrix product (+ ranking and Φ⁻¹ per row) |
| rho | 0.15 s | matrix product |
| xi | 1.38 s (1.43 s with p-values) | O(n): one pass over the x order |
| dcor | 12.1 s | O(n log n) Fenwick-tree pass (~6 µs at n = 600) |

A direct O(n²) distance-matrix evaluation (as in `energy::dcor`) would need
about n²/2 = 180 000 products per pair at n = 600, versus ~4 n log₂ n for the
Fenwick pass.

(0.4.0 figures; see the next section for the current kernels.)

## Optimisation rounds after 0.4.0

Each step was kept only if it saved at least 2 % of the run time of some
correlation against the step before. Time saved, single thread, `full()` on
synthetic data (rows × observations), old and new binaries run alternately; Apple M5
unless marked Xeon.

| # | Step | Case | Time saved |
|---|---|---|---|
| 1 | tabulated t-test p-values | pearson + p, 1000 × 77 | 90 % |
| 2 | tabulated normal tail | kendall + p, 1500 × 77 | 74 % |
| 3 | more rows per matrix-product task | pearson, 2000 × 600 | 14 % |
| 4 | no per-cell dispatch for complete rows | pearson, 3000 × 77 | 18 % |
| 5 | parallel recursive mirroring | rho, 2000 × 77 | 4 % (19 % on all threads) |
| 6 | sorting packed 64-bit keys | spearman, 200 × 200, missing values | 25 % |
| 7 | normal scores once per half-rank | gaussian_rank, 1500 × 600 | 71 % |
| 8 | bitsets from rank-ordered masks | kendall, 500 × 600 | 40 % (Xeon) |
| 9 | cache-sized blocks of pairs | kendall + p, 1500 × 77 | 9 % |
| 10 | z-scores only for p-values | kendall, 1500 × 77 | 13 % |
| 11 | AVX2 bit counting | kendall, 500 × 600 | 18 % (Xeon) |
| 12 | 16 y rows per pass over the x order | xi, 400 × 600 | 79 % |
| 13 | branch-free rank tree | dcor, 200 × 600 | 14 % |
| 14 | matrix product for n ≤ 160 | dcor, 400 × 77 | 67 % |
| 15 | order selection, 8 observations at a time | hellcor, 80 × 77 | 68 % |
| 16 | whole-lane arithmetic in that sweep | hellcor, 80 × 77 | 21 % |
| 17 | coefficients by matrix product | hellcor (MISE), 80 × 77 | 25 % |
| 18 | early-stopping neighbour search | hellcor, 20 × 600 | 32 % |
| 19 | masked sums | pearson, 400 × 200, missing values | 83 % |
| 20 | row orders reused for every pair | spearman, 200 × 200, missing values | 47 % |

All steps together (single thread, ms):

| Case | M5, 0.4.0 | M5, now | Xeon, 0.4.0 | Xeon, now |
|---|---|---|---|---|
| pearson 3000 × 77 | 23.6 | 16.7 | 83.7 | 72.2 |
| pearson + p 1000 × 77 | 59.4 | 5.6 | 124.6 | 19.0 |
| pearson, 3 % missing, 400 × 200 | 88.9 | 14.2 | 152.7 | 28.1 |
| spearman 1500 × 600 | 44.2 | 36.6 | 112.1 | 79.5 |
| bicor 3000 × 77 | 25.5 | 18.8 | 90.6 | 73.5 |
| gaussian_rank 1500 × 600 | 130.2 | 38.2 | 312.7 | 84.2 |
| rho 2000 × 77 | 13.5 | 11.7 | 35.3 | 30.9 |
| kendall 500 × 600 | 156.7 | 56.8 | 358.6 | 138.0 |
| kendall + p 1500 × 77 | 105.7 | 19.1 | 239.6 | 65.1 |
| xi 400 × 600 | 44.2 | 7.6 | 87.1 | 16.8 |
| dcor 400 × 77 | 76.9 | 16.1 | 109.2 | 28.0 |
| dcor 200 × 600 | 153.1 | 125.4 | 257.0 | 221.1 |
| hellcor 80 × 77 | 559.0 | 119.6 | 1023.6 | 286.0 |

Not improved: bicor with missing values, and Kendall for samples too large for the
bitsets (Knight's algorithm).
