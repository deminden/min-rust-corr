# Changelog

## 0.5.2 — 2027-01-02

A second bug-fix release, again thanks to [@cheezeeerd](https://github.com/cheezeeerd),
who found, fixed and tested all of the problems below
([#4](https://github.com/deminden/min-rust-corr/pull/4), [#5](https://github.com/deminden/min-rust-corr/pull/5), [#6](https://github.com/deminden/min-rust-corr/pull/6), [#7](https://github.com/deminden/min-rust-corr/pull/7), [#8](https://github.com/deminden/min-rust-corr/pull/8)).

### Fixed

- Python: `corr_frame` matches the samples of `other` and of pandas `covariates`
  by label. Before, they were matched by position, so tables with differently
  ordered columns gave wrong correlations without a warning (#4).
- Python: fields of packed NumPy records (values at unaligned addresses) were
  read incorrectly and gave wrong correlations (#8).
- Partial correlation ignored covariates with very large or very small values
  (around 1e±200), and distance correlation returned NaN for such rows. Both are
  now independent of the units. Pearson handles the ends of the floating-point
  range, and proportionality without clr very large offsets (#7).
- Command line: an output file that is also an input (matrix, covariates, row
  lists) or the other output is refused instead of overwritten. This could happen
  through the derived p-value file name. `--legacy-tar` no longer reuses fixed
  temporary file names (#5).
- Command line: damaged `.tar.gz` / `.tgz` input is reported instead of used (#6).
  Archives made on macOS, which contain extra `._` entries, can now be read.

### Changed

- Python: `corr_frame` raises `ValueError` when the sample labels of the two tables
  differ or are not unique. To match by position, give both tables the same
  columns first, e.g. `other.set_axis(df.columns, axis=1)`.
- Command line: an archive with more than one table is an error; before, the first
  one was used silently.
- Dependencies updated to the latest stable releases.

If you used `corr_frame` with two tables, or with pandas covariates, whose samples
were in different orders, or passed fields of packed NumPy records, recompute
those results. Other results agree with 0.5.1 up to rounding.

## 0.5.1 — 2026-12-27

A bug-fix release. Thanks to [@cheezeeerd](https://github.com/cheezeeerd), who
found, fixed and tested the first four problems below
([#1](https://github.com/deminden/min-rust-corr/pull/1),
[#2](https://github.com/deminden/min-rust-corr/pull/2),
[#3](https://github.com/deminden/min-rust-corr/pull/3)).

### Fixed

- Chatterjee's ξ: `0.0` and `-0.0` are now ordered by observation like any other
  tie. Before, rows containing both (rounding small negative numbers produces
  `-0.0`) could give a different ξ, by up to 0.25 in a test with rounded data (#1).
- Pearson correlation of values with a very large common offset, such as
  timestamps or numbers near 2⁵², lost accuracy when centring; r could be 0.96
  instead of 1 (#2).
- Command line: a sample name that occurs more than once in the `--covariates`
  file is now an error. Before, the last column was used silently (#3).
- Command line: input rejected by validation no longer overwrites existing output
  files (#3).
- Partial correlation had the same loss of accuracy for covariates with a very
  large offset, which could change the result substantially.

### Changed

- Command line: an output path that cannot be used is reported before the
  computation starts.

If you used ξ on data containing both `0.0` and `-0.0`, or Pearson or partial
correlation on values with very large offsets, recompute those results. Other
results agree with 0.5.0 up to rounding.

## 0.5.0 — 2026-12-24

A performance release: same methods, options and results, less time.

### Changed

- Every method is faster. Single-thread speed-ups over 0.4.0 on an Apple M5:
  p-values for Pearson-type methods up to 11×, Pearson with missing values 6×,
  ξ 6×, Kendall 1.6–5.5×, distance correlation 1.2–4.8×, Hellinger 4.7×, Gaussian
  rank 1.7–3.4×, plain Pearson / Spearman / bicor 1.2–1.4×. Details and the
  individual steps: `docs/benchmarks.md`.
- Correlations agree with 0.4.0 to ≤ 6e-14 on the benchmark data and are
  bit-identical for most methods; output stays independent of the thread count.
- Distance correlation with up to 160 complete observations and at least 32 rows
  is a matrix product of centred distance triangles (up to 512 MiB of memory).
- Runtime dispatch on x86-64 now also uses AVX2 (`src/simd.rs`, the only module
  with `unsafe` code).
- Dependencies updated to the latest stable releases.

### Breaking (only for custom methods built on the engine traits)

- `PairKernel::prepare` and `eval_gathered` take values with their sort order
  (`prep::rank::Sorted`), as do the ranking functions in `prep::rank`.
- `GramEngine::new` takes a `with_p` flag; `Engine` has a new `task_rows`,
  `PairKernel` a new `eval_block`, and `RowTransform` new `width`, `t_obs`,
  `uses_order`, `transform_sorted` and `is_pearson` (all with defaults).

`Correlator`, the command line and the Python package are unchanged.

### Fixed

- t-test p-values lost digits to cancellation in ln B(a, ½) for large n
  (relative error up to 6e-11 at n = 5000, now below 5e-12).
- The benchmark page listed hellcor times taken with a faster, non-default order
  selection; it now shows the default.

## 0.4.0 — 2026-11-26

### Added

- Gaussian-rank correlation (`gaussian_rank`): Pearson on normal scores
  Φ⁻¹(R/(n+1)), with t-test p-values.
- Partial (covariate-adjusted) correlation for Pearson, Spearman and Gaussian
  rank: `Correlator::covariates`, CLI `--covariates FILE` (columns matched by
  sample name), Python `covariates=`. P-values use n − 2 − k degrees of freedom.
- Proportionality ρp (`rho`) for compositional data with clr transform and
  `pseudocount`; `mincorr::log_clr` for whole-table preprocessing.
- Chatterjee's ξ (`xi`), asymmetric (cell (i, j) = ξ(row i → row j)) or
  symmetrised, with tie-aware asymptotic p-values; matches `XICOR::xicor`.
- Distance correlation (`dcor`) in O(n log n) per pair; matches `energy::dcor`.
- `stats::normal::quantile` (inverse normal CDF).
- CLI `--pseudocount`, `--no-clr`, `--xi-symmetric`; the edge list omits the
  diagonal of asymmetric statistics.

### Changed

- `RowTransform` gained `combine` and `pvalue` (with defaults) and
  `PairKernel`/`Engine` gained `symmetric`; layouts compute every cell for
  asymmetric statistics and `upper` rejects them.
- `Method` has new variants; `MethodSettings` new fields.
- Pearson and Spearman share one score-based transform (`methods::scores`);
  results are unchanged.

## 0.3.1 — 2026-11-26

### Performance

- Kendall: new pair-sign bitset kernel, S = |T| − 2·|T ∧ (g_x ⊕ g_y)|, one
  popcount per word for tie-free rows (two when both rows have ties) instead
  of four, and half the memory for tie-free rows.
- Kendall: the bitset path now covers any sample size whose bitsets fit a
  512 MiB budget (was n ≤ 128); Knight's algorithm remains the fallback.
- Kendall: bit counting is dispatched at runtime to the POPCNT instruction on
  x86-64 CPUs that have it (portable builds could not assume it). This is the
  crate's only `unsafe` code, isolated in `methods/kendall/popcount.rs`.
- Result: 2000 × 600 Kendall 33.2 s → 2.0 s and 3000 × 77 0.42 s → 0.16 s on
  2 threads; results are bit-identical.

### Changed

- `PairKernel::shared` also receives the number of rows to prepare.

## 0.3.0 — 2026-11-26

Complete rewrite under the MIT licence. bicor, hellcor and the Beta-distribution
functions are new independent implementations written from the published
literature (see PROVENANCE.md); Pearson, Spearman and Kendall are restructured
from the author's own code.

### Added

- `Correlator` builder API: `full`, `cross`, `upper`, `pair`, streaming
  `full_blocks` / `cross_blocks` (optional `triangle_cache`), `NanPolicy`
  (also parsed from strings), `PvalueSpec::auto`, `Method::with_settings`.
- `CorrError` / `Result` everywhere: no panics on user data.
- CLI: `-o/--output`, `--format tsv|tsv.gz|npy|edges`, `--legacy-tar`,
  `--nan-policy`, `--delimiter`, `--na-strings`, `--sort-rows`, `--digits`,
  `--block-rows`, `--threads`, `--quiet`, `--memory-limit-gb`, hellcor
  `--alpha/--kmax/--lmax`, bicor `--max-p-outliers`, edge filters
  `--min-abs-r/--max-p/--top-k`; CSV input; streaming output with bounded memory.
- Python: `mincorr.corr()`, `mincorr.pair()`, `mincorr.frames.corr_frame()`
  (pandas), type stubs; accepts float32, Fortran-ordered and strided arrays.
- `HellcorCriterion` (normalised leave-one-out by default, matching HellCor; the paper's MISE criterion as an option).
- Reference fixtures from R, property tests, CI on three OSes, cargo-deny.
- Release workflow: prebuilt `mincorr` binaries for Linux (static), macOS and
  Windows and Python wheels attached to GitHub Releases; automated crates.io
  and (optional) PyPI publishing.

### Changed (breaking)

- Licence: GPL-2.0-or-later → MIT.
- CLI row order now follows the input file (`--sort-rows` restores v0.2's
  alphabetical order); random subsets keep input order too.
- CLI default output is `<base>_<method>_correlations.tsv.gz` (+ `_pvalues`)
  instead of a single-file `.tar.gz`; use `--legacy-tar` for the old layout.
  Gzip output is written as concatenated gzip members (read transparently by
  gzip/zcat, R, pandas and Python's gzip module).
- Messages go to stderr; stdout carries only requested data.
- One crate: the library and the `mincorr` binary ship together in `mincorr`
  (binary behind the default `cli` feature); the separate `mincorr-cli`
  package and binary name are gone.
- Unparsable input cells are errors (with line and column) instead of silent
  NaN; ragged rows and duplicate IDs are errors.
- Missing values: one policy for all methods, default pairwise-complete
  (v0.2 differed per method and Spearman could panic). P-values use the
  per-pair effective sample size.
- Diagonal: exactly 1 for valid rows and NaN for degenerate rows in every
  layout; diagonal p-values are NaN (v0.2: 0.0).
- Hellcor Monte-Carlo p-values use one ChaCha8 stream per replicate; they are
  not bit-reproducible against v0.2. `--subset-size` sampling uses a different
  generator, so the selected rows differ from v0.2 for the same seed.
- v0.2 Rust function names (`mincorr::pearson::correlation_matrix`, …) are
  deprecated wrappers returning NaN-filled outputs on invalid input.
- Python: the PyPI distribution is now `mincorr` (was `mincorrpy`; the
  import name `mincorr` is unchanged); Python ≥ 3.9 (abi3 wheels).

### Removed

- `kendalls` and `statrs` dependencies; `.cargo/config.toml` (no more forced
  `target-cpu=native`); debug-file output and `HELLCOR_DEBUG_PAIR`.

### Performance

- Kendall: pair-sign bitsets (n ≤ 128) / allocation-free Knight merge sort.
- Hellcor: O(n² + n·K·L) per pair with per-n tables (was O(n²·K·L + n·K²·L²)).
- Gram methods: parallel blocked matrix products, upper triangle only.
