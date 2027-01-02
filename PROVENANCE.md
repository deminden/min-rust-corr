# Provenance

This file records, for every source file on the `mit-rewrite` branch, where its
content came from, plus a dated log of the references consulted while writing
the independent (clean-room) modules.

## File classification at the start of the rewrite (v0.2.1, commit 83d9ee4)

| Path | Status | Action |
|---|---|---|
| crates/core/src/{pearson,spearman,kendall,rank,pvalues,upper,lib}.rs | Author-original | Reused / restructured |
| crates/cli/src/main.rs | Author-original | Reused / split |
| crates/py/src/lib.rs, crates/py/pyproject.toml | Author-original | Reused / restructured |
| crates/core/tests/synthetic.rs, scripts/bench_upper.py, examples/*, .github/* | Author-original | Reused |
| crates/core/tests/{investigate_diffs,pvalue_parity_check,qbeta_ref}.R | Author-original (call R packages only) | Basis for fixture generator |
| crates/core/src/bicor.rs | Derived from GPL code (WGCNA port) | Removed unopened; rewritten from published papers |
| crates/core/src/hellcor.rs | Derived from GPL code (HellCor port) | Removed unopened; rewritten from published paper |
| crates/core/src/hellinger/ (6 files) | Derived from GPL code (R nmath port) | Removed unopened; replaced by clean-room Beta functions |
| crates/core/tests/hellcor_compare.R | Re-implements HellCor internals | Removed unopened |
| crates/core/tests/qbeta_against_r.rs, docs/qbeta.md | Tied to the nmath port | Removed unopened |

The quarantined paths were removed with `git rm` by path, without opening,
viewing, diffing or grepping them at any commit.

## Per-file origin (current tree)

"Author-original @ 83d9ee4" = adapted from Denis Demin's own v0.2.1 code;
"new" = written for v0.3.0 without reference to any third-party code;
"clean-room" = written only from the listed published references.

| Path | Origin |
|---|---|
| src/lib.rs, api.rs, api/exec.rs, api/pair.rs, compat.rs, compat/hellcor_alpha.rs | new (compat names from author-original call sites in cli/main.rs and py/lib.rs @ 83d9ee4) |
| src/error.rs, src/options/* | new |
| src/layout/* | new; packed-upper layout idea from author-original upper.rs @ 83d9ee4 |
| src/engine/* | new; masked.rs (0.5): masked sums, own derivation |
| src/simd.rs | new (0.5) |
| src/prep/common.rs | new (0.5) |
| src/stats/interp.rs | new (0.5): piecewise interpolation at Chebyshev nodes (textbook) |
| src/prep/rank.rs | new; replaces author-original rank.rs and the ranker in kendall.rs @ 83d9ee4 |
| src/prep/select.rs, standardize.rs, validity.rs | new (R type-7 quantile definition from R's `quantile` documentation) |
| src/stats/tdist.rs, normal.rs, empirical.rs | ported from author-original pvalues.rs @ 83d9ee4, re-based on own special functions |
| src/stats/special.rs, gamma.rs | clean-room: DLMF 5.11.1 (Stirling series), Lanczos approximation (published g = 7 coefficients), DLMF 8.17.22 continued fraction with modified Lentz, DLMF 8.7.1 / 8.9.2 (incomplete gamma) |
| src/stats/beta.rs | clean-room: DLMF §8.17 (8.17.4 symmetry, 8.17.22), bracketed Newton |
| src/methods/scores.rs | new (0.4); replaces pearson.rs / spearman.rs ported from author-original @ 83d9ee4 (centre + scale; ranks then Pearson); normal scores from Boudt, Cornelissen & Croux (2012) Stat. Comput. 22(2) |
| src/methods/covariates.rs | new (0.4): least-squares residuals via modified Gram–Schmidt (textbook) |
| src/methods/rho.rs, src/prep/logratio.rs | clean-room (0.4): Lovell et al. (2015) PLoS Comput. Biol. 11(3); Erb & Notredame (2016) Theory Biosci. 135; Aitchison clr definition |
| src/methods/chatterjee.rs | clean-room (0.4): Chatterjee (2021) JASA 116(536) / arXiv:1909.10140, eq. (1.2) and the variance estimator of §2 |
| src/methods/dcor.rs | clean-room (0.4): Székely, Rizzo & Bakirov (2007) Ann. Statist. 35(6) (definition); O(n log n) idea from Huo & Székely (2016) Technometrics 58(4), implemented from the identity Σ AB = Σ ab − (2/n) Σ s t + S T/n² and a binary tree over ranks (own derivation; a Fenwick tree until 0.4) |
| src/methods/dcor_gram.rs | new (0.5): the definition written as a dot product of centred distance triangles |
| src/stats/normal.rs `quantile` | clean-room (0.4): P. J. Acklam's published rational approximation to Φ⁻¹ (coefficients from his algorithm description) refined by Halley steps on Φ = erfc/2 |
| src/methods/kendall/* | knight.rs: Knight (1966) JASA 61(314); variance.rs: Kendall, Rank Correlation Methods (tie-corrected var S); bitset.rs and popcount.rs: new (own derivation of S from pair-sign bits); mod.rs: new (replaces author-original kendall.rs and the `kendalls` crate) |
| src/methods/bicor.rs | clean-room: Wilcox (2012) ch. 9; Langfelder & Horvath (2012) JSS 46(11) text/equations; WGCNA `bicor` help page (argument semantics of maxPOutliers, pearsonFallback) |
| src/methods/hellcor/* | clean-room: Geenens & Lafaye de Micheaux (2022) JASA 117(538) / arXiv:1810.10276v4 §5, App. B–C; HellCor help-page argument names (alpha, Kmax, Lmax) |
| tests/*.rs, tests/common | new; compat_v02.rs adapted from author-original synthetic.rs @ 83d9ee4 |
| tests/fixtures/* | numeric outputs of R 4.6.2 (stats::cor, cor.test, qbeta, pbeta, dbeta, rank, qnorm, lm; WGCNA::bicor, bicorAndPvalue; HellCor::HellCor; energy::dcor; XICOR::xicor) generated by tools/make_fixtures.R |
| benches/methods.rs, examples/timing.rs | new |
| src/bin/mincorr/subset.rs | ported from author-original cli/main.rs @ 83d9ee4 (selection logic and messages) |
| src/bin/mincorr/{args,input,naming,run,sinks,timing,main}.rs, output/* | new; legacy naming scheme reproduced from author-original cli/main.rs @ 83d9ee4 |
| tests/cli.rs | new |
| python/src/*, python/mincorr/*, python/tests/*.py | new; v0.2 function names and defaults from author-original py/lib.rs @ 83d9ee4 |
| tools/make_fixtures.R | new, black-box use of public R APIs; structure informed by author-original R scripts |
| examples/gtex/* | author-original @ 83d9ee4, fixed for the new CLI |
| tools/bench_compare.py | adapted from author-original scripts/bench_upper.py @ 83d9ee4 |
| tools/check_file_sizes.sh, .github/workflows/*, deny.toml, clippy.toml, rustfmt.toml | new |
| docs/*, README.md, CHANGELOG.md, CITATION.cff | new |

## Reference log

- 2026-11-24: Phase 0 — quarantine performed. No references consulted.
- 2026-11-24: Phase 1 — base-R fixtures generated (R 4.3.3 from Ubuntu packages). WGCNA and
  HellCor were not installable in the build environment (CRAN/Bioconductor unreachable); their
  fixture sections are skipped and recorded in MANIFEST.json. No package sources were opened.
- 2026-11-25: Phase 3/8 — special functions written from DLMF §5.11, §8.7, §8.9, §8.17 and the
  published Lanczos (g = 7, n = 9) coefficients. No library source consulted.
- 2026-11-25: Phase 6 — Kendall from Knight (1966) and Kendall's tie-corrected variance formula.
- 2026-11-25: Phase 7 — bicor from the definition in Wilcox (2012) / Langfelder & Horvath (2012)
  and the WGCNA `bicor` documentation for `maxPOutliers` / `pearsonFallback`. WGCNA source not
  consulted; maxPOutliers parity unverified (no WGCNA fixtures).
- 2026-11-25: Phase 9 — hellcor from arXiv:1810.10276v4 (HTML version, fetched from arxiv.org
  via a search restricted to arxiv.org). The paper's CV criterion (App. C) differs from the
  rewrite specification's description; both implemented, paper's is default. No HellCor code
  seen. No search result displayed GPL source code at any point.
- 2026-11-26: Fixtures regenerated on the owner's Mac (conda env `r462`: R 4.6.2,
  WGCNA 1.74 and HellCor 1.3 installed from CRAN/Bioconductor), used strictly as
  black boxes. Incident: the package-installation log echoed compiler warnings that
  quoted one error-message line from WGCNA's C sources (a `pthread_join` failure
  message); it contains no algorithmic content and no WGCNA source file was opened.
  Later log checks used patterns that match only R's installer status lines.
- 2026-11-26: bicor `maxPOutliers` scaling (factor 2 on the quantile distance) and the
  hellcor default criterion (normalised leave-one-out) were chosen by comparing outputs
  of candidate implementations with the WGCNA/HellCor fixtures; no source consulted.
- 2026-11-26: Release preparation for 0.3.0: removed the legacy R comparison scripts
  (investigate_diffs.R, pvalue_parity_check.R, qbeta_ref.R) and tools/GTEx_test.sh,
  superseded by tools/make_fixtures.R and the parity tests.
- 2026-11-26: Restructured into a single crate `mincorr` (library + `mincorr` binary behind
  the default `cli` feature); paths in the table above updated. No new references.
- 2026-11-26 (0.3.1): Kendall bitset identity S = |T| − 2·|T ∧ (g_x ⊕ g_y)| derived directly
  from the definition of concordant pairs; Harley–Seal counting was benchmarked and not
  adopted. No external references.
- 2026-11-26 (0.4): Gaussian rank, partial correlation, ρp, ξ and distance correlation written
  from the papers listed in the table above. energy 1.7.12 (CRAN) and XICOR 0.4.1 (CRAN, with
  psych/psychTools) were installed into the Mac `r462` env and used only as black-box oracles in
  tools/make_fixtures.R; no package source was opened. A first attempt to install XICOR through
  conda-forge downgraded the env to R 4.5.3; it was rolled back to R 4.6.2 and the packages were
  installed from CRAN instead. All pre-existing fixtures regenerated bit-identically.
- 2026-12-24 (0.5): performance work only (see docs/benchmarks.md): own reformulations of
  the existing algorithms and textbook numerics (Chebyshev interpolation, Stirling series
  DLMF 5.11.1 for ln B with one large argument). No external source code consulted.
- 2026-12-27 (0.5.1): bug fixes contributed by GitHub user cheezeeerd (pull requests #1–#3:
  `prep/rank.rs`, `prep/standardize.rs`, `bin/mincorr/{prepare,run}.rs` and tests), plus
  follow-ups. Small corrections to existing code; no new algorithms or references.
- 2027-01-02 (0.5.2): bug fixes contributed by GitHub user cheezeeerd (pull requests #4–#8:
  Python wrapper, command-line input/output checks, scaling in `prep/standardize.rs`,
  `methods/{covariates,dcor,rho}.rs` and tests), plus small follow-ups. No new algorithms
  or references.
