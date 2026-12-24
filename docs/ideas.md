# Parked ideas

- Permutation p-values for ρp and distance correlation (the hellcor
  Monte-Carlo machinery could be reused).
- Partial correlation with per-pair missing values (refit the covariate basis
  on each pair's complete observations).
- FDR adjustment of p-value matrices (Benjamini–Hochberg on the upper triangle).
- Sparse top-k output for co-expression networks directly from the engine
  (avoid materialising dense blocks).
- f32 storage of outputs and f32 Gram pipelines.
- GPU Gram kernel.
- AVX-512 VPOPCNTDQ for the Kendall bitsets (needs Rust ≥ 1.89): 1.5–2× over
  AVX2 in a stand-alone test.
- Bicor with missing values: median and MAD from the row order, without
  selection per pair.
