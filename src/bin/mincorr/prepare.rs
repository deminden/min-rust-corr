//! Whole-table preparation before rows are selected: the clr transform of
//! ρp (whose reference uses every feature) and covariate loading.

use crate::args::Cli;
use crate::input::{Matrix, read_matrix};
use anyhow::{Context, Result, bail};
use mincorr::prep::logratio::log_clr;
use mincorr::{Correlator, Method, ProportionalityParams};
use ndarray::Array2;
use std::collections::HashMap;

/// Apply the clr transform to the whole table for ρp (then turn it off in
/// the method) and attach covariates.
pub fn prepare(mut corr: Correlator, m: &mut Matrix, cli: &Cli) -> Result<Correlator> {
    if let Method::Proportionality(p) = corr.method().clone() {
        if p.clr {
            m.data = log_clr(&[m.data.view()], p.pseudocount).into_iter().next().context("clr")?;
            corr = corr.method_replaced(Method::Proportionality(ProportionalityParams { clr: false, ..p }));
        }
    }
    if let Some(path) = &cli.covariates {
        let c = read_matrix(path, &cli.input_opts).with_context(|| format!("reading {}", path.display()))?;
        corr = corr.covariates(align(&c, &m.col_ids)?);
    }
    Ok(corr)
}

/// Covariate values with columns reordered to the data's sample order.
fn align(c: &Matrix, samples: &[String]) -> Result<Array2<f64>> {
    // Mark ambiguous names, but keep ignoring extra columns the input never uses.
    let mut pos = HashMap::with_capacity(c.col_ids.len());
    for (j, s) in c.col_ids.iter().enumerate() {
        pos.entry(s.as_str()).and_modify(|slot| *slot = None).or_insert(Some(j));
    }
    let mut out = Array2::zeros((c.row_ids.len(), samples.len()));
    for (k, s) in samples.iter().enumerate() {
        let j = match pos.get(s.as_str()) {
            Some(&Some(j)) => j,
            Some(None) => bail!("sample '{s}' appears more than once in the covariate file"),
            None => bail!("sample '{s}' is missing from the covariate file"),
        };
        out.column_mut(k).assign(&c.data.column(j));
    }
    Ok(out)
}
