//! Pairwise-kernel engine: rows prepared once in parallel, kernel evaluated
//! per pair with per-thread scratch; rows with missing values take the
//! gathered slow path.

use super::dispatch::{Grid, RowState, row_states};
use super::{Engine, PairKernel, PairStat, TILE_COLS, clamp_corr};
use crate::error::Result;
use crate::options::NanPolicy;
use crate::prep::standardize::all_equal;
use crate::prep::validity::{gather_common, gather_finite, to_contiguous};
use ndarray::ArrayView2;
use rayon::prelude::*;
use std::ops::Range;

/// One input matrix after preparation.
pub struct PairSide<'a, P> {
    data: ArrayView2<'a, f64>,
    prep: Vec<Option<P>>,
    state: Vec<RowState>,
}

impl<'a, P: Send + Sync> PairSide<'a, P> {
    /// Prepare every row of `data` in parallel.
    pub fn build<K>(k: &K, sh: &K::Shared, data: ArrayView2<'a, f64>, policy: NanPolicy) -> Result<Self>
    where
        K: PairKernel<Prepared = P>,
    {
        let mut state = row_states(data, policy)?;
        let m = data.ncols();
        let prep: Vec<Option<P>> = state
            .par_iter_mut()
            .enumerate()
            .map_init(
                || (k.scratch(m), Vec::new()),
                |(s, buf), (i, st)| {
                    let row = data.row(i);
                    match *st {
                        RowState::Dead => None,
                        RowState::Clean => {
                            let p = k.prepare(to_contiguous(row, buf), sh, s);
                            if p.is_none() {
                                *st = RowState::Dead;
                            }
                            p
                        }
                        RowState::Missing => {
                            gather_finite(row, buf);
                            if buf.len() < 2 || all_equal(buf) {
                                *st = RowState::Dead;
                            }
                            None
                        }
                    }
                },
            )
            .collect();
        Ok(Self { data, prep, state })
    }
}

/// Pairwise engine over one (symmetric) or two (cross) sides.
pub struct PairEngine<'a, K: PairKernel> {
    k: &'a K,
    sh: &'a K::Shared,
    a: PairSide<'a, K::Prepared>,
    b: Option<PairSide<'a, K::Prepared>>,
    n_obs: usize,
}

/// Per-thread scratch of the pairwise engine.
pub struct PairScratch<S> {
    inner: S,
    gx: Vec<f64>,
    gy: Vec<f64>,
    block: Vec<PairStat>,
}

impl<'a, K: PairKernel> PairEngine<'a, K> {
    /// Build a symmetric (`b = None`) or cross engine.
    pub fn new(
        k: &'a K,
        sh: &'a K::Shared,
        a: PairSide<'a, K::Prepared>,
        b: Option<PairSide<'a, K::Prepared>>,
    ) -> Self {
        let n_obs = a.data.ncols();
        Self { k, sh, a, b, n_obs }
    }

    fn side_b(&self) -> &PairSide<'a, K::Prepared> {
        self.b.as_ref().unwrap_or(&self.a)
    }

    /// Evaluate a rectangle of pairs into `s.block`; false when some row is
    /// incomplete or degenerate, so that cells must be evaluated singly.
    fn block(&self, rows: Range<usize>, cols: Range<usize>, s: &mut PairScratch<K::Scratch>) -> bool {
        let a: Option<Vec<_>> = self.a.prep[rows].iter().map(Option::as_ref).collect();
        let b: Option<Vec<_>> = self.side_b().prep[cols].iter().map(Option::as_ref).collect();
        let (Some(a), Some(b)) = (a, b) else { return false };
        s.block.resize(a.len() * b.len(), PairStat::nan(0));
        self.k.eval_block(&a, &b, self.sh, &mut s.inner, &mut s.block);
        true
    }

    fn pair(&self, i: usize, j: usize, s: &mut PairScratch<K::Scratch>) -> PairStat {
        let b = self.side_b();
        match (&self.a.prep[i], &b.prep[j]) {
            (Some(pa), Some(pb)) => self.k.eval(pa, pb, self.sh, &mut s.inner),
            _ => {
                gather_common(self.a.data.row(i), b.data.row(j), &mut s.gx, &mut s.gy);
                self.k.eval_gathered(&s.gx, &s.gy, self.sh, &mut s.inner)
            }
        }
    }
}

/// Reported correlation of a statistic.
#[inline]
fn value(st: &PairStat) -> f64 {
    if st.value.is_nan() { st.value } else { clamp_corr(st.value) }
}

impl<K: PairKernel> Engine for PairEngine<'_, K> {
    type Scratch = PairScratch<K::Scratch>;

    fn scratch(&self) -> Self::Scratch {
        PairScratch { inner: self.k.scratch(self.n_obs), gx: vec![], gy: vec![], block: vec![] }
    }

    fn n_cols(&self) -> usize {
        self.side_b().state.len()
    }

    fn symmetric(&self) -> bool {
        self.k.symmetric()
    }

    fn fill(
        &self,
        rows: Range<usize>,
        out: &mut [f64],
        mut pout: Option<&mut [f64]>,
        upper_only: bool,
        s: &mut Self::Scratch,
    ) {
        let b = self.side_b();
        let want_p = pout.is_some();
        let upper = upper_only && self.k.symmetric();
        let grid = Grid { sym: self.b.is_none(), a: &self.a.state, b: &b.state, upper };
        let first = if upper && grid.sym { rows.start } else { 0 };
        let nb = self.n_cols();
        for j0 in (first..nb).step_by(TILE_COLS) {
            let cols = j0..(j0 + TILE_COLS).min(nb);
            // Tiles crossing the diagonal have cells that need no evaluation.
            // The part of the diagonal inside this tile.
            let diag = if grid.sym { rows.start.max(j0)..rows.end.min(cols.end) } else { 0..0 };
            if (diag.is_empty() || !upper) && self.block(rows.clone(), cols.clone(), s) {
                for (k, stats) in s.block.chunks_exact(cols.len()).enumerate() {
                    let cells = k * nb + cols.start..k * nb + cols.end;
                    out[cells.clone()].iter_mut().zip(stats).for_each(|(o, st)| *o = value(st));
                    if let Some(p) = pout.as_deref_mut() {
                        p[cells].iter_mut().zip(stats).for_each(|(p, st)| *p = self.k.pvalue(st, self.sh));
                    }
                }
                for i in diag {
                    let cell = (i - rows.start) * nb + i;
                    out[cell] = 1.0;
                    if let Some(p) = pout.as_deref_mut() {
                        p[cell] = f64::NAN;
                    }
                }
                continue;
            }
            grid.fill(rows.clone(), cols, out, pout.as_deref_mut(), |i, j, _, _| {
                let st = self.pair(i, j, s);
                (value(&st), if want_p { self.k.pvalue(&st, self.sh) } else { f64::NAN })
            });
        }
    }
}
