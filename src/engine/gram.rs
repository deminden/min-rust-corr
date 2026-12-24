//! Gram engine: Z = transform(rows), corr = Z_a · Z_bᵀ computed in row
//! blocks with a matrix-product kernel, plus the per-pair slow path for
//! rows with missing values (which reuses the method's transform).

use super::dispatch::{Cell, Grid, RowState, row_states};
use super::masked::MaskedRow;
use super::{Engine, RowTransform, TASK_ROWS, clamp_corr};
use crate::error::Result;
use crate::options::NanPolicy;
use crate::prep::RowStatus;
use crate::prep::common::{Common, RowOrders};
use crate::prep::validity::{gather_finite, to_contiguous};
use crate::stats::tdist::CorrTTable;
use ndarray::linalg::general_mat_mul;
use ndarray::{Array2, ArrayView2, ArrayViewMut2, Axis, s};
use rayon::prelude::*;
use std::ops::Range;

/// One input matrix after transformation.
pub struct GramSide<'a> {
    data: ArrayView2<'a, f64>,
    z: Array2<f64>,
    sq: Vec<f64>,
    state: Vec<RowState>,
    /// Every row is complete and non-degenerate.
    all_clean: bool,
    /// Rows for masked sums (Pearson with missing values only).
    masked: Vec<Option<MaskedRow>>,
}

impl<'a> GramSide<'a> {
    /// Transform every row of `data` in parallel.
    pub fn build<T: RowTransform>(t: &T, data: ArrayView2<'a, f64>, policy: NanPolicy) -> Result<Self> {
        let mut state = row_states(data, policy)?;
        let m = data.ncols();
        let mut z = Array2::<f64>::zeros((data.nrows(), t.width(m)));
        z.axis_iter_mut(Axis(0)).into_par_iter().zip(state.par_iter_mut()).enumerate().for_each_init(
            || (T::Scratch::default(), Vec::new(), Vec::new()),
            |(s, buf, tmp), (i, (mut zrow, st))| {
                let row = data.row(i);
                let ok = match *st {
                    RowState::Dead => true,
                    RowState::Clean => match zrow.as_slice_mut() {
                        Some(out) => t.transform(to_contiguous(row, buf), out, s) == RowStatus::Ok,
                        None => false,
                    },
                    RowState::Missing => {
                        gather_finite(row, buf);
                        tmp.resize(t.width(buf.len()), 0.0);
                        t.transform(buf, tmp, s) == RowStatus::Ok
                    }
                };
                if !ok {
                    *st = RowState::Dead;
                    zrow.fill(0.0);
                }
            },
        );
        let sq = z.rows().into_iter().map(|r| r.dot(&r)).collect();
        let all_clean = state.iter().all(|s| *s == RowState::Clean);
        let mut side = Self { data, z, sq, state, all_clean, masked: Vec::new() };
        if t.is_pearson() && side.state.contains(&RowState::Missing) {
            side.prepare_masked();
        }
        Ok(side)
    }

    fn prepare_masked(&mut self) {
        let rows = (0..self.data.nrows()).into_par_iter();
        self.masked = rows.map(|i| MaskedRow::new(self.data.row(i))).collect();
    }

    /// Number of rows.
    pub fn n_rows(&self) -> usize {
        self.z.nrows()
    }
}

/// Gram engine over one (symmetric) or two (cross) sides.
pub struct GramEngine<'a, T: RowTransform> {
    t: &'a T,
    a: GramSide<'a>,
    b: Option<GramSide<'a>>,
    ptable: Option<CorrTTable>,
    /// Row orders of both sides, when some row has missing values and the
    /// transform sorts.
    orders: Option<(RowOrders, Option<RowOrders>)>,
}

/// Per-thread scratch of the Gram engine.
pub struct GramScratch<S> {
    inner: S,
    common: Common,
    tx: Vec<f64>,
    ty: Vec<f64>,
}

impl<'a, T: RowTransform> GramEngine<'a, T> {
    /// Build a symmetric (`b = None`) or cross engine; `with_p` prepares
    /// for p-values.
    pub fn new(t: &'a T, mut a: GramSide<'a>, mut b: Option<GramSide<'a>>, with_p: bool) -> Self {
        // Masked sums need both sides, also when only one has missing values.
        if let Some(b) = b.as_mut().filter(|b| b.masked.is_empty() != a.masked.is_empty()) {
            if a.masked.is_empty() { a.prepare_masked() } else { b.prepare_masked() }
        }
        let pairs = a.n_rows() * b.as_ref().map_or(a.n_rows() / 2, GramSide::n_rows);
        let n = t.t_obs(a.data.ncols()).filter(|_| with_p);
        let ptable = n.and_then(|n| CorrTTable::new(n, pairs));
        let missing = |s: &GramSide<'a>| s.state.contains(&RowState::Missing);
        let orders = (t.uses_order() && (missing(&a) || b.as_ref().is_some_and(missing)))
            .then(|| (RowOrders::new(a.data), b.as_ref().map(|b| RowOrders::new(b.data))));
        Self { t, a, b, ptable, orders }
    }

    fn side_b(&self) -> &GramSide<'a> {
        self.b.as_ref().unwrap_or(&self.a)
    }

    /// Turn the dot products of row `i` with rows `j0..` into correlations
    /// and p-values when every row is clean (no per-cell dispatch).
    fn finish_clean_row(&self, i: usize, j0: usize, out: &mut [f64], pout: Option<&mut [f64]>) {
        let sq_a = self.a.sq[i];
        for (v, &sq_b) in out.iter_mut().zip(&self.side_b().sq[j0..]) {
            *v = clamp_corr(self.t.combine(*v, sq_a, sq_b));
        }
        let diag = (self.b.is_none() && i >= j0).then(|| i - j0);
        if let Some(d) = diag {
            out[d] = 1.0;
        }
        if let Some(p) = pout {
            p.iter_mut().zip(out.iter()).for_each(|(p, &r)| *p = self.pvalue(r, self.a.data.ncols()));
            if let Some(d) = diag {
                p[d] = f64::NAN;
            }
        }
    }

    fn pvalue(&self, r: f64, n: usize) -> f64 {
        match &self.ptable {
            Some(tab) if n == self.a.data.ncols() => tab.pvalue(r),
            _ => self.t.pvalue(r, n),
        }
    }

    /// Correlation and n_eff of a pair where at least one row has
    /// missing values.
    fn slow_pair(&self, i: usize, j: usize, s: &mut GramScratch<T::Scratch>) -> (f64, usize) {
        if let (Some(Some(x)), Some(Some(y))) = (self.a.masked.get(i), self.side_b().masked.get(j)) {
            if let Some((r, n)) = x.corr(y) {
                return (clamp_corr(r), n);
            }
        }
        s.common.gather(self.a.data.row(i), self.side_b().data.row(j));
        let n = s.common.values().0.len();
        s.tx.resize(self.t.width(n), 0.0);
        s.ty.resize(self.t.width(n), 0.0);
        let ok = if let Some((oa, ob)) = &self.orders {
            let (x, y) = s.common.sorted(oa.row(i), ob.as_ref().unwrap_or(oa).row(j));
            self.t.transform_sorted(x, &mut s.tx, &mut s.inner) == RowStatus::Ok
                && self.t.transform_sorted(y, &mut s.ty, &mut s.inner) == RowStatus::Ok
        } else {
            let (x, y) = s.common.values();
            self.t.transform(x, &mut s.tx, &mut s.inner) == RowStatus::Ok
                && self.t.transform(y, &mut s.ty, &mut s.inner) == RowStatus::Ok
        };
        if !ok {
            return (f64::NAN, n);
        }
        let r = self.t.combine(dot(&s.tx, &s.ty), dot(&s.tx, &s.tx), dot(&s.ty, &s.ty));
        (clamp_corr(r), n)
    }
}

/// Plain dot product.
pub fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

impl<T: RowTransform> Engine for GramEngine<'_, T> {
    type Scratch = GramScratch<T::Scratch>;

    fn scratch(&self) -> Self::Scratch {
        GramScratch { inner: T::Scratch::default(), common: Common::default(), tx: vec![], ty: vec![] }
    }

    fn n_cols(&self) -> usize {
        self.side_b().n_rows()
    }

    /// Larger tasks for larger matrices: every task packs the right-hand
    /// matrix once, a cost shared by the rows of the task.
    fn task_rows(&self) -> usize {
        (self.a.n_rows() / 32).next_multiple_of(TASK_ROWS).clamp(TASK_ROWS, 128)
    }

    fn fill(
        &self,
        rows: Range<usize>,
        out: &mut [f64],
        mut pout: Option<&mut [f64]>,
        upper_only: bool,
        s: &mut Self::Scratch,
    ) {
        let sym = self.b.is_none();
        let b = self.side_b();
        let nb = b.n_rows();
        let m = self.a.data.ncols();
        let upper = upper_only && sym;
        let c0 = if upper { rows.start } else { 0 };
        if let Ok(mut ov) = ArrayViewMut2::from_shape((rows.len(), nb), &mut *out) {
            let lhs = self.a.z.slice(s![rows.clone(), ..]);
            let rhs = b.z.slice(s![c0.., ..]);
            general_mat_mul(1.0, &lhs, &rhs.t(), 0.0, &mut ov.slice_mut(s![.., c0..]));
        }
        if self.a.all_clean && b.all_clean {
            for (k, i) in rows.enumerate() {
                let j0 = if upper { i } else { 0 };
                let cells = k * nb + j0..(k + 1) * nb;
                self.finish_clean_row(
                    i,
                    j0,
                    &mut out[cells.clone()],
                    pout.as_deref_mut().map(|p| &mut p[cells]),
                );
            }
            return;
        }
        let want_p = pout.is_some();
        let grid = Grid { sym, a: &self.a.state, b: &b.state, upper };
        grid.fill(rows, 0..nb, out, pout, |i, j, cell, gemm| {
            let (r, n) = match cell {
                Cell::Slow => self.slow_pair(i, j, s),
                _ => (clamp_corr(self.t.combine(gemm, self.a.sq[i], b.sq[j])), m),
            };
            (r, if want_p { self.pvalue(r, n) } else { f64::NAN })
        });
    }
}
