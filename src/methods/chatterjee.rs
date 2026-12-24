//! Chatterjee's rank correlation ξ (Chatterjee 2021, J. Amer. Statist.
//! Assoc. 116(536), arXiv:1909.10140).
//!
//! Sort the pairs by x (ties in x ordered by observation index, so the
//! result is deterministic; the paper breaks them at random). With
//! r_i = #{j : y_j ≤ y_i} and l_i = #{j : y_j ≥ y_i} in that order,
//!
//! ξ(x, y) = 1 − n Σ_{i<n} |r_{i+1} − r_i| / (2 Σ_i l_i (n − l_i)).
//!
//! ξ measures how well y is a function of x and is not symmetric: output
//! cell (i, j) is ξ(row i, row j). The optional symmetrised variant reports
//! max(ξ(x, y), ξ(y, x)). P-values are one-sided, 1 − Φ(√n ξ / τ̂), with
//! the tie-aware variance estimate τ̂² of the paper (Section 2); the
//! symmetrised variant uses the Bonferroni bound min(1, 2 min(p₁, p₂)).

use crate::engine::{PairKernel, PairStat, TILE_COLS};
use crate::error::Result;
use crate::options::{ChatterjeeParams, PvalueSpec};
use crate::prep::rank::{Sorted, for_each_tie_group};
use crate::prep::standardize::all_equal;
use crate::simd::{self, Kernel};
use crate::stats::normal::NormalTail;

/// ξ kernel.
#[derive(Debug, Clone, Copy, Default)]
pub struct Chatterjee {
    params: ChatterjeeParams,
}

impl Chatterjee {
    /// Create with parameters.
    pub fn new(params: ChatterjeeParams) -> Self {
        Self { params }
    }
}

/// A row prepared for both roles: sort order (as x), max-ranks r (as y),
/// the denominator 2 Σ l(n − l) and the null standard deviation τ̂.
#[derive(Debug, Clone, Default)]
pub struct XiRow {
    perm: Vec<u32>,
    r: Vec<u32>,
    den: f64,
    tau: f64,
}

impl XiRow {
    fn new(v: Sorted<'_>) -> Option<Self> {
        let x = v.x;
        if x.len() < 2 || all_equal(x) {
            return None;
        }
        let n = x.len();
        let mut row = XiRow { perm: v.order.to_vec(), r: vec![0; n], den: 0.0, tau: f64::NAN };
        let mut den = 0.0;
        for_each_tie_group(x, &row.perm, |s, e| {
            let l = (n - s) as f64;
            den += (e - s) as f64 * l * (n as f64 - l);
            row.perm[s..e].iter().for_each(|&k| row.r[k as usize] = e as u32);
        });
        row.den = 2.0 * den;
        row.tau = tau_hat(&row.r, &row.perm, den);
        Some(row)
    }
}

/// τ̂ = √(a − 2b + c²) / d with u = sorted r / n (Chatterjee 2021, §2):
/// a = Σ(2n − 2i + 1)u_i² / n², b = Σ(v_i + (n − i)u_i)² / n³,
/// c = Σ(2n − 2i + 1)u_i / n², d = Σ l(n − l) / n³, v_i = Σ_{j≤i} u_j.
fn tau_hat(r: &[u32], perm: &[u32], sum_l: f64) -> f64 {
    let n = r.len() as f64;
    let (mut a, mut b, mut c, mut v) = (0.0, 0.0, 0.0, 0.0);
    for (i, &k) in perm.iter().enumerate() {
        let u = f64::from(r[k as usize]) / n;
        let w = 2.0 * n - 2.0 * (i as f64 + 1.0) + 1.0;
        v += u;
        a += w * u * u;
        c += w * u;
        let t = v + (n - (i as f64 + 1.0)) * u;
        b += t * t;
    }
    let (a, b, c, d) = (a / (n * n), b / (n * n * n), c / (n * n), sum_l / (n * n * n));
    let t2 = a - 2.0 * b + c * c;
    if t2 > 0.0 && d > 0.0 { t2.sqrt() / d } else { f64::NAN }
}

/// Σ_i |r_{i+1} − r_i| with the ranks of y visited in x order.
fn rank_steps(x: &XiRow, y: &XiRow) -> u64 {
    x.perm.windows(2).map(|w| u64::from(y.r[w[1] as usize].abs_diff(y.r[w[0] as usize]))).sum()
}

/// ξ(x → y) and its one-sided p-value from the sum of rank steps.
fn xi(steps: u64, y: &XiRow, tail: Option<&NormalTail>) -> (f64, f64) {
    let n = y.perm.len() as f64;
    let v = 1.0 - n * steps as f64 / y.den;
    let p = tail.map_or(f64::NAN, |t| t.upper(n.sqrt() * v / y.tau));
    (v, p)
}

/// Rank columns processed together by [`Steps`].
const LANES: usize = TILE_COLS;

/// Rank-step sums of every x row against up to [`LANES`] y rows whose ranks
/// are interleaved, so that one pass over the x order serves all of them.
struct Steps<'a> {
    x: &'a [&'a XiRow],
    /// Ranks of observation k in every y row.
    ranks: &'a [[u16; LANES]],
    out: &'a mut [[u32; LANES]],
}

impl Kernel for Steps<'_> {
    type Out = ();

    #[inline(always)]
    fn run(self) {
        for (x, out) in self.x.iter().zip(self.out) {
            let mut sum = [0u32; LANES];
            let mut prev = &self.ranks[x.perm[0] as usize];
            for &k in &x.perm[1..] {
                let cur = &self.ranks[k as usize];
                for l in 0..LANES {
                    sum[l] += u32::from(cur[l].abs_diff(prev[l]));
                }
                prev = cur;
            }
            *out = sum;
        }
    }
}

/// Per-thread buffers of the block evaluation.
#[derive(Debug, Default)]
pub struct XiScratch {
    ranks: Vec<[u16; LANES]>,
    forward: Vec<[u32; LANES]>,
    backward: Vec<[u32; LANES]>,
}

/// Rank steps of all rows `x` against all rows `y` into `out` (one entry
/// per x row). Requires n ≤ 65 535, so ranks fit u16 and sums (< n²) u32.
fn steps_block(x: &[&XiRow], y: &[&XiRow], ranks: &mut Vec<[u16; LANES]>, out: &mut Vec<[u32; LANES]>) {
    ranks.clear();
    ranks.resize(x[0].perm.len(), [0; LANES]);
    for (l, y) in y.iter().enumerate() {
        ranks.iter_mut().zip(&y.r).for_each(|(k, &r)| k[l] = r as u16);
    }
    out.resize(x.len(), [0; LANES]);
    simd::run(Steps { x, ranks, out });
}

impl Chatterjee {
    fn stat(&self, a: &XiRow, b: &XiRow, tail: Option<&NormalTail>) -> PairStat {
        let back = if self.params.symmetric { rank_steps(b, a) } else { 0 };
        self.stat_of_steps(a, b, rank_steps(a, b), back, tail)
    }

    /// Statistic from the rank steps of both directions (`back` is only
    /// used by the symmetrised variant).
    fn stat_of_steps(
        &self,
        a: &XiRow,
        b: &XiRow,
        fwd: u64,
        back: u64,
        tail: Option<&NormalTail>,
    ) -> PairStat {
        let n_eff = a.perm.len();
        let (v, p) = xi(fwd, b, tail);
        if !self.params.symmetric {
            return PairStat { value: v, n_eff, aux: p };
        }
        let (w, q) = xi(back, a, tail);
        PairStat { value: v.max(w), n_eff, aux: (2.0 * p.min(q)).min(1.0) }
    }
}

impl PairKernel for Chatterjee {
    /// Normal tail when p-values are wanted.
    type Shared = Option<NormalTail>;
    type Prepared = XiRow;
    type Scratch = XiScratch;

    fn shared(&self, _: usize, n_rows: usize, p: &PvalueSpec) -> Result<Self::Shared> {
        Ok(p.wanted().then(|| NormalTail::new(n_rows * n_rows / 2)))
    }

    fn scratch(&self, _: usize) -> XiScratch {
        XiScratch::default()
    }

    fn prepare(&self, x: Sorted<'_>, _: &Self::Shared, _: &mut XiScratch) -> Option<XiRow> {
        XiRow::new(x)
    }

    fn eval(&self, a: &XiRow, b: &XiRow, sh: &Self::Shared, _: &mut XiScratch) -> PairStat {
        self.stat(a, b, sh.as_ref())
    }

    fn eval_block(
        &self,
        a: &[&XiRow],
        b: &[&XiRow],
        sh: &Self::Shared,
        s: &mut XiScratch,
        out: &mut [PairStat],
    ) {
        let fits = a[0].perm.len() <= usize::from(u16::MAX) && a.len().max(b.len()) <= LANES;
        if fits {
            steps_block(a, b, &mut s.ranks, &mut s.forward);
            if self.params.symmetric {
                steps_block(b, a, &mut s.ranks, &mut s.backward);
            }
        }
        for (i, (x, row)) in a.iter().zip(out.chunks_exact_mut(b.len())).enumerate() {
            for (j, (y, o)) in b.iter().zip(row).enumerate() {
                *o = if fits {
                    let back = if self.params.symmetric { s.backward[j][i] } else { 0 };
                    self.stat_of_steps(x, y, s.forward[i][j].into(), back.into(), sh.as_ref())
                } else {
                    self.stat(x, y, sh.as_ref())
                };
            }
        }
    }

    fn eval_gathered(&self, x: Sorted<'_>, y: Sorted<'_>, sh: &Self::Shared, _: &mut XiScratch) -> PairStat {
        match (XiRow::new(x), XiRow::new(y)) {
            (Some(a), Some(b)) => self.stat(&a, &b, sh.as_ref()),
            _ => PairStat::nan(x.x.len()),
        }
    }

    fn pvalue(&self, st: &PairStat, _: &Self::Shared) -> f64 {
        st.aux
    }

    fn symmetric(&self) -> bool {
        self.params.symmetric
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(x: &[f64]) -> XiRow {
        let mut order = Vec::new();
        crate::prep::rank::sort_order(x, &mut order);
        XiRow::new(Sorted { x, order: &order }).unwrap()
    }

    #[test]
    fn perfect_function_and_independence() {
        let x: Vec<f64> = (0..200).map(f64::from).collect();
        let y: Vec<f64> = x.iter().map(|v| (v - 99.5) * (v - 99.5)).collect();
        let eval = |x: &[f64], y: &[f64], tail: &Option<NormalTail>| {
            let (a, b) = (row(x), row(y));
            Chatterjee::default().stat(&a, &b, tail.as_ref())
        };
        let st = eval(&x, &y, &Some(NormalTail::default()));
        // y is a function of x: ξ = 1 − 3/(n+1) for distinct values.
        assert!(st.value > 0.95, "{}", st.value);
        assert!(st.aux < 1e-20);
        let back = eval(&y, &x, &Some(NormalTail::default()));
        assert!(back.value < st.value, "{} {}", back.value, st.value);
        let diag = eval(&x, &x, &None);
        assert!((diag.value - (1.0 - 3.0 / 201.0)).abs() < 1e-15);
    }

    #[test]
    fn tau_without_ties_near_two_fifths() {
        let x: Vec<f64> = (0..2000).map(|i| f64::from((i * 7919) % 2003)).collect();
        let row = row(&x);
        assert!((row.tau * row.tau - 0.4).abs() < 1e-3);
    }
}
