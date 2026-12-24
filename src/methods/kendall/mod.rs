//! Kendall's tau-b with tie correction.
//!
//! tau_b = S / √((n0 − n1)(n0 − n2)); p-values use the tie-corrected normal
//! approximation without continuity correction (equal to R's
//! `cor.test(method = "kendall", exact = FALSE)`).

pub mod bitset;
pub mod knight;
mod popcount;
pub mod variance;

use crate::engine::{PairKernel, PairStat};
use crate::error::Result;
use crate::options::PvalueSpec;
use crate::prep::rank::{Sorted, TieSums, dense_ranks, sort_order};
use crate::prep::standardize::all_equal;
use crate::simd;
use crate::stats::normal::NormalTail;
use bitset::{SBlock, SignBits};
use knight::{KnightScratch, kendall_s};

/// Kendall tau-b kernel.
#[derive(Debug, Clone, Copy, Default)]
pub struct Kendall;

/// Shared state: whether prepared rows carry pair-sign bitsets, and the
/// normal tail used for p-values.
#[derive(Debug, Clone)]
pub struct KendallShared {
    bitsets: bool,
    want_p: bool,
    tail: NormalTail,
}

/// A row prepared once: tie sums plus either pair-sign bitsets or the sort
/// permutation and dense ranks used by Knight's algorithm.
#[derive(Debug, Clone, Default)]
pub struct KendallRow {
    n: usize,
    perm: Vec<u32>,
    ranks: Vec<u32>,
    ties: TieSums,
    bits: Option<SignBits>,
}

impl KendallRow {
    /// Fill from finite values; false when degenerate (n < 2 or constant).
    fn fill(&mut self, v: Sorted<'_>, counts: &mut Vec<u32>) -> bool {
        if v.x.len() < 2 || all_equal(v.x) {
            return false;
        }
        self.rank(v, counts);
        true
    }

    /// Ranks, permutation and tie sums (no degeneracy check).
    fn rank(&mut self, v: Sorted<'_>, counts: &mut Vec<u32>) {
        self.n = v.x.len();
        self.ranks.resize(self.n, 0);
        dense_ranks(v, &mut self.ranks);
        self.perm.clear();
        self.perm.extend_from_slice(v.order);
        self.ties = TieSums::from_dense(&self.ranks, counts);
    }

    /// Kendall's S against `other` (same length).
    fn s(&self, other: &KendallRow, s: &mut KnightScratch) -> i64 {
        match (&self.bits, &other.bits) {
            (Some(x), Some(y)) => x.s(y),
            _ => kendall_s(&self.perm, &self.ranks, &other.ranks, self.ties.pairs, other.ties.pairs, s),
        }
    }

    /// Switch to the bitset representation (ranks are no longer needed).
    fn into_bitsets(mut self) -> Self {
        self.bits = Some(SignBits::new(&self.ranks, &self.perm, self.ties.pairs));
        self.perm = Vec::new();
        self.ranks = Vec::new();
        self
    }
}

/// Per-thread scratch.
#[derive(Debug, Default)]
pub struct KendallScratch {
    knight: KnightScratch,
    counts: Vec<u32>,
    block: Vec<i64>,
    gx: KendallRow,
    gy: KendallRow,
}

/// The bitsets of all rows, when every row has them.
fn all_bits<'a>(rows: &[&'a KendallRow]) -> Option<Vec<&'a SignBits>> {
    rows.iter().map(|r| r.bits.as_ref()).collect()
}

fn tau_b(a: &KendallRow, b: &KendallRow, want_p: bool, s: &mut KnightScratch) -> PairStat {
    tau_from_s(a, b, a.s(b, s), want_p)
}

/// tau-b from S, with the z-score in `aux` when p-values are wanted.
fn tau_from_s(a: &KendallRow, b: &KendallRow, sv: i64, want_p: bool) -> PairStat {
    let n = a.n;
    let n0 = (n as u64) * (n as u64 - 1) / 2;
    let (ua, ub) = ((n0 - a.ties.pairs) as f64, (n0 - b.ties.pairs) as f64);
    // √(u·u) = u: no square root for rows with equal tie counts.
    let den = if ua == ub { ua } else { (ua * ub).sqrt() };
    let value = if den > 0.0 { sv as f64 / den } else { f64::NAN };
    let aux = if want_p { variance::z_score(sv, n, &a.ties, &b.ties) } else { f64::NAN };
    PairStat { value, n_eff: n, aux }
}

impl PairKernel for Kendall {
    type Shared = KendallShared;
    type Prepared = KendallRow;
    type Scratch = KendallScratch;

    fn shared(&self, n_obs: usize, n_rows: usize, p: &PvalueSpec) -> Result<KendallShared> {
        let tail = NormalTail::new(if p.wanted() { n_rows * n_rows / 2 } else { 0 });
        Ok(KendallShared { bitsets: bitset::fits(n_obs, n_rows), want_p: p.wanted(), tail })
    }

    fn scratch(&self, _: usize) -> KendallScratch {
        KendallScratch::default()
    }

    fn prepare(&self, x: Sorted<'_>, sh: &KendallShared, s: &mut KendallScratch) -> Option<KendallRow> {
        let mut r = KendallRow::default();
        if !r.fill(x, &mut s.counts) {
            return None;
        }
        Some(if sh.bitsets { r.into_bitsets() } else { r })
    }

    fn eval(&self, a: &KendallRow, b: &KendallRow, sh: &KendallShared, s: &mut KendallScratch) -> PairStat {
        tau_b(a, b, sh.want_p, &mut s.knight)
    }

    fn eval_block(
        &self,
        a: &[&KendallRow],
        b: &[&KendallRow],
        sh: &KendallShared,
        s: &mut KendallScratch,
        out: &mut [PairStat],
    ) {
        let rows = a.iter().zip(out.chunks_exact_mut(b.len()));
        if let (Some(x), Some(y)) = (all_bits(a), all_bits(b)) {
            s.block.resize(a.len() * b.len(), 0);
            simd::run(SBlock { a: &x, b: &y, out: &mut s.block });
            for ((x, row), sv) in rows.zip(s.block.chunks_exact(b.len())) {
                row.iter_mut().zip(b).zip(sv).for_each(|((o, y), &sv)| *o = tau_from_s(x, y, sv, sh.want_p));
            }
        } else {
            for (x, row) in rows {
                row.iter_mut().zip(b).for_each(|(o, y)| *o = tau_b(x, y, sh.want_p, &mut s.knight));
            }
        }
    }

    fn eval_gathered(
        &self,
        x: Sorted<'_>,
        y: Sorted<'_>,
        sh: &KendallShared,
        s: &mut KendallScratch,
    ) -> PairStat {
        if !s.gx.fill(x, &mut s.counts) || !s.gy.fill(y, &mut s.counts) {
            return PairStat::nan(x.x.len());
        }
        tau_b(&s.gx, &s.gy, sh.want_p, &mut s.knight)
    }

    fn pvalue(&self, st: &PairStat, sh: &KendallShared) -> f64 {
        variance::pvalue(st.aux, st.n_eff, &sh.tail)
    }
}

/// Kendall's S for two finite slices (convenience for tests).
pub fn s_statistic(x: &[f64], y: &[f64]) -> Option<i64> {
    if x.len() < 2 || x.len() != y.len() {
        return None;
    }
    // Constant rows still have a well-defined S, so no degeneracy check.
    let (mut a, mut b, mut c) = (KendallRow::default(), KendallRow::default(), Vec::new());
    let mut order = Vec::new();
    for (row, x) in [(&mut a, x), (&mut b, y)] {
        sort_order(x, &mut order);
        row.rank(Sorted { x, order: &order }, &mut c);
    }
    Some(a.s(&b, &mut KnightScratch::default()))
}
