//! Distance correlation (Székely, Rizzo & Bakirov 2007, Ann. Statist.
//! 35(6)), V-statistic version as in the definition:
//!
//! dCor²(x, y) = Σ_kl A_kl B_kl / √(Σ_kl A_kl² Σ_kl B_kl²)
//!
//! with A, B the double-centred distance matrices a_kl = |x_k − x_l|.
//! Reported value: dCor = √max(dCor², 0) ∈ [0, 1].
//!
//! Every pair costs O(n log n) (Huo & Székely 2016, Technometrics 58(4)):
//! with row sums s_k = Σ_l a_kl and S = Σ_k s_k,
//! Σ A B = Σ a b − (2/n) Σ s t + S T / n², and Σ_kl a_kl b_kl is
//! accumulated in x order with a binary tree over the ranks of y.
//! Rows are standardised first (dCor is invariant to affine maps), which
//! keeps the sums well scaled.

use crate::engine::{PairKernel, PairStat};
use crate::error::Result;
use crate::options::PvalueSpec;
use crate::prep::RowStatus;
use crate::prep::rank::{Sorted, dense_ranks};
use crate::prep::standardize::{all_equal, center_unit_variance, mean};
use crate::simd::{self, Kernel};

/// Distance-correlation kernel.
#[derive(Debug, Clone, Copy, Default)]
pub struct DistanceCorrelation;

/// A row prepared once: standardised values, sort order, dense ranks,
/// distance row sums s, their total S and Σ A².
#[derive(Debug, Clone, Default)]
pub struct DcorRow {
    pub(super) z: Vec<f64>,
    perm: Vec<u32>,
    rank: Vec<u32>,
    pub(super) s: Vec<f64>,
    pub(super) total: f64,
    ss: f64,
}

impl DcorRow {
    /// `None` for a degenerate row.
    pub(super) fn new(v: Sorted<'_>) -> Option<Self> {
        let x = v.x;
        let n = x.len();
        if n < 2 || all_equal(x) {
            return None;
        }
        let m = mean(x);
        let variance = x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / n as f64;
        let z: Vec<f64> = if variance.is_normal() {
            let sd = variance.sqrt();
            x.iter().map(|v| (v - m) / sd).collect()
        } else {
            // The distances are scale invariant even when the squared deviations
            // overflow or underflow. Keep the usual arithmetic for ordinary rows.
            let mut z = vec![0.0; n];
            if center_unit_variance(x, &mut z) != RowStatus::Ok {
                return None;
            }
            z
        };
        let (perm, mut rank) = (v.order.to_vec(), vec![0; n]);
        dense_ranks(Sorted { x: &z, order: &perm }, &mut rank);
        // s_k = Σ_l |z_k − z_l| from sorted prefix sums.
        let mut s = vec![0.0; n];
        let total_z: f64 = perm.iter().map(|&k| z[k as usize]).sum();
        let mut before = 0.0;
        for (i, &k) in perm.iter().enumerate() {
            let v = z[k as usize];
            let after = total_z - before - v;
            s[k as usize] = v * i as f64 - before + after - v * (n - 1 - i) as f64;
            before += v;
        }
        let total: f64 = s.iter().sum();
        // Σ a² = 2n Σ z² − 2 (Σ z)²; Σ z = 0 up to rounding.
        let sum_a2 = 2.0 * n as f64 * z.iter().map(|v| v * v).sum::<f64>() - 2.0 * total_z * total_z;
        let ss = centred_sum(sum_a2, &s, &s, total, total, n);
        (ss > 0.0).then_some(DcorRow { z, perm, rank, s, total, ss })
    }
}

/// Σ A B from Σ a b and the row sums.
fn centred_sum(sum_ab: f64, s: &[f64], t: &[f64], sa: f64, tb: f64, n: usize) -> f64 {
    let n = n as f64;
    let st: f64 = s.iter().zip(t).map(|(a, b)| a * b).sum();
    sum_ab - 2.0 / n * st + sa * tb / (n * n)
}

/// Sums of (1, x, y, xy) over the points seen so far, by rank of y: a
/// binary tree over the ranks that stores, for every inner node, the sums
/// of its left subtree. Adding a point and summing all points of lower rank
/// follow the same leaf-to-root path, done in one loop of fixed length
/// without data-dependent branches.
#[derive(Debug, Default)]
pub struct RankTree {
    /// Left-subtree sums; node p has children 2p and 2p + 1, root 1.
    left: Vec<[f64; 4]>,
}

impl RankTree {
    fn reset(&mut self, n: usize) {
        self.left.clear();
        self.left.resize(n.next_power_of_two(), [0.0; 4]);
    }

    /// Sums over the points of rank < `rank`; then adds `v` at `rank`.
    #[inline(always)]
    fn below_then_add(&mut self, rank: usize, v: [f64; 4]) -> [f64; 4] {
        let mut acc = [0.0; 4];
        let mut i = rank + self.left.len();
        while i > 1 {
            // Right children take the left sums, left children add to them.
            let right = (i & 1) as f64;
            i >>= 1;
            let node = &mut self.left[i];
            for l in 0..4 {
                acc[l] += right * node[l];
                node[l] += (1.0 - right) * v[l];
            }
        }
        acc
    }
}

/// Σ_{k,l} |x_k − x_l| |y_k − y_l| in O(n log n).
struct SumAb<'a> {
    a: &'a DcorRow,
    b: &'a DcorRow,
    tree: &'a mut RankTree,
}

impl Kernel for SumAb<'_> {
    type Out = f64;

    #[inline(always)]
    fn run(self) -> f64 {
        let (a, b) = (self.a, self.b);
        self.tree.reset(a.z.len());
        let mut all = [0.0; 4];
        let mut acc = 0.0;
        for &k in &a.perm {
            let k = k as usize;
            let (x, y) = (a.z[k], b.z[k]);
            let v = [1.0, x, y, x * y];
            // Earlier points have x_j ≤ x; split them by y_j < y or not.
            let lo = self.tree.below_then_add(b.rank[k] as usize, v);
            let term = |c: [f64; 4]| x * y * c[0] - x * c[2] - y * c[1] + c[3];
            let low = term(lo);
            let high = term(all) - low;
            acc += low - high;
            all.iter_mut().zip(v).for_each(|(s, d)| *s += d);
        }
        2.0 * acc
    }
}

impl DistanceCorrelation {
    fn stat(a: &DcorRow, b: &DcorRow, f: &mut RankTree) -> PairStat {
        // Canonical argument order: (x, y) and (y, x) give identical bits.
        let key = |r: &DcorRow| (r.ss.to_bits(), r.total.to_bits());
        let swap = key(a).cmp(&key(b)).then_with(|| cmp_slices(&a.z, &b.z)).is_gt();
        let (a, b) = if swap { (b, a) } else { (a, b) };
        let n = a.z.len();
        let ab = centred_sum(simd::run(SumAb { a, b, tree: f }), &a.s, &b.s, a.total, b.total, n);
        let r2 = ab / (a.ss * b.ss).sqrt();
        PairStat { value: r2.max(0.0).sqrt().min(1.0), n_eff: n, aux: f64::NAN }
    }
}

fn cmp_slices(x: &[f64], y: &[f64]) -> std::cmp::Ordering {
    x.iter().zip(y).map(|(a, b)| a.total_cmp(b)).find(|o| o.is_ne()).unwrap_or(std::cmp::Ordering::Equal)
}

impl PairKernel for DistanceCorrelation {
    type Shared = ();
    type Prepared = DcorRow;
    type Scratch = RankTree;

    fn shared(&self, _: usize, _: usize, _: &PvalueSpec) -> Result<()> {
        Ok(())
    }

    fn scratch(&self, _: usize) -> RankTree {
        RankTree::default()
    }

    fn prepare(&self, x: Sorted<'_>, _: &(), _: &mut RankTree) -> Option<DcorRow> {
        DcorRow::new(x)
    }

    fn eval(&self, a: &DcorRow, b: &DcorRow, _: &(), f: &mut RankTree) -> PairStat {
        Self::stat(a, b, f)
    }

    fn eval_gathered(&self, x: Sorted<'_>, y: Sorted<'_>, _: &(), f: &mut RankTree) -> PairStat {
        match (DcorRow::new(x), DcorRow::new(y)) {
            (Some(a), Some(b)) => Self::stat(&a, &b, f),
            _ => PairStat::nan(x.x.len()),
        }
    }

    fn pvalue(&self, _: &PairStat, _: &()) -> f64 {
        f64::NAN
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// O(n²) definition.
    fn naive(x: &[f64], y: &[f64]) -> f64 {
        let n = x.len();
        let centre = |v: &[f64]| {
            let d: Vec<Vec<f64>> = v.iter().map(|a| v.iter().map(|b| (a - b).abs()).collect()).collect();
            let rm: Vec<f64> = d.iter().map(|r| r.iter().sum::<f64>() / n as f64).collect();
            let gm = rm.iter().sum::<f64>() / n as f64;
            (0..n)
                .map(|k| (0..n).map(|l| d[k][l] - rm[k] - rm[l] + gm).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };
        let (a, b) = (centre(x), centre(y));
        let dot = |p: &Vec<Vec<f64>>, q: &Vec<Vec<f64>>| -> f64 {
            p.iter().flatten().zip(q.iter().flatten()).map(|(u, v)| u * v).sum()
        };
        (dot(&a, &b) / (dot(&a, &a) * dot(&b, &b)).sqrt()).max(0.0).sqrt()
    }

    #[test]
    fn matches_definition_with_ties() {
        let x = [1.0, 3.0, 2.0, 2.0, 8.0, -1.0, 4.0, 4.0, 0.5];
        let y = [2.0, 1.0, 1.0, 5.0, 3.0, 3.0, -2.0, 7.0, 0.0];
        let row = |x: &[f64]| {
            let mut order = Vec::new();
            crate::prep::rank::sort_order(x, &mut order);
            DcorRow::new(Sorted { x, order: &order }).unwrap()
        };
        let (a, b) = (row(&x), row(&y));
        let got = DistanceCorrelation::stat(&a, &b, &mut RankTree::default()).value;
        assert!((got - naive(&x, &y)).abs() < 1e-13, "{got} vs {}", naive(&x, &y));
        let same = DistanceCorrelation::stat(&a, &a, &mut RankTree::default()).value;
        assert!((same - 1.0).abs() < 1e-14);
    }
}
