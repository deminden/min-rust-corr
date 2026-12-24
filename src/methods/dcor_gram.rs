//! Distance correlation as a Gram method, for few observations.
//!
//! Σ_kl A_kl B_kl over the double-centred distance matrices (see
//! [`super::dcor`]) is the dot product of their upper triangles with the
//! off-diagonal entries weighted by √2. At n(n+1)/2 products per pair this
//! is quadratic in n, but a matrix product runs it an order of magnitude
//! faster per operation than the O(n log n) tree pass.

use super::dcor::DcorRow;
use crate::engine::RowTransform;
use crate::prep::RowStatus;
use crate::prep::rank::{Sorted, sort_order};

/// Largest number of observations handled this way.
const MAX_OBS: usize = 160;

/// Memory allowed for the distance triangles of all rows.
const BUDGET_BYTES: usize = 512 << 20;

/// Whether to use [`DistanceProducts`] for `rows` rows of `n` observations.
/// Building a triangle costs about as much as a few tree passes, so a
/// handful of rows is left to the pairwise method.
pub fn pays_off(n: usize, rows: usize) -> bool {
    n <= MAX_OBS && rows >= 32 && rows.saturating_mul(triangle(n) * 8) <= BUDGET_BYTES
}

fn triangle(n: usize) -> usize {
    n * (n + 1) / 2
}

/// Σ v² accumulated in eight interleaved partial sums.
fn sum_squares(v: &[f64]) -> f64 {
    let chunks = v.chunks_exact(8);
    let tail: f64 = chunks.remainder().iter().map(|a| a * a).sum();
    let mut acc = [0.0; 8];
    chunks.for_each(|c| acc.iter_mut().zip(c).for_each(|(s, a)| *s += a * a));
    acc.iter().sum::<f64>() + tail
}

/// Row → unit-norm weighted triangle of its centred distance matrix.
#[derive(Debug, Clone, Copy, Default)]
pub struct DistanceProducts;

impl RowTransform for DistanceProducts {
    type Scratch = Vec<u32>;

    fn width(&self, n: usize) -> usize {
        triangle(n)
    }

    fn transform(&self, x: &[f64], out: &mut [f64], order: &mut Vec<u32>) -> RowStatus {
        sort_order(x, order);
        let Some(DcorRow { z, s, total, .. }) = DcorRow::new(Sorted { x, order }) else {
            out.fill(0.0);
            return RowStatus::Degenerate;
        };
        let n = z.len() as f64;
        let mean: Vec<f64> = s.iter().map(|v| v / n).collect();
        let grand = total / (n * n);
        let (mut rest, mut norm2) = (&mut *out, 0.0);
        for k in 0..z.len() {
            let (row, tail) = rest.split_at_mut(z.len() - k);
            let shift = grand - mean[k];
            for ((o, &zl), &ml) in row.iter_mut().zip(&z[k..]).zip(&mean[k..]) {
                *o = std::f64::consts::SQRT_2 * ((z[k] - zl).abs() - ml + shift);
            }
            row[0] = shift - mean[k];
            norm2 += sum_squares(row);
            rest = tail;
        }
        let inv = 1.0 / norm2.sqrt();
        out.iter_mut().for_each(|v| *v *= inv);
        RowStatus::Ok
    }

    fn combine(&self, dot: f64, _: f64, _: f64) -> f64 {
        dot.max(0.0).sqrt().min(1.0)
    }

    fn t_obs(&self, _: usize) -> Option<usize> {
        None
    }
}
