//! Pearson-type correlations of rows with missing values from masked sums.
//!
//! Each row is centred and scaled over its own finite values and missing
//! values are replaced by zero. With the 0/1 masks m, all sums over the
//! common observations of a pair are plain sums over the full rows, e.g.
//! Σ z_x m_y, so no values need to be gathered.

use crate::prep::standardize::{all_equal, mean};
use crate::prep::validity::gather_finite;
use crate::simd::{self, Kernel, lanes};
use ndarray::ArrayView1;

const LANES: usize = 8;

/// Smallest share of a row's sum of squares that must be left after
/// removing the mean of the common observations. Below it (the common
/// values are far from the row mean, or constant) cancellation would cost
/// digits and the pair is evaluated from gathered values instead.
const MIN_SHARE: f64 = 0.1;

/// A row prepared for masked sums, padded to whole lanes.
#[derive(Debug, Clone, Default)]
pub struct MaskedRow {
    /// (value, mask) lanes.
    v: Vec<([f64; LANES], [f64; LANES])>,
}

impl MaskedRow {
    /// `None` when the finite values are constant or cannot be scaled.
    pub fn new(row: ArrayView1<'_, f64>) -> Option<Self> {
        let mut x = Vec::new();
        gather_finite(row, &mut x);
        let m = mean(&x);
        let scale = 1.0 / x.iter().fold(0.0f64, |a, v| a.max((v - m).abs()));
        if x.len() < 2 || all_equal(&x) || !(scale.is_finite() && scale > 0.0) {
            return None;
        }
        let mut v = vec![([0.0; LANES], [0.0; LANES]); row.len().div_ceil(LANES)];
        for (k, &x) in row.iter().enumerate().filter(|(_, x)| x.is_finite()) {
            v[k / LANES].0[k % LANES] = (x - m) * scale;
            v[k / LANES].1[k % LANES] = 1.0;
        }
        Some(Self { v })
    }

    /// Correlation over the common observations and their number; `None`
    /// when it has to be computed from gathered values.
    pub fn corr(&self, o: &Self) -> Option<(f64, usize)> {
        let [n, x, y, xx, yy, xy] = simd::run(Sums { a: &self.v, b: &o.v });
        let (vx, vy) = (xx - x * x / n, yy - y * y / n);
        let safe = n >= 3.0 && vx > MIN_SHARE * xx && vy > MIN_SHARE * yy;
        safe.then(|| ((xy - x * y / n) / (vx * vy).sqrt(), n as usize))
    }
}

/// Σ 1, x, y, x², y², xy over the common observations.
struct Sums<'a> {
    a: &'a [([f64; LANES], [f64; LANES])],
    b: &'a [([f64; LANES], [f64; LANES])],
}

impl Kernel for Sums<'_> {
    type Out = [f64; 6];

    #[inline(always)]
    fn run(self) -> [f64; 6] {
        let [mut n, mut sx, mut sy, mut xx, mut yy, mut xy] = [[0.0; LANES]; 6];
        for ((x, mx), (y, my)) in self.a.iter().zip(self.b) {
            n = lanes(|l| n[l] + mx[l] * my[l]);
            let x_common: [f64; LANES] = lanes(|l| x[l] * my[l]);
            let y_common: [f64; LANES] = lanes(|l| y[l] * mx[l]);
            sx = lanes(|l| sx[l] + x_common[l]);
            sy = lanes(|l| sy[l] + y_common[l]);
            xx = lanes(|l| xx[l] + x_common[l] * x[l]);
            yy = lanes(|l| yy[l] + y_common[l] * y[l]);
            xy = lanes(|l| xy[l] + x[l] * y[l]);
        }
        [n, sx, sy, xx, yy, xy].map(|v: [f64; LANES]| v.iter().sum())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn matches_direct_and_detects_cancellation() {
        let nan = f64::NAN;
        let x = array![1.0, nan, 3.0, 5.0, 2.0, 9.0, 4.0];
        let y = array![2.0, 1.0, nan, 4.0, 2.5, 7.0, 6.0];
        let (a, b) = (MaskedRow::new(x.view()).unwrap(), MaskedRow::new(y.view()).unwrap());
        let (r, n) = a.corr(&b).unwrap();
        let want = crate::Correlator::new(crate::Method::Pearson)
            .pair(&[1.0, 5.0, 2.0, 9.0, 4.0], &[2.0, 4.0, 2.5, 7.0, 6.0])
            .unwrap();
        assert!((r - want.corr).abs() < 1e-15 && n == 5);
        // Dropping the outlier leaves values far from the row mean.
        let z = array![1.0, 1e9, 1.5, 1.2, 1.1, 1.7, 1.3];
        assert!(a.corr(&MaskedRow::new(z.view()).unwrap()).is_none());
    }
}
