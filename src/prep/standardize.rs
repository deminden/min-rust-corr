//! Centring and scaling to unit Euclidean norm.

use super::RowStatus;

/// Accurate mean: plain mean followed by one correction pass, which keeps
/// the result within a few ulp of the exact mean.
pub fn mean(x: &[f64]) -> f64 {
    let (m, corr) = mean_parts(x);
    m + corr
}

fn mean_parts(x: &[f64]) -> (f64, f64) {
    let n = x.len() as f64;
    let m = x.iter().sum::<f64>() / n;
    let corr = x.iter().map(|v| v - m).sum::<f64>() / n;
    (m, corr)
}

/// Write `x − mean(x)` into `out`.
pub fn center(x: &[f64], out: &mut [f64]) {
    // Adding the correction to a large mean can round it away. Subtract
    // it from each small deviation instead.
    let (m, corr) = mean_parts(x);
    for (o, &v) in out.iter_mut().zip(x) {
        *o = (v - m) - corr;
    }
}

/// Write `x − mean(x)` scaled to unit norm into `out`.
///
/// Returns [`RowStatus::Degenerate`] (and leaves `out` zeroed) when fewer
/// than two values are given, when all values are equal, or when the norm
/// is not a positive finite number.
pub fn center_unit_norm(x: &[f64], out: &mut [f64]) -> RowStatus {
    center_scaled(x, out, 1.0)
}

/// Centre and scale to unit population variance.
pub(crate) fn center_unit_variance(x: &[f64], out: &mut [f64]) -> RowStatus {
    center_scaled(x, out, x.len() as f64)
}

fn center_scaled(x: &[f64], out: &mut [f64], divisor: f64) -> RowStatus {
    if x.len() < 2 || all_equal(x) {
        out.fill(0.0);
        return RowStatus::Degenerate;
    }
    center(x, out);
    let mut big = max_abs(out);
    if !big.is_normal() {
        // A sum can overflow before scaling, or a subnormal row can lose
        // the fractional part of its mean. Re-centre in power-of-two units.
        let scale = if big.is_subnormal() { 1.0 / f64::MIN_POSITIVE } else { f64::MIN_POSITIVE };
        for (o, &v) in out.iter_mut().zip(x) {
            *o = v * scale;
        }
        let (m, corr) = mean_parts(out);
        out.iter_mut().for_each(|v| *v = (*v - m) - corr);
        big = max_abs(out);
    }
    normalize(out, big, divisor)
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |m, a| m.max(a.abs()))
}

/// Scale `v` in place to unit Euclidean norm. `ok` = false forces the
/// degenerate outcome. The vector is first divided by its largest absolute
/// value so that neither overflow nor subnormal underflow can distort the
/// norm (as in LAPACK's `dnrm2`).
pub fn scale_unit_norm(v: &mut [f64], ok: bool) -> RowStatus {
    normalize(v, if ok { max_abs(v) } else { 0.0 }, 1.0)
}

fn normalize(v: &mut [f64], big: f64, divisor: f64) -> RowStatus {
    if !(big > 0.0 && big.is_finite()) {
        v.fill(0.0);
        return RowStatus::Degenerate;
    }
    let inv_big = 1.0 / big;
    if inv_big.is_finite() {
        v.iter_mut().for_each(|a| *a *= inv_big);
    } else {
        v.iter_mut().for_each(|a| *a /= big);
    }
    let norm = (v.iter().map(|a| a * a).sum::<f64>() / divisor).sqrt();
    let inv = 1.0 / norm;
    v.iter_mut().for_each(|a| *a *= inv);
    RowStatus::Ok
}

/// True when every element equals the first (also true for empty input).
pub fn all_equal(x: &[f64]) -> bool {
    x.first().is_none_or(|&f| x.iter().all(|&v| v == f))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_norm() {
        let mut out = [0.0; 4];
        assert_eq!(center_unit_norm(&[1.0, 2.0, 3.0, 4.0], &mut out), RowStatus::Ok);
        let ss: f64 = out.iter().map(|v| v * v).sum();
        assert!((ss - 1.0).abs() < 1e-15);
        assert!(out.iter().sum::<f64>().abs() < 1e-15);
    }

    #[test]
    fn degenerate() {
        let mut out = [9.0; 3];
        assert_eq!(center_unit_norm(&[0.1, 0.1, 0.1], &mut out), RowStatus::Degenerate);
        assert_eq!(out, [0.0; 3]);
        let mut one = [0.0];
        assert_eq!(center_unit_norm(&[5.0], &mut one), RowStatus::Degenerate);
    }
}
