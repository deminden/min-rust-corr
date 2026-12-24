//! Correlation coefficient → two-sided Student-t p-value.

use super::interp::Interp;
use super::special::{beta_half_scaled, beta_inc_pair};

/// Two-sided p-value of a correlation `r` computed from `n` observations,
/// using t = r·√((n−2)/(1−r²)) with n−2 degrees of freedom.
///
/// Evaluated without forming t: P(|T| ≥ t) = I_{1−r²}((n−2)/2, ½).
/// Returns NaN when `r` is not finite or n < 3, and 0 when |r| = 1.
pub fn corr_t_pvalue(r: f64, n: usize) -> f64 {
    if !r.is_finite() || n < 3 {
        return f64::NAN;
    }
    let r = r.clamp(-1.0, 1.0).abs();
    if r >= 1.0 {
        return 0.0;
    }
    let df = (n - 2) as f64;
    let one_minus_r2 = (1.0 - r) * (1.0 + r);
    beta_inc_pair(one_minus_r2, r * r, 0.5 * df, 0.5).0.clamp(0.0, 1.0)
}

/// [`corr_t_pvalue`] for one fixed `n`, by interpolation.
///
/// With x = 1 − r² and a = (n−2)/2 the p-value is x^a · H(r), where H is
/// smooth on [0, 1] and varies on the scale 1/√a, so a table of H with
/// O(√a) pieces replaces the continued fraction (relative error ~1e-15
/// from interpolation, on top of that of H itself).
#[derive(Debug, Clone)]
pub struct CorrTTable {
    a: f64,
    h: Interp,
}

impl CorrTTable {
    /// Build when it pays off for `pairs` evaluations.
    pub fn new(n: usize, pairs: usize) -> Option<Self> {
        if n < 3 {
            return None;
        }
        let a = 0.5 * (n - 2) as f64;
        let pieces = 16 + (8.0 * a.sqrt()) as usize;
        (pairs > 2 * Interp::cost(pieces))
            .then(|| Self { a, h: Interp::new(1.0, pieces, |r| beta_half_scaled(r, a)) })
    }

    /// Two-sided p-value of `r`.
    #[inline]
    pub fn pvalue(&self, r: f64) -> f64 {
        let r = r.abs();
        if r < 1.0 {
            let x = (1.0 - r) * (1.0 + r);
            ((self.a * x.ln()).exp() * self.h.eval(r)).clamp(0.0, 1.0)
        } else if r.is_finite() {
            0.0
        } else {
            f64::NAN
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_matches_direct() {
        for n in [3, 4, 5, 10, 77, 600, 5000] {
            let t = CorrTTable::new(n, usize::MAX).unwrap();
            for k in 0..20_000 {
                let r = f64::from(k) / 20_000.0;
                let (got, want) = (t.pvalue(r), corr_t_pvalue(r, n));
                // The continued fraction itself is this accurate.
                let tol = 1e-13 + 2e-15 * n as f64;
                assert!((got - want).abs() <= tol * want + 1e-300, "n={n} r={r}: {got} vs {want}");
            }
            assert_eq!(t.pvalue(1.0), 0.0);
            assert!(t.pvalue(f64::NAN).is_nan());
        }
    }

    #[test]
    fn matches_r_pt() {
        // 2 * pt(-|r| sqrt((n-2)/(1-r^2)), n-2) from R 4.3.3.
        let cases = [
            (0.01, 3, 0.993_633_696_168_253_92),
            (0.3, 10, 0.399_691_468_750_000_17),
            (0.9, 77, 9.134_104_527_613_937_8e-29),
            (0.999_999_99, 5, 1.200_421_761_130_900_4e-12),
        ];
        for (r, n, want) in cases {
            let got = corr_t_pvalue(r, n);
            assert!(((got - want) / want).abs() < 1e-9, "r={r} n={n} got={got}");
        }
        assert_eq!(corr_t_pvalue(1.0, 10), 0.0);
        assert!(corr_t_pvalue(0.5, 2).is_nan());
    }
}
