//! Order selection over all (K, L) through 2-D prefix sums.

/// In-place 2-D prefix sum: `P(K, L) = Σ_{k≤K, l≤L} X(k, l)`.
pub fn prefix2d(x: &mut [f64], k1: usize, l1: usize) {
    for k in 0..k1 {
        for l in 1..l1 {
            x[k * l1 + l] += x[k * l1 + l - 1];
        }
    }
    for k in 1..k1 {
        for l in 0..l1 {
            x[k * l1 + l] += x[(k - 1) * l1 + l];
        }
    }
}

/// First optimum in K-major, L-minor order; `better(a, b)` is true when
/// `a` strictly improves on `b`. Orders are then forced to be ≥ 1.
pub fn best(table: &[f64], k1: usize, l1: usize, better: impl Fn(f64, f64) -> bool) -> (usize, usize) {
    let mut arg = (0, 0);
    let mut v = f64::NAN;
    for k in 0..k1 {
        for l in 0..l1 {
            let t = table[k * l1 + l];
            if t.is_finite() && (v.is_nan() || better(t, v)) {
                v = t;
                arg = (k, l);
            }
        }
    }
    (arg.0.max(1).min(k1 - 1), arg.1.max(1).min(l1 - 1))
}
