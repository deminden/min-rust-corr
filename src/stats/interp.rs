//! Piecewise-polynomial interpolation of smooth functions that are costly
//! to evaluate (used for p-values, where one table serves all pairs).

/// Polynomial degree + 1 of every piece.
const TERMS: usize = 10;

/// Interpolant on [0, hi] made of equal-width pieces, each a degree-9
/// polynomial through the Chebyshev nodes of the piece.
#[derive(Debug, Clone)]
pub struct Interp {
    scale: f64,
    coef: Vec<[f64; TERMS]>,
}

impl Interp {
    /// Number of function evaluations needed to build `pieces` pieces.
    pub const fn cost(pieces: usize) -> usize {
        pieces * (TERMS + 1)
    }

    /// Tabulate `f` on [0, hi].
    pub fn new(hi: f64, pieces: usize, f: impl Fn(f64) -> f64) -> Self {
        let half = 0.5 * hi / pieces as f64;
        let node = |j: usize| (std::f64::consts::PI * (j as f64 + 0.5) / TERMS as f64).cos();
        let coef = (0..pieces)
            .map(|p| {
                let mid = (2 * p + 1) as f64 * half;
                // Fit f − f(mid), whose small values keep rounding noise low.
                let base = f(mid);
                let y: [f64; TERMS] = std::array::from_fn(|j| f(mid + half * node(j)) - base);
                let mut c = monomials(&std::array::from_fn(|k| {
                    let s: f64 = (0..TERMS).map(|j| y[j] * cheb(k, node(j))).sum();
                    s * if k == 0 { 1.0 } else { 2.0 } / TERMS as f64
                }));
                c[0] += base;
                c
            })
            .collect();
        Self { scale: pieces as f64 / hi, coef }
    }

    /// Value at `x` ∈ [0, hi] (Estrin's scheme).
    #[inline]
    pub fn eval(&self, x: f64) -> f64 {
        let s = x * self.scale;
        let p = (s as usize).min(self.coef.len() - 1);
        let c = &self.coef[p];
        let t = 2.0 * (s - p as f64) - 1.0;
        let t2 = t * t;
        let t4 = t2 * t2;
        let lo = (c[0] + c[1] * t) + (c[2] + c[3] * t) * t2;
        let hi = (c[4] + c[5] * t) + (c[6] + c[7] * t) * t2;
        lo + (hi + (c[8] + c[9] * t) * t4) * t4
    }
}

/// T_k(t) by the three-term recurrence.
fn cheb(k: usize, t: f64) -> f64 {
    let (mut a, mut b) = (1.0, t);
    for _ in 0..k {
        (a, b) = (b, 2.0 * t * b - a);
    }
    a
}

/// Chebyshev coefficients → monomial coefficients.
fn monomials(c: &[f64; TERMS]) -> [f64; TERMS] {
    let (mut a, mut b) = ([0.0; TERMS], [0.0; TERMS]);
    a[0] = 1.0;
    b[1] = 1.0;
    let mut out = [0.0; TERMS];
    for &ck in c {
        (0..TERMS).for_each(|i| out[i] += ck * a[i]);
        let next = std::array::from_fn(|i| if i > 0 { 2.0 * b[i - 1] - a[i] } else { -a[i] });
        (a, b) = (b, next);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reproduces_exp() {
        let t = Interp::new(3.0, 24, |x| (-x).exp());
        for i in 0..=1000 {
            let x = 3.0 * i as f64 / 1000.0;
            assert!((t.eval(x) * x.exp() - 1.0).abs() < 1e-15, "{x}");
        }
    }
}
