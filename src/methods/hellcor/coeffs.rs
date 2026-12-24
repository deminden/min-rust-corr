//! Coefficient matrices of the Legendre expansion of √c and the
//! leave-one-out quantities needed by cross-validation, all in
//! O(n·K·L) per pair.
//!
//! With φ_i = b(U1_i) b(U2_i)ᵀ and S = Σ_j R_j φ_j (so β̂ = c1·S), the
//! leave-one-out coefficients are
//! β⁽⁻ⁱ⁾ = c2·[S − R_i φ_i − Σ_{j: nn_j = i} (R_j − R'_j) φ_j],
//! because removing point i only changes the radius of the points whose
//! nearest neighbour was i (they fall back to their second nearest).

use ndarray::linalg::general_mat_mul;
use ndarray::{ArrayView2, ArrayViewMut2};

/// Dense K1 × L1 matrix stored row-major.
pub type Mat = Vec<f64>;

/// Inputs for one pair, gathered into contiguous arrays.
pub struct PairData<'a> {
    /// Radii R_i (nearest-neighbour distance × weights).
    pub r: &'a [f64],
    /// Radii R'_i (second nearest).
    pub rp: &'a [f64],
    /// Nearest-neighbour index of each point.
    pub nn: &'a [u32],
    /// Basis of the first variable, n × k1.
    pub bx: &'a [f64],
    /// Basis of the second variable, n × l1.
    pub by: &'a [f64],
    /// Number of first-variable basis functions.
    pub k1: usize,
    /// Number of second-variable basis functions.
    pub l1: usize,
}

impl PairData<'_> {
    /// Number of observations.
    pub fn n(&self) -> usize {
        self.r.len()
    }
    /// Basis values of observation `i`, first variable.
    pub fn bx(&self, i: usize) -> &[f64] {
        &self.bx[i * self.k1..(i + 1) * self.k1]
    }
    /// Basis values of observation `i`, second variable.
    pub fn by(&self, i: usize) -> &[f64] {
        &self.by[i * self.l1..(i + 1) * self.l1]
    }
}

/// out += c · XᵀY for row-major X (n × k1) and Y (n × l1).
fn add_product(c: f64, x: &[f64], y: &[f64], k1: usize, l1: usize, out: &mut [f64]) {
    let n = x.len() / k1;
    let views = (ArrayView2::from_shape((n, k1), x), ArrayView2::from_shape((n, l1), y));
    if let ((Ok(x), Ok(y)), Ok(mut out)) = (views, ArrayViewMut2::from_shape((k1, l1), out)) {
        general_mat_mul(c, &x.t(), &y, 1.0, &mut out);
    }
}

/// S = Σ_i R_i φ_i, with `u` as buffer.
pub fn s_matrix(d: &PairData<'_>, s: &mut Mat, u: &mut Vec<f64>) {
    s.clear();
    s.resize(d.k1 * d.l1, 0.0);
    u.clear();
    for (row, r) in d.bx.chunks_exact(d.k1).zip(d.r) {
        u.extend(row.iter().map(|b| r * b));
    }
    add_product(1.0, u, d.by, d.k1, d.l1, s);
}

/// M = Σ_i R_i β⁽⁻ⁱ⁾ ∘ φ_i (the cross term of the MISE criterion), using
/// M/c2 = S∘S − Σ_i R_i² (b_i∘b_i)(b_i∘b_i)ᵀ − Σ_j D_j R_{nn_j} (b_{nn_j}∘b_j)(…)ᵀ.
pub fn mise_cross(d: &PairData<'_>, s: &[f64], c2: f64, m: &mut Mat, u: &mut Vec<f64>, v: &mut Vec<f64>) {
    m.clear();
    m.extend(s.iter().map(|x| c2 * x * x));
    u.clear();
    v.clear();
    let mut push = |c: f64, i: usize, j: usize| {
        u.extend(d.bx(i).iter().zip(d.bx(j)).map(|(a, b)| c * a * b));
        v.extend(d.by(i).iter().zip(d.by(j)).map(|(a, b)| a * b));
    };
    for i in 0..d.n() {
        push(d.r[i] * d.r[i], i, i);
        let p = d.nn[i] as usize;
        let dj = d.r[i] - d.rp[i];
        if dj != 0.0 {
            push(dj * d.r[p], p, i);
        }
    }
    add_product(-c2, u, v, d.k1, d.l1, m);
}

/// Inverse neighbour lists in CSR form: points j with nn_j = i are
/// `list[start[i]..start[i+1]]`.
pub fn inverse_neighbors(nn: &[u32], start: &mut Vec<u32>, list: &mut Vec<u32>) {
    let n = nn.len();
    start.clear();
    start.resize(n + 1, 0);
    for &p in nn {
        start[p as usize + 1] += 1;
    }
    for i in 0..n {
        start[i + 1] += start[i];
    }
    list.clear();
    list.resize(n, 0);
    let mut fill = start.clone();
    for (j, &p) in nn.iter().enumerate() {
        list[fill[p as usize] as usize] = j as u32;
        fill[p as usize] += 1;
    }
}
