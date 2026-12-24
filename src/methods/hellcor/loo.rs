//! The normalised leave-one-out criterion
//! T(K, L) = Σ_i R_i ⟨β⁽⁻ⁱ⁾, φ_i⟩_{K,L} / ‖β⁽⁻ⁱ⁾‖_{K,L}
//! for all orders at once (see [`super::coeffs`] for β⁽⁻ⁱ⁾).
//!
//! Observations are processed in groups of [`LANES`], one per SIMD lane:
//! a single sweep over (k, l) forms the coefficients of the whole group and
//! their two-dimensional prefix sums. The common factor c2 of β⁽⁻ⁱ⁾
//! cancels in the ratio and is left out.

use super::coeffs::{Mat, PairData, inverse_neighbors};
use crate::simd::{self, Kernel};

/// Observations per group.
const LANES: usize = 8;

type Lane = [f64; LANES];

/// Reusable buffers.
#[derive(Default)]
pub struct LooWork {
    start: Vec<u32>,
    list: Vec<u32>,
    order: Vec<u32>,
    /// φ factors of the group's own observations: k1 then l1 entries.
    own: Vec<Lane>,
    /// Factors of the terms subtracted from S, (k1 + l1) entries per term.
    terms: Vec<Lane>,
    col: Vec<[Lane; 2]>,
    /// T, still split by lane.
    table: Vec<Lane>,
}

/// Fill `table` (k1 × l1) with T.
pub fn normalized_table(d: &PairData<'_>, s: &[f64], w: &mut LooWork, table: &mut Mat) {
    w.table.clear();
    w.table.resize(d.k1 * d.l1, [0.0; LANES]);
    inverse_neighbors(d.nn, &mut w.start, &mut w.list);
    let degree = |i: u32| w.start[i as usize + 1] - w.start[i as usize];
    // Groups of similar in-degree waste few lanes on absent terms.
    w.order.clear();
    w.order.extend(0..d.n() as u32);
    w.order.sort_unstable_by_key(|&i| (degree(i), i));
    for group in w.order.chunks(LANES) {
        let width = d.k1 + d.l1;
        let n_terms = 1 + group.iter().map(|&i| degree(i)).max().unwrap_or(0) as usize;
        w.own.clear();
        w.own.resize(width, [0.0; LANES]);
        w.terms.clear();
        w.terms.resize(width * n_terms, [0.0; LANES]);
        let mut r = [0.0; LANES];
        for (lane, i) in group.iter().map(|&i| i as usize).enumerate() {
            r[lane] = d.r[i];
            put(&mut w.own, lane, 1.0, d, i);
            put(&mut w.terms, lane, d.r[i], d, i);
            let inv = &w.list[w.start[i] as usize..w.start[i + 1] as usize];
            for (term, &j) in w.terms[width..].chunks_exact_mut(width).zip(inv) {
                let j = j as usize;
                put(term, lane, d.r[j] - d.rp[j], d, j);
            }
        }
        w.col.clear();
        w.col.resize(d.l1, [[0.0; LANES]; 2]);
        simd::run(Sweep {
            k1: d.k1,
            s,
            r,
            own: &w.own,
            terms: &w.terms,
            col: &mut w.col,
            table: &mut w.table,
        });
    }
    table.clear();
    table.extend(w.table.iter().map(|t| t.iter().sum::<f64>()));
}

/// Write c·b(U1_j) and b(U2_j) into one lane.
fn put(out: &mut [Lane], lane: usize, c: f64, d: &PairData<'_>, j: usize) {
    let factors = d.bx(j).iter().map(|b| c * b).chain(d.by(j).iter().copied());
    out.iter_mut().zip(factors).for_each(|(o, v)| o[lane] = v);
}

/// Apply `f` lane by lane. Whole-lane values (rather than in-place updates
/// of several buffers) are what the compiler reliably vectorises.
#[inline(always)]
fn lanes(f: impl Fn(usize) -> f64) -> Lane {
    let mut out = [0.0; LANES];
    let mut m = 0;
    while m < LANES {
        out[m] = f(m);
        m += 1;
    }
    out
}

/// Contribution of one group of observations to the table.
struct Sweep<'a> {
    k1: usize,
    s: &'a [f64],
    r: Lane,
    own: &'a [Lane],
    terms: &'a [Lane],
    /// Per column: prefix sums of ⟨β, φ⟩ and ‖β‖² over the rows so far.
    col: &'a mut [[Lane; 2]],
    table: &'a mut [Lane],
}

impl Kernel for Sweep<'_> {
    type Out = ();

    #[inline(always)]
    fn run(self) {
        let (l1, width) = (self.col.len(), self.own.len());
        let (own_x, own_y) = self.own.split_at(self.k1);
        for k in 0..self.k1 {
            let (mut num, mut den) = ([0.0; LANES], [0.0; LANES]);
            let row = k * l1..(k + 1) * l1;
            let cells = self.s[row.clone()].iter().zip(&mut self.table[row]);
            for (l, ((&s, t), col)) in cells.zip(self.col.iter_mut()).enumerate() {
                let mut beta = [s; LANES];
                for term in self.terms.chunks_exact(width) {
                    let (x, y) = (&term[k], &term[self.k1 + l]);
                    beta = lanes(|m| beta[m] - x[m] * y[m]);
                }
                let (x, y) = (&own_x[k], &own_y[l]);
                num = lanes(|m| num[m] + beta[m] * (x[m] * y[m]));
                den = lanes(|m| den[m] + beta[m] * beta[m]);
                let n = lanes(|m| col[0][m] + num[m]);
                let d = lanes(|m| col[1][m] + den[m]);
                *col = [n, d];
                // A zero norm has a zero numerator and contributes 0.

                *t = lanes(|m| t[m] + self.r[m] * n[m] / (d[m] + f64::MIN_POSITIVE).sqrt());
            }
        }
    }
}
