//! Kendall's S via pair-sign bitsets.
//!
//! Each prepared row stores one bit per sample pair (i < j): `g` = 1 when
//! x_i > x_j. Rows with ties also store `t` = 1 when x_i ≠ x_j. A pair
//! untied in both rows is concordant exactly when the `g` bits agree, so
//! with T = t_x ∧ t_y (all ones for tie-free rows)
//!
//! S = |T| − 2·|T ∧ (g_x ⊕ g_y)|,
//!
//! one popcount per word for tie-free data (two when both rows have ties),
//! i.e. O(n²/64) per pair with no sorting. Used whenever the bitsets of all
//! rows fit in [`BUDGET_BYTES`]; otherwise Knight's algorithm is used.

use std::ops::Range;

use crate::simd::{self, Kernel};

use super::popcount::{and_count, masked_xor_count, masked2_xor_count, xor_count};

/// Memory allowed for the bitsets of all rows of one computation.
pub const BUDGET_BYTES: usize = 512 << 20;

/// Words per row processed together by [`SBlock`].
const CHUNK_WORDS: usize = 128;

/// Words per bitset for `n` observations.
pub fn words(n: usize) -> usize {
    (n * n.saturating_sub(1) / 2).div_ceil(64)
}

/// Whether bitsets for `rows` rows of `n` observations fit the budget
/// (counting the worst case where every row has ties, i.e. two bitsets).
pub fn fits(n: usize, rows: usize) -> bool {
    n >= 2 && rows.saturating_mul(words(n)).saturating_mul(16) <= BUDGET_BYTES
}

/// Copy the bits `range` of `src` to `dst` starting at bit `pos` (whose
/// target bits must be zero).
fn append_bits(src: &[u64], range: std::ops::Range<usize>, dst: &mut [u64], mut pos: usize) {
    let mut from = range.start;
    while from < range.end {
        let len = (64 - from % 64).min(64 - pos % 64).min(range.end - from);
        let bits = (src[from / 64] >> (from % 64)) & (u64::MAX >> (64 - len));
        dst[pos / 64] |= bits << (pos % 64);
        from += len;
        pos += len;
    }
}

/// Pair-sign bitsets of one row.
#[derive(Debug, Clone, Default)]
pub struct SignBits {
    g: Vec<u64>,
    /// Untied-pair mask; `None` for a row without ties (all pairs untied).
    t: Option<Vec<u64>>,
    /// Number of untied pairs, |t|.
    untied: u64,
}

impl SignBits {
    /// Build from dense integer ranks and the permutation sorting them;
    /// `tied_pairs` is the row's number of tied pairs.
    ///
    /// Visiting observations in rank order keeps a mask of all lower-ranked
    /// ones up to date with one bit per step, so the n − 1 − i comparisons
    /// of observation i are a shifted copy of that mask: O(n²/64) in total.
    pub fn new(ranks: &[u32], perm: &[u32], tied_pairs: u64) -> Self {
        let n = ranks.len();
        let w = words(n);
        let mut g = vec![0u64; w];
        let mut t = (tied_pairs > 0).then(|| vec![0u64; w]);
        let (mut lower, mut differs) = (vec![0u64; n.div_ceil(64)], vec![u64::MAX; n.div_ceil(64)]);
        for group in perm.chunk_by(|&a, &b| ranks[a as usize] == ranks[b as usize]) {
            if t.is_some() {
                group.iter().for_each(|&k| differs[k as usize / 64] &= !(1 << (k % 64)));
            }
            for i in group.iter().map(|&k| k as usize) {
                // First pair (i, i+1) in the order (0,1), (0,2), …, (1,2), …
                let pos = i * (2 * n - i - 1) / 2;
                append_bits(&lower, i + 1..n, &mut g, pos);
                if let Some(t) = t.as_mut() {
                    append_bits(&differs, i + 1..n, t, pos);
                }
            }
            for &k in group {
                lower[k as usize / 64] |= 1 << (k % 64);
                differs[k as usize / 64] |= 1 << (k % 64);
            }
        }
        let pairs = (n * n.saturating_sub(1) / 2) as u64;
        Self { g, t, untied: pairs - tied_pairs }
    }

    /// Kendall's S between two rows of equal length.
    pub fn s(&self, o: &SignBits) -> i64 {
        let mut out = [0];
        simd::run(SBlock { a: &[self], b: &[o], out: &mut out });
        out[0]
    }

    /// The part of S that does not depend on the words visited.
    #[inline(always)]
    fn s_const(&self, o: &SignBits) -> i64 {
        match (&self.t, &o.t) {
            (_, None) => self.untied as i64,
            (None, Some(_)) => o.untied as i64,
            (Some(_), Some(_)) => 0,
        }
    }

    /// Contribution of the words `w` to S.
    #[inline(always)]
    fn s_part(&self, o: &SignBits, w: Range<usize>) -> i64 {
        let (gx, gy) = (&self.g[w.clone()], &o.g[w.clone()]);
        match (&self.t, &o.t) {
            (None, None) => -2 * xor_count(gx, gy) as i64,
            (Some(m), None) | (None, Some(m)) => -2 * masked_xor_count(gx, gy, &m[w]) as i64,
            (Some(a), Some(b)) => {
                let (a, b) = (&a[w.clone()], &b[w]);
                and_count(a, b) as i64 - 2 * masked2_xor_count(gx, gy, a, b) as i64
            }
        }
    }
}

/// S for all pairs of two sets of rows (row-major). The bitsets are visited
/// in chunks of words small enough for the chunks of all rows to stay in
/// the first-level cache.
pub struct SBlock<'a> {
    /// Left rows.
    pub a: &'a [&'a SignBits],
    /// Right rows.
    pub b: &'a [&'a SignBits],
    /// Output, `a.len() × b.len()`.
    pub out: &'a mut [i64],
}

impl Kernel for SBlock<'_> {
    type Out = ();

    #[inline(always)]
    fn run(self) {
        let words = self.a.first().map_or(0, |x| x.g.len());
        for w0 in (0..words).step_by(CHUNK_WORDS) {
            let w = w0..(w0 + CHUNK_WORDS).min(words);
            for (x, row) in self.a.iter().zip(self.out.chunks_exact_mut(self.b.len())) {
                for (y, s) in self.b.iter().zip(row) {
                    let init = if w0 == 0 { x.s_const(y) } else { *s };
                    *s = init + x.s_part(y, w.clone());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget() {
        assert!(fits(77, 20_000));
        assert!(!fits(2000, 20_000));
        assert!(!fits(1, 10));
    }

    fn bits(ranks: &[u32]) -> SignBits {
        let mut perm: Vec<u32> = (0..ranks.len() as u32).collect();
        perm.sort_by_key(|&k| ranks[k as usize]);
        let ties = crate::prep::rank::TieSums::from_dense(ranks, &mut Vec::new());
        SignBits::new(ranks, &perm, ties.pairs)
    }

    #[test]
    fn s_with_and_without_ties() {
        // x = (1, 2, 3, 4), y = (1, 3, 2, 4): S = 6 − 2·1 = 4.
        let (x, y) = (bits(&[0, 1, 2, 3]), bits(&[0, 2, 1, 3]));
        assert_eq!(x.s(&y), 4);
        // y with a tie: (1, 1, 2, 3) → concordant 5, tied 1, S = 5.
        let yt = bits(&[0, 0, 1, 2]);
        assert_eq!(x.s(&yt), 5);
        assert_eq!(yt.s(&x), 5);
        assert_eq!(yt.s(&yt), 5);
    }

    #[test]
    fn bits_match_pairwise_comparisons() {
        for n in [2usize, 5, 63, 64, 65, 130, 200] {
            for distinct in [3, n as u32] {
                let ranks: Vec<u32> =
                    (0..n as u32).map(|i| i.wrapping_mul(2_654_435_761) % distinct).collect();
                let b = bits(&ranks);
                let mut p = 0;
                for i in 0..n {
                    for j in i + 1..n {
                        let at = |v: &[u64]| v[p / 64] >> (p % 64) & 1 == 1;
                        assert_eq!(at(&b.g), ranks[i] > ranks[j]);
                        assert_eq!(b.t.as_ref().is_none_or(|t| at(t)), ranks[i] != ranks[j]);
                        p += 1;
                    }
                }
            }
        }
    }
}
