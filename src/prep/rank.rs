//! The single ranking implementation of the crate.
//!
//! All functions expect finite input (non-finite values are removed by the
//! caller according to the NaN policy) and take caller-owned scratch so
//! that no allocation happens per call once buffers have grown.

/// Fill `idx` with the permutation that sorts `x` ascending. Ties are
/// ordered by original index, so the result is fully deterministic.
///
/// Sorts one integer per value: its order-preserving bit pattern with the
/// lowest ⌈log₂ n⌉ bits replaced by the index. Values that differ only in
/// those bits may come out in index order; this is detected and resolved by
/// a full comparison sort.
pub fn sort_order(x: &[f64], idx: &mut Vec<u32>) {
    let low = x.len().next_power_of_two() as u64 - 1;
    let mut keys: Vec<u64> =
        x.iter().enumerate().map(|(i, &v)| (total_order_bits(v) & !low) | i as u64).collect();
    keys.sort_unstable();
    idx.clear();
    idx.extend(keys.iter().map(|&k| (k & low) as u32));
    if idx.windows(2).any(|w| x[w[0] as usize] > x[w[1] as usize]) {
        idx.sort_unstable_by_key(|&i| (total_order_bits(x[i as usize]), i));
    }
}

/// Ordered like [`f64::total_cmp`], but both signs of zero share a key so ties stay in index order.
#[inline]
fn total_order_bits(v: f64) -> u64 {
    let b = if v == 0.0 { 0 } else { v.to_bits() };
    b ^ if b >> 63 == 1 { u64::MAX } else { 1 << 63 }
}

/// Finite values together with their [`sort_order`].
#[derive(Debug, Clone, Copy)]
pub struct Sorted<'a> {
    /// The values, in observation order.
    pub x: &'a [f64],
    /// The permutation that sorts them.
    pub order: &'a [u32],
}

/// Call `f(start, end)` for every run `idx[start..end]` of equal values
/// (in the order produced by [`sort_order`]).
pub fn for_each_tie_group(x: &[f64], idx: &[u32], mut f: impl FnMut(usize, usize)) {
    let n = idx.len();
    let mut start = 0;
    while start < n {
        let v = x[idx[start] as usize];
        let mut end = start + 1;
        while end < n && x[idx[end] as usize] == v {
            end += 1;
        }
        f(start, end);
        start = end;
    }
}

/// Average ranks (1-based, ties share the mean of their positions), as in
/// R's `rank(ties.method = "average")`.
pub fn average_ranks(v: Sorted<'_>, out: &mut [f64]) {
    let Sorted { x, order: idx } = v;
    for_each_tie_group(x, idx, |s, e| {
        let r = (s + e + 1) as f64 / 2.0;
        for &k in &idx[s..e] {
            out[k as usize] = r;
        }
    });
}

/// Dense integer ranks starting at 0 (ties share a value). Returns the
/// number of distinct values.
pub fn dense_ranks(v: Sorted<'_>, out: &mut [u32]) -> u32 {
    let Sorted { x, order: idx } = v;
    let mut next = 0u32;
    for_each_tie_group(x, idx, |s, e| {
        for &k in &idx[s..e] {
            out[k as usize] = next;
        }
        next += 1;
    });
    next
}

/// Tie-group sums used by Kendall's tau-b and its variance.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TieSums {
    /// Σ t(t−1)/2 — number of tied pairs.
    pub pairs: u64,
    /// Σ t(t−1)(t−2).
    pub t3: u64,
    /// Σ t(t−1)(2t+5).
    pub t5: u64,
}

impl TieSums {
    /// Accumulate a group of size `t`.
    pub fn add_group(&mut self, t: u64) {
        if t > 1 {
            self.pairs += t * (t - 1) / 2;
            self.t3 += t * (t - 1) * (t - 2);
            self.t5 += t * (t - 1) * (2 * t + 5);
        }
    }

    /// Tie sums of integer ranks given as group sizes.
    pub fn from_dense(ranks: &[u32], counts: &mut Vec<u32>) -> Self {
        counts.clear();
        for &r in ranks {
            let r = r as usize;
            if r >= counts.len() {
                counts.resize(r + 1, 0);
            }
            counts[r] += 1;
        }
        let mut s = TieSums::default();
        for &c in counts.iter() {
            s.add_group(c as u64);
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn average_and_dense() {
        let x = [3.0, 1.0, 3.0, 2.0, 3.0];
        let mut idx = Vec::new();
        let mut r = [0.0; 5];
        sort_order(&x, &mut idx);
        let v = Sorted { x: &x, order: &idx };
        average_ranks(v, &mut r);
        assert_eq!(r, [4.0, 1.0, 4.0, 2.0, 4.0]);
        let mut d = [0u32; 5];
        assert_eq!(dense_ranks(v, &mut d), 3);
        assert_eq!(d, [2, 0, 2, 1, 2]);
        let mut counts = Vec::new();
        let t = TieSums::from_dense(&d, &mut counts);
        assert_eq!(t, TieSums { pairs: 3, t3: 6, t5: 66 });
    }

    #[test]
    fn sort_order_matches_comparison_sort() {
        let mut s = 7u64;
        let mut next = move || {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            s >> 33
        };
        for n in [0usize, 1, 2, 63, 64, 65, 500] {
            for kind in 0..4 {
                let x: Vec<f64> = (0..n)
                    .map(|_| match kind {
                        0 => next() as f64 - 1e9,
                        1 => (next() % 7) as f64 - 3.0,
                        // Neighbouring floats, equal after truncation.
                        2 => f64::from_bits(1.0f64.to_bits() + next() % 40),
                        _ => [0.0, -0.0, 5e-324, -5e-324, 1e308][(next() % 5) as usize],
                    })
                    .collect();
                let mut want: Vec<u32> = (0..n as u32).collect();
                want.sort_by(|&a, &b| x[a as usize].partial_cmp(&x[b as usize]).unwrap());
                let mut got = Vec::new();
                sort_order(&x, &mut got);
                assert_eq!(got, want, "n={n} kind={kind}");
            }
        }
    }

    #[test]
    fn signed_zero_ties() {
        // -0.0 and 0.0 compare equal and must form one tie group.
        let x = [0.0, -0.0, 1.0];
        let mut idx = Vec::new();
        let mut r = [0.0; 3];
        sort_order(&x, &mut idx);
        average_ranks(Sorted { x: &x, order: &idx }, &mut r);
        assert_eq!(r, [1.5, 1.5, 3.0]);
    }
}
