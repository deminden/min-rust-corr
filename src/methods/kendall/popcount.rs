//! Bit-counting loops for the Kendall bitset path. They are inlined into
//! the kernels of [`super::bitset`], which run them with hardware POPCNT
//! where available (see [`crate::simd`]).

/// Number of positions where `a` and `b` differ.
#[inline(always)]
pub fn xor_count(a: &[u64], b: &[u64]) -> u64 {
    a.iter().zip(b).map(|(x, y)| u64::from((x ^ y).count_ones())).sum()
}

/// Number of positions in mask `m` where `a` and `b` differ.
#[inline(always)]
pub fn masked_xor_count(a: &[u64], b: &[u64], m: &[u64]) -> u64 {
    a.iter().zip(b).zip(m).map(|((x, y), z)| u64::from((z & (x ^ y)).count_ones())).sum()
}

/// Number of positions set in both `a` and `b`.
#[inline(always)]
pub fn and_count(a: &[u64], b: &[u64]) -> u64 {
    a.iter().zip(b).map(|(x, y)| u64::from((x & y).count_ones())).sum()
}

/// Number of positions in both masks where `a` and `b` differ.
#[inline(always)]
pub fn masked2_xor_count(a: &[u64], b: &[u64], ma: &[u64], mb: &[u64]) -> u64 {
    let it = a.iter().zip(b).zip(ma.iter().zip(mb));
    it.map(|((x, y), (p, q))| u64::from((p & q & (x ^ y)).count_ones())).sum()
}
