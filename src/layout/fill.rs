//! Index math for packed triangles and symmetric mirroring.

use rayon::prelude::*;

/// Length of a packed upper triangle with diagonal: n(n+1)/2.
pub fn packed_len(n: usize) -> usize {
    n * (n + 1) / 2
}

/// Offset of entry (i, j), i ≤ j, in a row-major packed upper triangle of
/// dimension `n`.
pub fn packed_index(n: usize, i: usize, j: usize) -> usize {
    row_offset(n, i) + (j - i)
}

/// Offset of the first stored entry (i, i) of row `i`.
pub fn row_offset(n: usize, i: usize) -> usize {
    i * n - i * i.saturating_sub(1) / 2
}

/// Tile side of the transposing copies.
const TILE: usize = 16;

/// Copy the upper triangle of a square row-major `n × n` matrix onto its
/// lower triangle, in parallel.
///
/// Splitting the rows in halves, the lower-left block is the transpose of
/// the upper-right one; the two diagonal blocks are handled recursively.
pub fn mirror_upper(m: &mut [f64], n: usize) {
    mirror_block(m, n, 0);
}

/// `rows` holds complete rows of width `n` whose diagonal block starts at
/// column `c0`.
fn mirror_block(rows: &mut [f64], n: usize, c0: usize) {
    let k = rows.len() / n.max(1);
    if k <= TILE {
        for i in 1..k {
            let (done, row) = rows.split_at_mut(i * n);
            for (j, v) in row[c0..c0 + i].iter_mut().enumerate() {
                *v = done[j * n + c0 + i];
            }
        }
        return;
    }
    let half = (k / 2).next_multiple_of(TILE);
    let (top, bottom) = rows.split_at_mut(half * n);
    bottom.par_chunks_mut(TILE * n).enumerate().for_each(|(t, dst)| {
        let src_col = c0 + half + t * TILE;
        for j0 in (0..half).step_by(TILE) {
            for (i, row) in dst.chunks_exact_mut(n).enumerate() {
                let from = top[j0 * n + src_col + i..].iter().step_by(n);
                row[c0 + j0..c0 + (j0 + TILE).min(half)].iter_mut().zip(from).for_each(|(v, &s)| *v = s);
            }
        }
    });
    rayon::join(|| mirror_block(top, n, c0), || mirror_block(bottom, n, c0 + half));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirror() {
        for n in [0, 1, 2, 15, 16, 17, 33, 100, 131] {
            let mut m: Vec<f64> = (0..n * n).map(|k| if k % n >= k / n { k as f64 } else { -1.0 }).collect();
            mirror_upper(&mut m, n);
            for (k, v) in m.iter().enumerate() {
                let (i, j) = (k / n, k % n);
                assert_eq!(*v, (i.min(j) * n + i.max(j)) as f64);
            }
        }
    }

    #[test]
    fn packed_offsets() {
        let n = 5;
        let mut k = 0;
        for i in 0..n {
            for j in i..n {
                assert_eq!(packed_index(n, i, j), k);
                k += 1;
            }
        }
        assert_eq!(k, packed_len(n));
    }
}
