//! First and second nearest neighbours in the transformed plane.
//! Points are visited in x order outwards from each point, stopping once
//! the x distance alone exceeds the second-best distance; ties go to the lowest index.

use crate::prep::rank::sort_order;

/// Nearest-neighbour results for every point.
#[derive(Debug, Default, Clone)]
pub struct Neighbors {
    /// Index of the nearest neighbour.
    pub nn: Vec<u32>,
    /// Squared distance to the nearest neighbour.
    pub d1: Vec<f64>,
    /// Squared distance to the second nearest neighbour.
    pub d2: Vec<f64>,
    order: Vec<u32>,
    pts: Vec<(f64, f64, u32)>,
}

/// Best two candidates of one point.
struct Best {
    d1: f64,
    d2: f64,
    nn: u32,
}

impl Best {
    /// Offer the points of `pts` (moving away in x) until they are too far
    /// in x alone. Ties for the nearest go to the lowest index.
    #[inline(always)]
    fn scan<'a>(&mut self, (x, y): (f64, f64), pts: impl Iterator<Item = &'a (f64, f64, u32)>) {
        for &(px, py, j) in pts {
            let dx = (px - x) * (px - x);
            if dx > self.d2 {
                break;
            }
            let d = dx + (py - y) * (py - y);
            if d < self.d2 {
                let first = d < self.d1 || (d == self.d1 && j < self.nn);
                self.d2 = if first { self.d1 } else { d };
                self.d1 = if first { d } else { self.d1 };
                self.nn = if first { j } else { self.nn };
            } else if d == self.d1 && j < self.nn {
                self.nn = j;
            }
        }
    }
}

impl Neighbors {
    /// Compute for points (x_i, y_i); requires at least 3 points.
    pub fn compute(&mut self, x: &[f64], y: &[f64]) {
        let n = x.len();
        self.nn.resize(n, 0);
        self.d1.resize(n, 0.0);
        self.d2.resize(n, 0.0);
        sort_order(x, &mut self.order);
        self.pts.clear();
        self.pts.extend(self.order.iter().map(|&i| (x[i as usize], y[i as usize], i)));
        for (p, &(px, py, i)) in self.pts.iter().enumerate() {
            let mut b = Best { d1: f64::INFINITY, d2: f64::INFINITY, nn: u32::MAX };
            // A few points on the near left first, to tighten the bound.
            let near = p.saturating_sub(NEAR);
            b.scan((px, py), self.pts[near..p].iter().rev());
            b.scan((px, py), self.pts[p + 1..].iter());
            b.scan((px, py), self.pts[..near].iter().rev());
            let i = i as usize;
            (self.nn[i], self.d1[i], self.d2[i]) = (b.nn, b.d1, b.d2);
        }
    }
}

/// Points visited on one side before turning to the other.
const NEAR: usize = 8;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_scalar_search() {
        for n in [3usize, 7, 8, 9, 40] {
            // Few distinct coordinates, so that ties and duplicates occur.
            let x: Vec<f64> = (0..n).map(|i| (i * 7 % 5) as f64).collect();
            let y: Vec<f64> = (0..n).map(|i| (i * 11 % 6) as f64).collect();
            let mut nb = Neighbors::default();
            nb.compute(&x, &y);
            for i in 0..n {
                let mut all: Vec<(f64, u32)> = (0..n)
                    .filter(|&j| j != i)
                    .map(|j| ((x[i] - x[j]).powi(2) + (y[i] - y[j]).powi(2), j as u32))
                    .collect();
                all.sort_by(|a, b| a.partial_cmp(b).unwrap());
                assert_eq!((nb.d1[i], nb.nn[i], nb.d2[i]), (all[0].0, all[0].1, all[1].0));
            }
        }
    }

    #[test]
    fn simple() {
        let x = [0.0, 1.0, 3.0];
        let y = [0.0; 3];
        let mut nb = Neighbors::default();
        nb.compute(&x, &y);
        assert_eq!(nb.nn, vec![1, 0, 1]);
        assert_eq!(nb.d1, vec![1.0, 1.0, 4.0]);
        assert_eq!(nb.d2, vec![9.0, 4.0, 9.0]);
    }
}
