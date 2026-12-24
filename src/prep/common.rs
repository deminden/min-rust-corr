//! Pairwise-complete observations of two rows, with their sort orders.
//!
//! Every row is sorted once; the order of the common observations of a pair
//! is that order with the other observations left out, so no pair sorts.

use super::rank::{Sorted, sort_order};
use ndarray::{ArrayView1, ArrayView2};
use rayon::prelude::*;

/// Sort order of the finite values of every row of a matrix.
#[derive(Debug, Clone, Default)]
pub struct RowOrders(Vec<Vec<u32>>);

impl RowOrders {
    /// Sort every row in parallel.
    pub fn new(data: ArrayView2<'_, f64>) -> Self {
        let order = |i: usize| {
            let row = data.row(i);
            let (at, x): (Vec<u32>, Vec<f64>) =
                (0u32..).zip(row.iter().copied()).filter(|(_, v)| v.is_finite()).unzip();
            let mut idx = Vec::new();
            sort_order(&x, &mut idx);
            idx.iter_mut().for_each(|k| *k = at[*k as usize]);
            idx
        };
        Self((0..data.nrows()).into_par_iter().map(order).collect())
    }

    /// Order of row `i`.
    pub fn row(&self, i: usize) -> &[u32] {
        &self.0[i]
    }
}

/// Reusable buffers for the common observations of a pair.
#[derive(Debug, Clone, Default)]
pub struct Common {
    x: Vec<f64>,
    y: Vec<f64>,
    /// Position of every observation among the common ones.
    pos: Vec<u32>,
    order_x: Vec<u32>,
    order_y: Vec<u32>,
}

/// Position marking an observation that is not common.
const ABSENT: u32 = u32::MAX;

impl Common {
    /// Collect the observations finite in both rows; afterwards
    /// [`Self::values`] returns them.
    pub fn gather(&mut self, x: ArrayView1<'_, f64>, y: ArrayView1<'_, f64>) {
        self.x.clear();
        self.y.clear();
        self.pos.clear();
        for (&a, &b) in x.iter().zip(y.iter()) {
            if a.is_finite() && b.is_finite() {
                self.pos.push(self.x.len() as u32);
                self.x.push(a);
                self.y.push(b);
            } else {
                self.pos.push(ABSENT);
            }
        }
    }

    /// The gathered values.
    pub fn values(&self) -> (&[f64], &[f64]) {
        (&self.x, &self.y)
    }

    /// The gathered values with their orders, derived from those of the
    /// complete rows.
    pub fn sorted(&mut self, order_x: &[u32], order_y: &[u32]) -> (Sorted<'_>, Sorted<'_>) {
        restrict(order_x, &self.pos, &mut self.order_x);
        restrict(order_y, &self.pos, &mut self.order_y);
        (Sorted { x: &self.x, order: &self.order_x }, Sorted { x: &self.y, order: &self.order_y })
    }
}

/// Entries of `order` that are present, renumbered by `pos`.
fn restrict(order: &[u32], pos: &[u32], out: &mut Vec<u32>) {
    out.resize(order.len(), 0);
    let mut len = 0;
    for &k in order {
        let p = pos[k as usize];
        out[len] = p;
        len += usize::from(p != ABSENT);
    }
    out.truncate(len);
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn orders_match_sorting_the_common_values() {
        let nan = f64::NAN;
        let m = array![[3.0, nan, 1.0, 2.0, 1.0, 0.5], [1.0, 2.0, 5.0, nan, 4.0, 4.0]];
        let orders = RowOrders::new(m.view());
        let mut c = Common::default();
        c.gather(m.row(0), m.row(1));
        let (x, y) = c.sorted(orders.row(0), orders.row(1));
        assert_eq!((x.x, y.x), (&[3.0, 1.0, 1.0, 0.5][..], &[1.0, 5.0, 4.0, 4.0][..]));
        for v in [x, y] {
            let mut want = Vec::new();
            sort_order(v.x, &mut want);
            assert_eq!(v.order, want);
        }
    }
}
