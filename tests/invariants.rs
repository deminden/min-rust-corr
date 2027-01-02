//! Generic layout and semantics invariants, parameterised over all methods
//! and NaN policies.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::load;
use mincorr::{
    ChatterjeeParams, CorrError, Correlator, Method, NanPolicy, ProportionalityParams, PvalueSpec,
    packed_index,
};
use ndarray::{Array2, array, s};

pub fn methods() -> Vec<Method> {
    let mut m: Vec<Method> =
        ["pearson", "spearman", "kendall", "bicor", "hellcor", "gaussian_rank", "xi", "dcor"]
            .iter()
            .map(|m| Method::from_name(m).unwrap())
            .collect();
    m.push(Method::Chatterjee(ChatterjeeParams { symmetric: true }));
    // Log-ratio input used as is: the pair and matrix forms then agree.
    m.push(Method::Proportionality(ProportionalityParams { clr: false, ..Default::default() }));
    m
}

fn pv(m: &Method) -> PvalueSpec {
    match m {
        Method::Hellcor(_) => PvalueSpec::MonteCarlo { samples: 99, seed: 7 },
        Method::Proportionality(_) | Method::DistanceCorrelation => PvalueSpec::None,
        _ => PvalueSpec::Analytic,
    }
}

fn same_p(a: &Option<Array2<f64>>, b: &Option<Array2<f64>>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => same(a, b),
        (None, None) => true,
        _ => false,
    }
}

fn same(a: &Array2<f64>, b: &Array2<f64>) -> bool {
    a.dim() == b.dim()
        && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
}

fn data() -> Array2<f64> {
    let mut x = load("na_12x40__input");
    x.row_mut(3).fill(2.5); // constant row
    x
}

#[test]
fn layouts_agree() {
    let x = data();
    for m in methods() {
        let c = Correlator::new(m.clone()).pvalues(pv(&m));
        let full = c.full(x.view()).unwrap();
        let cross = c.cross(x.view(), x.view()).unwrap();
        let n = x.nrows();
        for i in 0..n {
            for j in 0..n {
                let (f, g) = (full.corr[[i, j]], cross.corr[[i, j]]);
                if i != j {
                    let ok = f.to_bits() == g.to_bits() || (f.is_nan() && g.is_nan());
                    assert!(ok, "{} cross({i},{j}): {f} vs {g}", m.name());
                }
                if m.is_symmetric() {
                    assert!(
                        f.to_bits() == full.corr[[j, i]].to_bits() || f.is_nan(),
                        "{} symmetry",
                        m.name()
                    );
                }
            }
        }
        if !m.is_symmetric() {
            assert!(matches!(c.upper(x.view()), Err(CorrError::Unsupported(_))));
            continue;
        }
        let up = c.upper(x.view()).unwrap();
        for i in 0..n {
            for j in i..n {
                let (a, b) = (up.corr[packed_index(n, i, j)], full.corr[[i, j]]);
                assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()), "{} upper", m.name());
            }
        }
        for (br, cache) in [(1, false), (3, false), (5, true), (100, false), (100, true)] {
            let c = if cache { c.clone().triangle_cache(usize::MAX) } else { c.clone() };
            let mut got = Array2::<f64>::zeros((n, n));
            let mut gotp = full.pvalues.as_ref().map(|_| Array2::<f64>::zeros((n, n)));
            c.clone()
                .block_rows(br)
                .full_blocks(x.view(), |b| {
                    for i in b.rows.clone() {
                        got.row_mut(i).assign(&ndarray::ArrayView1::from(b.corr_row(i)));
                        if let Some(g) = gotp.as_mut() {
                            g.row_mut(i).assign(&ndarray::ArrayView1::from(b.pvalue_row(i).unwrap()));
                        }
                    }
                    Ok(())
                })
                .unwrap();
            assert!(same(&got, &full.corr), "{} blocks {br}", m.name());
            assert!(same_p(&gotp, &full.pvalues), "{} block p {br}", m.name());
        }
    }
}

#[test]
fn thread_count_determinism() {
    let x = load("normal_30x40__input");
    for m in methods() {
        let run = |t| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(t).build().unwrap();
            pool.install(|| Correlator::new(m.clone()).pvalues(pv(&m)).full(x.view()).unwrap())
        };
        let (a, b, c) = (run(1), run(2), run(8));
        assert!(same(&a.corr, &b.corr) && same(&a.corr, &c.corr), "{}", m.name());
        assert!(same_p(&a.pvalues, &c.pvalues) && same_p(&a.pvalues, &b.pvalues), "{} p", m.name());
    }
}

#[test]
fn degenerate_rows_and_diagonal() {
    let x = data();
    for m in methods() {
        let out = Correlator::new(m.clone()).pvalues(pv(&m)).full(x.view()).unwrap();
        for i in 0..x.nrows() {
            assert!(out.pvalues.as_ref().is_none_or(|p| p[[i, i]].is_nan()));
            if i == 3 {
                assert!(out.corr.row(3).iter().all(|v| v.is_nan()), "{} constant row", m.name());
            } else {
                assert_eq!(out.corr[[i, i]], 1.0, "{} diag {i}", m.name());
            }
        }
        assert!(out.corr.iter().all(|v| v.is_nan() || v.abs() <= 1.0));
    }
}

#[test]
fn nan_policies() {
    let x = data();
    for m in methods() {
        let c = Correlator::new(m.clone());
        assert!(matches!(
            c.clone().nan_policy(NanPolicy::Error).full(x.view()),
            Err(CorrError::NonFinite { .. })
        ));
        let prop = c.clone().nan_policy(NanPolicy::Propagate).full(x.view()).unwrap();
        let census = mincorr::prep::validity::nonfinite_counts(x.view());
        for (i, &k) in census.iter().enumerate() {
            if k > 0 {
                assert!(prop.corr.row(i).iter().all(|v| v.is_nan()), "{} propagate row {i}", m.name());
            }
        }
        // Pairwise-complete equals computing the pair on its common subset.
        let full = c.full(x.view()).unwrap();
        let (i, j) = (0, 1);
        let pair = c.pair(&x.row(i).to_vec(), &x.row(j).to_vec()).unwrap();
        assert!((pair.corr - full.corr[[i, j]]).abs() < 1e-14, "{} pair", m.name());
    }
}

#[test]
fn shape_errors_never_panic() {
    let a = Array2::<f64>::zeros((3, 5));
    let b = Array2::<f64>::zeros((2, 4));
    let e = Array2::<f64>::zeros((0, 5));
    for m in methods() {
        let c = Correlator::new(m.clone());
        assert!(matches!(c.cross(a.view(), b.view()), Err(CorrError::ShapeMismatch { .. })));
        assert!(matches!(c.full(e.view()), Err(CorrError::Empty { .. })));
        assert!(c.pair(&[1.0, 2.0], &[1.0]).is_err());
        for n in 0..5 {
            let x = Array2::from_shape_fn((3, n), |(i, j)| ((i + 1) * (j + 2)) as f64 % 7.0);
            let _ = c.full(x.view());
            let _ = c.full(x.slice(s![.., ..]));
        }
    }
}

#[test]
fn pearson_preserves_unit_steps_after_a_large_shift() {
    // Every observation is exactly representable, but the shifted mean is not.
    let x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let shifted = x.map(|v| v + (1u64 << 52) as f64);
    let r = Correlator::new(Method::Pearson).pair(&x, &shifted).unwrap().corr;
    assert!((r - 1.0).abs() < 1e-14, "r = {r}");
}

#[test]
fn partial_correlation_is_unchanged_by_a_large_covariate_shift() {
    let x = array![[1.0, 3.0, 2.0, 5.0, 4.0, 7.0], [2.0, 1.0, 4.0, 3.0, 6.0, 5.5]];
    let z = array![[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]];
    let partial = |z: &Array2<f64>| {
        let c = Correlator::new(Method::Pearson).covariates(z.clone());
        c.full(x.view()).unwrap().corr[[0, 1]]
    };
    let (near, far) = (partial(&z), partial(&z.mapv(|v| v + (1u64 << 52) as f64)));
    assert!((near - far).abs() < 1e-14, "{near} vs {far}");
}

#[test]
fn partial_correlation_preserves_the_adjustment_across_units() {
    let data = array![[0., 1., 2., 3., 4., 5.], [0., 2., 0., 3., 1., 4.]];
    let z = array![[0., 0., 1., 1., 2., 2.]];
    let partial = |scale| {
        let out = Correlator::new(Method::Pearson)
            .covariates(&z * scale)
            .pvalues(PvalueSpec::Analytic)
            .full(data.view())
            .unwrap();
        (out.corr[[0, 1]], out.pvalues.unwrap()[[0, 1]])
    };
    let (r, p) = partial(1.0);
    for scale in [f64::from_bits(1), 1e-200, 1e200, f64::MAX / 8.0] {
        let (rs, ps) = partial(scale);
        assert!((rs - r).abs() < 1e-13 && (ps - p).abs() < 1e-13, "{scale:e}: {rs}, {ps}");
    }
}

#[test]
fn distance_correlation_is_invariant_to_extreme_units() {
    let x = [0., 1., 2., 3., 4., 5.];
    let y = [0., 2., 0., 3., 1., 4.];
    let c = Correlator::new(Method::DistanceCorrelation);
    let expected = c.pair(&x, &y).unwrap().corr;
    for scale in [f64::from_bits(1), 1e-200, 1e200, f64::MAX / 8.0] {
        let r = c.pair(&x.map(|v| v * scale), &y).unwrap().corr;
        assert!((r - expected).abs() < 1e-13, "{scale:e}: {r}");
    }
}

#[test]
fn proportionality_preserves_the_half_step_in_a_large_mean() {
    let x = [0., 1., 2., 3., 4., 5.];
    let shifted = x.map(|v| v + (1u64 << 52) as f64);
    let raw =
        Correlator::new(Method::Proportionality(ProportionalityParams { clr: false, ..Default::default() }));
    let r = raw.pair(&x, &shifted).unwrap().corr;
    assert!((r - 1.0).abs() < 1e-14, "rho = {r}");
}

#[test]
fn pearson_preserves_steps_at_both_ends_of_the_float_range() {
    let x = [0., 1., 2., 3., 4., 5.];
    for scale in [f64::from_bits(1), f64::MAX / 8.0] {
        let scaled = x.map(|v| v * scale);
        let r = Correlator::new(Method::Pearson).pair(&x, &scaled).unwrap().corr;
        assert!((r - 1.0).abs() < 1e-14, "{scale:e}: {r}");
    }
}

#[test]
fn balanced_independent_binary_rows_have_zero_distance_correlation() {
    let x = [0., 0., 0., 0., 0., 0., 1., 1., 1., 1., 1., 1.];
    let y = [0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1.];
    let c = Correlator::new(Method::DistanceCorrelation);
    assert_eq!(c.pair(&x, &y).unwrap().corr, 0.0);
}
