"""Sample labels in the optional pandas interface."""

import numpy as np
import pytest

from mincorr.frames import corr_frame

pd = pytest.importorskip("pandas")


def test_cross_matches_samples_before_correlating():
    x = pd.DataFrame([[1, 2, 3, 4]], index=["x"], columns=list("abcd"))
    y = pd.DataFrame([[4, 3, 2, 1]], index=["y"], columns=list("dcba"))
    r, p = corr_frame(x, y, pvalues=True)
    assert r.loc["x", "y"] == 1.0
    assert p.loc["x", "y"] == 0.0
    assert list(y.columns) == list("dcba")


def test_labelled_covariates_follow_sample_order():
    x = pd.DataFrame([[0, 1, 2, 3, 4, 5], [0, 2, 0, 3, 1, 4]], columns=list("abcdef"))
    z = pd.Series([0, 0, 1, 1, 2, 2], index=x.columns)
    expected = corr_frame(x, covariates=z.to_numpy(), pvalues=True)
    shuffled = z.iloc[[1, 4, 3, 0, 5, 2]]
    for cov in (shuffled, shuffled.to_frame().T):
        result = corr_frame(x, covariates=cov, pvalues=True)
        for got, want in zip(result, expected):
            pd.testing.assert_frame_equal(got, want)


@pytest.mark.parametrize("labels", ["abcx", "abca", "abcde"])
def test_mismatched_or_ambiguous_samples(labels):
    x = pd.DataFrame([[1, 2, 3, 4]], columns=list("abcd"))
    y = pd.DataFrame([np.arange(len(labels))], columns=list(labels))
    with pytest.raises(ValueError, match="other"):
        corr_frame(x, y)
    with pytest.raises(ValueError, match="covariates"):
        corr_frame(x, covariates=y.iloc[0])


def test_multi_index_samples():
    cols = pd.MultiIndex.from_product([["a", "b"], [1, 2]])
    x = pd.DataFrame([[1, 2, 3, 4]], columns=cols)
    assert corr_frame(x, x.iloc[:, ::-1]).iat[0, 0] == 1.0
    y = x.set_axis(pd.MultiIndex.from_product([["a", "b"], [1, 2], ["c"]]), axis=1)
    with pytest.raises(ValueError, match="other"):
        corr_frame(x, y)
