"""Optional pandas helpers returning labelled DataFrames."""

from __future__ import annotations

import numpy as np

from . import corr as _corr


def _label_keys(index):
    """Labels of ``index`` as plain Python values, which compare exactly.

    NumPy and pandas may compare integers and floats after rounding, which can
    confuse large numeric sample IDs. Missing labels become ``None``.
    """
    import pandas as pd

    def key(value):
        if isinstance(value, tuple):
            return tuple(key(v) for v in value)
        if pd.isna(value):
            return None
        return value.item() if isinstance(value, np.generic) else value

    if not isinstance(index, pd.MultiIndex):
        return [key(v) for v in index]
    # Read the levels directly: flattening a level with missing entries can
    # turn its integers into floats. Code -1 (missing) picks the final None.
    levels = [[key(v) for v in level] + [None] for level in index.levels]
    return list(zip(*([level[c] for c in codes] for level, codes in zip(levels, index.codes))))


def _align(obj, samples, name):
    """Reorder the observations of ``obj`` to the labels ``samples``."""
    axis = obj.ndim - 1  # DataFrame columns or a Series index
    want, have = _label_keys(samples), _label_keys(obj.axes[axis])
    position = {label: k for k, label in enumerate(have)}
    if len(position) != len(have) or len(set(want)) != len(want):
        raise ValueError(f"df and {name} must have unique sample labels")
    if position.keys() != set(want):
        raise ValueError(f"{name} must have the same sample labels as df")
    return obj if want == have else obj.take([position[label] for label in want], axis=axis)


def corr_frame(df, other=None, method="pearson", pvalues=False, **kwargs):
    """Correlate the rows of a DataFrame (rows = variables).

    Match columns of ``other`` and pandas ``covariates`` (index for a Series)
    to the columns of ``df``. Sample labels must be unique and match exactly,
    in any order. Unlabelled covariates follow the column order of ``df``.

    Returns a labelled DataFrame, or ``(corr_df, pvalue_df)`` with ``pvalues=True``.
    """
    import pandas as pd  # imported lazily: pandas is optional

    if other is not None:
        other = _align(other, df.columns, "other")
    cov = kwargs.get("covariates")
    if isinstance(cov, (pd.Series, pd.DataFrame)):
        kwargs["covariates"] = _align(cov, df.columns, "covariates")

    cols = df.index if other is None else other.index
    out = _corr(df.to_numpy(), None if other is None else other.to_numpy(), method=method,
                layout="full" if other is None else "cross", pvalues=pvalues, **kwargs)
    wrap = lambda m: pd.DataFrame(m, index=df.index, columns=cols)  # noqa: E731
    return (wrap(out[0]), wrap(out[1])) if pvalues else wrap(out)
