"""Optional pandas helpers returning labelled DataFrames."""

from __future__ import annotations

import numpy as np

from . import corr as _corr


def _sample_id(value):
    # NumPy's mixed integer/float comparison can round distinct IDs together,
    # even inside a tuple or an object index. Use Python's scalar comparison.
    if isinstance(value, tuple):
        return tuple(_sample_id(v) for v in value)
    if isinstance(value, np.generic) and value.dtype.kind in "iufc":
        return value.item()
    return value


def _align(obj, samples, name):
    """Match observations one to one before dropping the pandas labels."""
    import pandas as pd

    axis = obj.ndim - 1  # DataFrame columns or a Series index
    labels = obj.axes[axis]
    if not samples.is_unique or not labels.is_unique:
        raise ValueError(f"df and {name} must have unique sample labels")
    if labels is samples:
        return obj
    mismatch = f"{name} must have the same sample labels as df"
    if len(labels) != len(samples) or labels.nlevels != samples.nlevels:
        raise ValueError(mismatch)

    def mixed(index):
        if isinstance(index, pd.CategoricalIndex):
            index = index.categories
        return index.dtype == object and index.inferred_type not in ("string", "bytes")

    def exact(index):
        if mixed(index):
            return pd.Index([_sample_id(v) for v in index], dtype=object, tupleize_cols=False)
        return index.astype(object, copy=False)

    def needs_keys(a, b):
        return a.dtype != b.dtype or mixed(a) or mixed(b)

    multi = isinstance(labels, pd.MultiIndex) and isinstance(samples, pd.MultiIndex)
    if multi:
        if any(needs_keys(a, b) for a, b in zip(labels.levels, samples.levels)):
            labels = labels.set_levels([exact(level) for level in labels.levels])
            samples = samples.set_levels([exact(level) for level in samples.levels])
    elif needs_keys(labels, samples):
        labels, samples = exact(labels), exact(samples)

    if labels.equals(samples):
        return obj

    def positions(index, target):
        try:
            order = index.get_indexer(target)
        except pd.errors.InvalidIndexError:
            return None
        if (order < 0).any() or not pd.Index(order).is_unique or not index.take(order).equals(target):
            return None
        return order

    order = positions(labels, samples)
    if order is None and multi and any((c == -1).any() for c in (*labels.codes, *samples.codes)):
        # Older pandas can round integer IDs to floats when get_indexer
        # flattens a level containing a missing value. Read its codes directly.
        def keys(index):
            parts = []
            for level, codes in zip(index.levels, index.codes):
                values = [_sample_id(v) for v in level] + [None]  # code -1 means missing
                parts.append([values[code] for code in codes])
            return pd.Index(list(zip(*parts)), dtype=object, tupleize_cols=False)

        order = positions(keys(labels), keys(samples))
    if order is None:
        raise ValueError(mismatch)
    return obj.take(order, axis=axis)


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
